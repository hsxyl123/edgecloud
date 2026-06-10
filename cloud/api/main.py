"""FastAPI entry point for the edge-cloud collaboration system."""

import asyncio
import json
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, List

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ..agent.core import CloudAgent
from ..agent.tools import ToolManager
from ..knowledge_base.rag import get_knowledge_base
from ..services.media import media_type_for, simulate_image, simulate_video
from ..services.scheduler import decide_dispatch
from ..services.storage import DataStore


load_dotenv(override=True)

APP_STARTED_AT = time.time()
DATA_DIR = os.path.abspath(os.getenv("DATA_DIR", "./data"))
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
PREVIEW_DIR = os.path.join(DATA_DIR, "previews")
DB_PATH = os.getenv("DATABASE_PATH", os.path.join(DATA_DIR, "edge_cloud.db"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
MAX_EDGE_OBJECTS = int(os.getenv("MAX_EDGE_OBJECTS", "8"))
MIN_EDGE_CONFIDENCE = float(os.getenv("MIN_EDGE_CONFIDENCE", "0.55"))
DEVICE_TIMEOUT_SECONDS = int(os.getenv("DEVICE_TIMEOUT_SECONDS", "30"))

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(PREVIEW_DIR, exist_ok=True)

store = DataStore(DB_PATH)
kb = None
tool_manager = ToolManager()
agents: dict[str, CloudAgent] = {}
mqtt_state = {"connected": False, "error": "", "client": None}


def _init_builtin_documents(knowledge_base) -> None:
    docs_dir = Path(__file__).resolve().parent.parent / "knowledge_base" / "docs"
    for filename, category in {"YOLOv5_使用指南.md": "算法教程"}.items():
        path = docs_dir / filename
        if path.exists() and filename not in knowledge_base.sources:
            knowledge_base.add_text(
                path.read_text(encoding="utf-8"),
                source=filename,
                category=category,
            )


def get_agent(session_id: str) -> CloudAgent:
    clean_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id)[:80] or "default"
    if clean_id not in agents:
        agents[clean_id] = CloudAgent(tool_manager=tool_manager)
    return agents[clean_id]


class ConnectionManager:
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        stale = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                stale.append(connection)
        for connection in stale:
            self.disconnect(connection)


ws_manager = ConnectionManager()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    session_id: str = "default"
    edge_context: Optional[dict] = None
    enabled_tools: Optional[List[str]] = None


class DetectionData(BaseModel):
    task_id: Optional[str] = None
    device_id: str = "atlas_edge_001"
    timestamp: Optional[str] = None
    source_name: str = "atlas_stream"
    media_type: str = "image"
    mode: str = "atlas"
    dispatch_mode: str = "auto"
    detections: list[dict] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)
    performance: dict = Field(default_factory=dict)
    query: Optional[str] = None
    preview_paths: list[str] = Field(default_factory=list)


class HeartbeatData(BaseModel):
    device_id: str
    mode: str = "atlas"
    capabilities: dict = Field(default_factory=dict)
    system_info: dict = Field(default_factory=dict)


class KnowledgeUploadRequest(BaseModel):
    content: str
    source: str = "user_upload"
    category: str = "通用"


class KnowledgeSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


async def _save_upload(file: UploadFile, task_id: str) -> tuple[str, str]:
    original_name = Path(file.filename or "upload.bin").name
    suffix = Path(original_name).suffix.lower()
    output_path = os.path.join(UPLOAD_DIR, f"{task_id}{suffix}")
    size = 0
    try:
        with open(output_path, "wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文件超过 {MAX_UPLOAD_BYTES // 1024 // 1024} MB 限制",
                    )
                output.write(chunk)
    except Exception:
        if os.path.exists(output_path):
            os.remove(output_path)
        raise
    return output_path, original_name


def _normalize_stats(detections: list[dict], provided: dict) -> dict:
    if provided:
        return provided
    counts: dict[str, int] = {}
    for detection in detections:
        class_name = str(detection.get("class", "unknown"))
        counts[class_name] = counts.get(class_name, 0) + 1
    return {"class_counts": counts, "total_detections": len(detections)}


async def _run_cloud_analysis(task: dict) -> dict:
    task_id = task["id"]
    query = task.get("query") or "请根据边端目标检测结果分析当前场景并给出建议"
    selected_agent = get_agent(f"task-{task_id}")
    if not selected_agent.llm.api_key:
        result = {
            "reply": "云端分析已排队，但当前未配置大模型 API Key。边端检测结果已完整保存。",
            "tool_calls": [],
            "execution_time": 0,
            "degraded": True,
        }
    else:
        try:
            result = await asyncio.to_thread(
                selected_agent.process_user_message,
                query,
                task,
                ["analyze_edge_data", "query_knowledge_base"],
            )
        except Exception as exc:
            result = {
                "reply": f"云端智能体暂时不可用：{exc}。边端检测结果已完整保存。",
                "tool_calls": [],
                "execution_time": 0,
                "degraded": True,
            }
    store.update_task(task_id, cloud_analysis=result, status="completed")
    log = store.add_log(
        "cloud_analysis",
        "cloud",
        "云端 Agent 分析完成" if not result.get("degraded") else "云端 Agent 降级处理",
        task_id,
        {"degraded": result.get("degraded", False)},
    )
    await ws_manager.broadcast({"type": "new_log", "data": log})
    return result


async def _ingest_detection(data: DetectionData) -> dict:
    task_id = data.task_id or uuid.uuid4().hex
    existing = store.get_task(task_id)
    if existing:
        return {"status": "already_received", "task": existing}
    decision = decide_dispatch(
        data.detections,
        data.query or "",
        data.dispatch_mode,
        MAX_EDGE_OBJECTS,
        MIN_EDGE_CONFIDENCE,
    )
    task = store.create_task(
        {
            "id": task_id,
            "device_id": data.device_id,
            "source_name": data.source_name,
            "media_type": data.media_type,
            "mode": data.mode,
            "dispatch_mode": data.dispatch_mode,
            "task_type": decision.task_type,
            "dispatch_reason": decision.reason,
            "status": "cloud_processing" if decision.task_type == "complex" else "completed",
            "query": data.query or "",
            "detections": data.detections,
            "stats": _normalize_stats(data.detections, data.stats),
            "performance": data.performance,
            "preview_paths": data.preview_paths,
            "original_path": "",
        }
    )
    log_type = "cloud_offload" if decision.task_type == "complex" else "edge_process"
    log = store.add_log(
        log_type,
        "edge",
        decision.reason,
        task_id,
        {"device_id": data.device_id, "mode": data.mode},
    )
    await ws_manager.broadcast({"type": "new_task", "data": task})
    await ws_manager.broadcast({"type": "new_log", "data": log})
    if decision.task_type == "complex":
        analysis = await _run_cloud_analysis(task)
        task = store.get_task(task_id)
        return {"status": "cloud_analyzed", "task": task, "analysis": analysis}
    return {"status": "edge_processed", "task": task}


def _parse_uploaded_document(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".json", ".csv", ".py", ".yaml", ".yml"}:
        return content.decode("utf-8", errors="ignore")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
            from io import BytesIO
        except ImportError as exc:
            raise ValueError("PDF 支持需要安装 pypdf") from exc
        reader = PdfReader(BytesIO(content))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError("知识库仅支持 TXT、Markdown、JSON、CSV、代码、YAML 和 PDF 文件")


async def mqtt_listener():
    try:
        import paho.mqtt.client as mqtt_client
    except ImportError:
        mqtt_state["error"] = "paho-mqtt 未安装"
        return

    mqtt_host = os.getenv("MQTT_HOST", "localhost")
    mqtt_port = int(os.getenv("MQTT_PORT", "1883"))
    loop = asyncio.get_running_loop()
    client = mqtt_client.Client(mqtt_client.CallbackAPIVersion.VERSION1, client_id="cloud_server")
    mqtt_state["client"] = client

    def on_connect(client_obj, userdata, flags, rc):
        mqtt_state["connected"] = rc == 0
        mqtt_state["error"] = "" if rc == 0 else f"连接返回码 {rc}"
        client_obj.subscribe("edge/+/detection")
        client_obj.subscribe("edge/+/heartbeat")

    def on_disconnect(client_obj, userdata, rc):
        mqtt_state["connected"] = False
        if rc:
            mqtt_state["error"] = f"连接中断，返回码 {rc}"

    def on_message(client_obj, userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8"))
            if message.topic.endswith("/heartbeat"):
                heartbeat = HeartbeatData(**payload)
                store.heartbeat(
                    heartbeat.device_id,
                    heartbeat.mode,
                    heartbeat.capabilities,
                    heartbeat.system_info,
                )
            elif message.topic.endswith("/detection"):
                asyncio.run_coroutine_threadsafe(
                    _ingest_detection(DetectionData(**payload)), loop
                )
        except Exception as exc:
            mqtt_state["error"] = f"消息处理失败: {exc}"

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message
    while True:
        try:
            client.connect(mqtt_host, mqtt_port, keepalive=30)
            client.loop_start()
            while True:
                await asyncio.sleep(1)
                if not client.is_connected():
                    break
            client.loop_stop()
        except asyncio.CancelledError:
            client.loop_stop()
            client.disconnect()
            raise
        except Exception as exc:
            mqtt_state["connected"] = False
            mqtt_state["error"] = str(exc)
            await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global kb
    try:
        kb = get_knowledge_base()
        _init_builtin_documents(kb)
    except Exception as exc:
        kb = None
        store.add_log("system", "cloud", f"知识库初始化失败: {exc}")
    mqtt_task = asyncio.create_task(mqtt_listener())
    store.add_log("system", "cloud", "云端 API 已启动")
    yield
    mqtt_task.cancel()
    try:
        await mqtt_task
    except asyncio.CancelledError:
        pass


app = FastAPI(
    title="边云协同系统云端 API",
    description="Atlas YOLOv5 边端、云端 Agent 和管理平台的统一服务",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {
        "service": "边云协同系统云端 API",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/api/status")
async def get_status():
    counts = store.counts()
    return {
        "status": "online",
        "agent_ready": bool(os.getenv("DEEPSEEK_API_KEY") or os.getenv("SILICONFLOW_API_KEY")),
        "knowledge_base_ready": kb is not None,
        "knowledge_base_docs": kb.doc_count if kb else 0,
        "llm_model": os.getenv("LLM_MODEL", "未配置"),
        "mqtt_connected": mqtt_state["connected"],
        "mqtt_error": mqtt_state["error"],
        "uptime_seconds": round(time.time() - APP_STARTED_AT, 1),
        **counts,
    }


@app.post("/api/chat")
async def chat(request: ChatRequest):
    selected_agent = get_agent(request.session_id)
    if not selected_agent.llm.api_key:
        return {
            "reply": "当前未配置大模型 API Key。检测、调度、日志和知识库管理仍可正常使用。",
            "thought_process": [],
            "tool_calls": [],
            "execution_time": 0,
            "total_rounds": 0,
            "degraded": True,
        }
    try:
        result = await asyncio.to_thread(
            selected_agent.process_user_message,
            request.message,
            request.edge_context,
            request.enabled_tools,
        )
        return result
    except Exception as exc:
        return {
            "reply": f"云端智能体暂时不可用：{exc}",
            "thought_process": [],
            "tool_calls": [],
            "execution_time": 0,
            "total_rounds": 0,
            "degraded": True,
        }


@app.post("/api/chat/reset")
async def reset_chat(session_id: str = Query("default")):
    if session_id in agents:
        agents[session_id].reset_conversation()
    return {"status": "success", "session_id": session_id}


@app.post("/api/tasks/upload")
async def upload_media_task(
    file: UploadFile = File(...),
    dispatch_mode: str = Form("auto"),
    query: str = Form(""),
    device_id: str = Form("simulator_local"),
):
    task_id = uuid.uuid4().hex
    try:
        detected_media_type = media_type_for(file.filename or "")
        input_path, original_name = await _save_upload(file, task_id)
        if detected_media_type == "image":
            result = await asyncio.to_thread(
                simulate_image, input_path, PREVIEW_DIR, task_id
            )
        else:
            result = await asyncio.to_thread(
                simulate_video, input_path, PREVIEW_DIR, task_id
            )
        decision = decide_dispatch(
            result["detections"],
            query,
            dispatch_mode,
            MAX_EDGE_OBJECTS,
            MIN_EDGE_CONFIDENCE,
        )
        task = store.create_task(
            {
                "id": task_id,
                "device_id": device_id,
                "source_name": original_name,
                "media_type": detected_media_type,
                "mode": "simulation",
                "dispatch_mode": dispatch_mode,
                "task_type": decision.task_type,
                "dispatch_reason": decision.reason,
                "status": "cloud_processing" if decision.task_type == "complex" else "completed",
                "query": query,
                "detections": result["detections"],
                "stats": result["stats"],
                "performance": result["performance"],
                "preview_paths": result["preview_paths"],
                "original_path": input_path,
            }
        )
        store.heartbeat(
            device_id,
            "simulation",
            {"image_upload": True, "video_sampling": True},
            {"backend": "simulation-replay"},
        )
        log_type = "cloud_offload" if decision.task_type == "complex" else "edge_process"
        log = store.add_log(
            log_type,
            "edge",
            f"模拟回放完成：{decision.reason}",
            task_id,
            {"source_name": original_name},
        )
        await ws_manager.broadcast({"type": "new_task", "data": task})
        await ws_manager.broadcast({"type": "new_log", "data": log})
        if decision.task_type == "complex":
            await _run_cloud_analysis(task)
        return store.get_task(task_id)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"媒体处理失败: {exc}") from exc


@app.post("/api/detection")
@app.post("/api/edge/detections")
async def handle_detection(data: DetectionData):
    try:
        return await _ingest_detection(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/edge/heartbeat")
async def edge_heartbeat(data: HeartbeatData):
    device = store.heartbeat(
        data.device_id, data.mode, data.capabilities, data.system_info
    )
    await ws_manager.broadcast({"type": "device_heartbeat", "data": device})
    return {"status": "ok", "device": device}


@app.get("/api/tasks")
async def list_tasks(limit: int = 50, status: str | None = None):
    return {"tasks": store.list_tasks(limit, status), "total": store.counts()["tasks"]}


@app.get("/api/tasks/{task_id}")
async def get_task(task_id: str):
    task = store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="任务不存在")
    return task


@app.get("/api/logs")
async def get_logs(
    limit: int = 100,
    log_type: str | None = None,
    task_id: str | None = None,
):
    return {
        "logs": store.list_logs(limit, log_type, task_id),
        "total": store.counts()["logs"],
    }


@app.delete("/api/logs")
async def clear_logs():
    return {"status": "success", "deleted": store.clear_logs()}


@app.get("/api/devices")
async def list_devices():
    now = time.time()
    devices = store.list_devices()
    for device in devices:
        try:
            last_seen = datetime.fromisoformat(device["last_seen"])
            if last_seen.tzinfo is None:
                last_seen = last_seen.replace(tzinfo=timezone.utc)
            device["online"] = now - last_seen.timestamp() <= DEVICE_TIMEOUT_SECONDS
        except Exception:
            device["online"] = False
    return {"devices": devices}


@app.get("/api/previews/{filename}")
async def get_preview(filename: str):
    safe_name = Path(filename).name
    path = os.path.join(PREVIEW_DIR, safe_name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="预览文件不存在")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/api/knowledge/upload")
async def upload_knowledge(request: KnowledgeUploadRequest):
    if kb is None:
        raise HTTPException(status_code=503, detail="知识库未就绪")
    if request.source in kb.sources:
        kb.delete_by_source(request.source)
    return {"status": "success", **kb.add_text(
        request.content, source=request.source, category=request.category
    )}


@app.post("/api/knowledge/upload-file")
async def upload_knowledge_file(
    file: UploadFile = File(...), category: str = Form("文件")
):
    if kb is None:
        raise HTTPException(status_code=503, detail="知识库未就绪")
    filename = Path(file.filename or "uploaded_file").name
    try:
        text = _parse_uploaded_document(filename, await file.read())
        if filename in kb.sources:
            kb.delete_by_source(filename)
        return {"status": "success", **kb.add_text(
            text, source=filename, category=category
        )}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/knowledge/sources")
async def list_knowledge_sources():
    if kb is None:
        raise HTTPException(status_code=503, detail="知识库未就绪")
    return {"sources": kb.list_sources(), "total_docs": kb.doc_count}


@app.delete("/api/knowledge/{source:path}")
async def delete_knowledge_source(source: str):
    if kb is None:
        raise HTTPException(status_code=503, detail="知识库未就绪")
    return {"status": "success", **kb.delete_by_source(source)}


@app.post("/api/knowledge/search")
async def search_knowledge(request: KnowledgeSearchRequest):
    if kb is None:
        raise HTTPException(status_code=503, detail="知识库未就绪")
    results = kb.search(request.query, top_k=request.top_k)
    return {"query": request.query, "results": results, "count": len(results)}


@app.delete("/api/knowledge/clear")
async def clear_knowledge():
    if kb is None:
        raise HTTPException(status_code=503, detail="知识库未就绪")
    return {"status": "success", **kb.clear_all()}


@app.get("/api/knowledge/status")
async def knowledge_status():
    return {
        "ready": kb is not None,
        "doc_count": kb.doc_count if kb else 0,
        "sources": kb.list_sources() if kb else [],
        "persist_dir": os.getenv("CHROMA_PERSIST_DIR", "./chroma_data"),
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await ws_manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()
            await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("CLOUD_API_HOST", "0.0.0.0"),
        port=int(os.getenv("CLOUD_API_PORT", "8000")),
    )

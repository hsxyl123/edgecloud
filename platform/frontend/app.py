"""Streamlit management console for the edge-cloud collaboration system."""

import os
import uuid
from datetime import datetime
from urllib.parse import quote

import requests
import streamlit as st
from dotenv import load_dotenv


load_dotenv(override=True)

CLOUD_API_URL = os.getenv("CLOUD_API_URL", "http://localhost:8000").rstrip("/")
PLATFORM_API_URL = os.getenv("PLATFORM_API_URL", "http://localhost:9000").rstrip("/")
internal_session = requests.Session()
internal_session.trust_env = False

st.set_page_config(
    page_title="边云协同管理平台",
    page_icon="EC",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; max-width: 1500px;}
    .mode-banner {padding: .75rem 1rem; border-radius: .6rem;
      background: #fff7ed; border: 1px solid #fdba74; color: #9a3412;}
    .task-card {padding: .7rem .9rem; border-radius: .5rem;
      border: 1px solid #e5e7eb; margin-bottom: .5rem;}
    .small-muted {color: #64748b; font-size: .85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_task_id" not in st.session_state:
    st.session_state.last_task_id = None


def api_request(method, endpoint, base_url=CLOUD_API_URL, timeout=30, **kwargs):
    try:
        response = internal_session.request(
            method,
            f"{base_url}{endpoint}",
            timeout=timeout,
            **kwargs,
        )
        if response.ok:
            return response.json()
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        return {"error": detail, "status_code": response.status_code}
    except requests.RequestException as exc:
        return {"error": str(exc)}


def get_json(endpoint, base_url=CLOUD_API_URL):
    return api_request("GET", endpoint, base_url=base_url, timeout=8)


def format_time(value):
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%m-%d %H:%M:%S")
    except Exception:
        return value or "-"


def render_preview(filename, caption=None):
    try:
        response = internal_session.get(
            f"{CLOUD_API_URL}/api/previews/{filename}", timeout=15
        )
        response.raise_for_status()
        st.image(response.content, caption=caption, use_container_width=True)
    except requests.RequestException:
        st.warning(f"无法加载预览：{filename}")


def class_counts_text(stats):
    counts = stats.get("class_counts", {}) if stats else {}
    return "，".join(f"{name}: {count}" for name, count in counts.items()) or "无目标"


with st.sidebar:
    st.title("边云协同系统")
    page = st.radio(
        "导航",
        ["检测监控", "任务日志", "智能体对话", "知识库", "系统状态"],
        label_visibility="collapsed",
    )
    st.divider()
    status = get_json("/api/status")
    if status and "error" not in status:
        st.success("云端 API 在线")
        st.caption(f"任务 {status.get('tasks', 0)} | 日志 {status.get('logs', 0)}")
        if status.get("mqtt_connected"):
            st.success("MQTT 已连接")
        else:
            st.warning("MQTT 未连接，HTTP 功能可用")
    else:
        st.error("云端 API 离线")
    st.caption("v2.0 | Atlas YOLOv5 接口已预留")


st.title("边云协同系统管理平台")

if page == "检测监控":
    st.markdown(
        '<div class="mode-banner"><b>当前为无板模拟回放模式</b>：'
        "上传媒体后生成可复现的示例检测框，用于演示边云调度链路；"
        "不代表电脑正在运行 YOLO。Atlas 在线后将通过同一接口上报真实结果。</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    upload_col, result_col = st.columns([1, 1.35], gap="large")
    with upload_col:
        st.subheader("创建检测任务")
        uploaded = st.file_uploader(
            "上传图片或视频",
            type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov", "mkv"],
        )
        dispatch_label = st.radio(
            "调度模式",
            ["自动调度", "强制边缘", "强制云端"],
            horizontal=True,
        )
        dispatch_map = {
            "自动调度": "auto",
            "强制边缘": "edge",
            "强制云端": "cloud",
        }
        query = st.text_area(
            "复杂分析问题（填写后自动转云端）",
            placeholder="例如：分析当前场景是否存在安全风险",
        )
        if st.button("开始模拟检测", type="primary", use_container_width=True):
            if not uploaded:
                st.warning("请先选择图片或视频")
            else:
                with st.spinner("正在处理媒体并执行调度..."):
                    result = api_request(
                        "POST",
                        "/api/tasks/upload",
                        files={
                            "file": (
                                uploaded.name,
                                uploaded.getvalue(),
                                uploaded.type or "application/octet-stream",
                            )
                        },
                        data={
                            "dispatch_mode": dispatch_map[dispatch_label],
                            "query": query,
                            "device_id": "simulator_local",
                        },
                        timeout=180,
                    )
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.session_state.last_task_id = result["id"]
                    st.success("任务处理完成")
                    st.rerun()

        st.divider()
        devices = get_json("/api/devices")
        device_list = devices.get("devices", []) if devices and "error" not in devices else []
        st.subheader("边端设备")
        if not device_list:
            st.info("暂无设备心跳")
        for device in device_list[:5]:
            online = device.get("online", False)
            st.write(
                f"{'在线' if online else '离线'} | `{device['device_id']}` | "
                f"{device.get('mode', '-')}"
            )
            st.caption(f"最后心跳：{format_time(device.get('last_seen'))}")

    with result_col:
        st.subheader("检测结果")
        tasks_response = get_json("/api/tasks?limit=30")
        tasks = tasks_response.get("tasks", []) if tasks_response and "error" not in tasks_response else []
        if not tasks:
            st.info("上传媒体后，这里会展示检测框、统计信息和调度结果。")
        else:
            task_ids = [task["id"] for task in tasks]
            default_id = st.session_state.last_task_id
            default_index = task_ids.index(default_id) if default_id in task_ids else 0
            selected_id = st.selectbox(
                "选择任务",
                task_ids,
                index=default_index,
                format_func=lambda value: next(
                    f"{task.get('source_name') or value[:8]} | {format_time(task['created_at'])}"
                    for task in tasks if task["id"] == value
                ),
            )
            task = next(item for item in tasks if item["id"] == selected_id)
            badge = "云端分析" if task["task_type"] == "complex" else "边缘完成"
            st.info(
                f"{badge} | {task['dispatch_reason']} | "
                f"{'模拟回放' if task['mode'] == 'simulation' else 'Atlas 真机'}"
            )
            metric_cols = st.columns(4)
            metric_cols[0].metric("目标总数", task["stats"].get("total_detections", 0))
            metric_cols[1].metric("抽样帧", task["stats"].get("sampled_frames", 1))
            metric_cols[2].metric("任务状态", task["status"])
            metric_cols[3].metric("设备", task["device_id"])
            st.caption(f"类别统计：{class_counts_text(task['stats'])}")

            previews = task.get("preview_paths", [])
            if previews:
                if len(previews) == 1:
                    render_preview(previews[0], "检测标注预览")
                else:
                    st.write(f"视频关键帧预览，共 {len(previews)} 帧")
                    columns = st.columns(3)
                    for index, filename in enumerate(previews):
                        with columns[index % 3]:
                            render_preview(filename, f"关键帧 {index + 1}")
            else:
                st.info("Atlas 上报任务未附带预览图，仅展示结构化检测结果。")

            with st.expander("检测数据与性能"):
                st.json(
                    {
                        "stats": task.get("stats"),
                        "performance": task.get("performance"),
                        "detections": task.get("detections", [])[:30],
                    }
                )
            analysis = task.get("cloud_analysis")
            if analysis:
                st.subheader("云端分析报告")
                st.write(analysis.get("reply", "无分析内容"))
                if analysis.get("degraded"):
                    st.warning("本次为降级结果，边端检测数据已正常保存。")

elif page == "任务日志":
    header_col, clear_col = st.columns([5, 1])
    with header_col:
        st.subheader("任务调度日志")
    with clear_col:
        if st.button("清空日志", use_container_width=True):
            result = api_request("DELETE", "/api/logs")
            if "error" not in result:
                st.rerun()
    log_filter = st.selectbox(
        "类型筛选",
        ["全部", "edge_process", "cloud_offload", "cloud_analysis", "system"],
    )
    endpoint = "/api/logs?limit=300"
    if log_filter != "全部":
        endpoint += f"&log_type={log_filter}"
    response = get_json(endpoint)
    logs = response.get("logs", []) if response and "error" not in response else []
    if not logs:
        st.info("暂无日志")
    else:
        for log in logs:
            source = {"edge": "边端", "cloud": "云端", "user": "用户"}.get(
                log["source"], log["source"]
            )
            st.markdown(
                f'<div class="task-card"><b>{format_time(log["timestamp"])}</b> '
                f'[{source}] {log["content"]}<br>'
                f'<span class="small-muted">{log["type"]} | '
                f'任务 {log.get("task_id") or "-"}</span></div>',
                unsafe_allow_html=True,
            )

elif page == "智能体对话":
    st.subheader("云端智能体")
    st.caption("可选择联网搜索、知识库查询和边端数据分析工具。页面不展示模型内部思考文本。")
    tools = st.multiselect(
        "允许使用的工具",
        ["search_internet", "query_knowledge_base", "analyze_edge_data"],
        default=["search_internet", "query_knowledge_base"],
        format_func=lambda name: {
            "search_internet": "联网搜索",
            "query_knowledge_base": "知识库查询",
            "analyze_edge_data": "边端数据分析",
        }[name],
    )
    if st.button("重置当前会话"):
        api_request(
            "POST",
            f"/api/chat/reset?session_id={st.session_state.session_id}",
        )
        st.session_state.chat_history = []
        st.rerun()
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message.get("tool_calls"):
                with st.expander("工具执行记录"):
                    for call in message["tool_calls"]:
                        st.write(
                            f"{call.get('name')} | "
                            f"{'成功' if call.get('success') else '失败'} | "
                            f"{call.get('duration_ms', 0)} ms"
                        )
    if prompt := st.chat_input("输入问题"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Agent 正在处理..."):
                result = api_request(
                    "POST",
                    "/api/chat",
                    json={
                        "message": prompt,
                        "session_id": st.session_state.session_id,
                        "enabled_tools": tools,
                    },
                    timeout=120,
                )
            reply = result.get("reply", result.get("error", "请求失败"))
            st.write(reply)
        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": reply,
                "tool_calls": result.get("tool_calls", []),
            }
        )

elif page == "知识库":
    st.subheader("本地知识库管理")
    upload_tab, search_tab, sources_tab = st.tabs(["上传文档", "语义检索", "文档来源"])
    with upload_tab:
        knowledge_file = st.file_uploader(
            "支持 TXT、Markdown、JSON、CSV、代码、YAML 和 PDF",
            type=["txt", "md", "json", "csv", "py", "yaml", "yml", "pdf"],
            key="knowledge_upload",
        )
        category = st.text_input("分类", value="课程资料")
        if st.button("存入知识库", type="primary"):
            if not knowledge_file:
                st.warning("请先选择文件")
            else:
                result = api_request(
                    "POST",
                    "/api/knowledge/upload-file",
                    files={
                        "file": (
                            knowledge_file.name,
                            knowledge_file.getvalue(),
                            knowledge_file.type or "application/octet-stream",
                        )
                    },
                    data={"category": category},
                    timeout=120,
                )
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"已添加 {result.get('chunks', 0)} 个文档分块")
    with search_tab:
        search_query = st.text_input("检索问题")
        if st.button("检索知识库") and search_query:
            result = api_request(
                "POST",
                "/api/knowledge/search",
                json={"query": search_query, "top_k": 5},
            )
            for item in result.get("results", []):
                st.markdown(f"**{item['source']} | 相关度 {item['score']:.2%}**")
                st.write(item["content"])
                st.divider()
    with sources_tab:
        result = get_json("/api/knowledge/sources")
        sources = result.get("sources", []) if result and "error" not in result else []
        for source in sources:
            cols = st.columns([4, 1])
            cols[0].write(
                f"**{source['source']}** | {source.get('category', '')} | "
                f"{source.get('actual_chunks', 0)} 块"
            )
            if cols[1].button("删除", key=f"delete-{source['source']}"):
                api_request("DELETE", f"/api/knowledge/{quote(source['source'], safe='')}")
                st.rerun()

elif page == "系统状态":
    st.subheader("系统状态")
    cloud_status = get_json("/api/status")
    platform_status = get_json("/api/system/status", base_url=PLATFORM_API_URL)
    if "error" in cloud_status:
        st.error(f"云端 API 离线：{cloud_status['error']}")
    else:
        cols = st.columns(5)
        cols[0].metric("云端 API", cloud_status["status"])
        cols[1].metric("Agent", "就绪" if cloud_status["agent_ready"] else "未配置")
        cols[2].metric("MQTT", "在线" if cloud_status["mqtt_connected"] else "离线")
        cols[3].metric("任务总数", cloud_status["tasks"])
        cols[4].metric("知识库分块", cloud_status["knowledge_base_docs"])
        st.json(
            {
                "云端运行秒数": cloud_status["uptime_seconds"],
                "LLM 模型": cloud_status["llm_model"],
                "MQTT 错误": cloud_status.get("mqtt_error") or "无",
                "边缘任务": cloud_status["edge_tasks"],
                "云端任务": cloud_status["cloud_tasks"],
            }
        )
    st.subheader("管理后端")
    st.json(platform_status)
    st.subheader("主要接口")
    st.code(
        "POST /api/tasks/upload\n"
        "POST /api/edge/heartbeat\n"
        "POST /api/edge/detections\n"
        "GET  /api/tasks\n"
        "GET  /api/logs\n"
        "POST /api/chat\n"
        "POST /api/knowledge/upload-file"
    )

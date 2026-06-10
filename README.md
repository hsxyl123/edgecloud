# 边云协同智能分析系统

本项目用于《计算机系统综合实习》课程设计，采用端/边/云协同架构：

- Atlas 边端运行 YOLOv5，完成实时目标检测与基础统计。
- 云端 FastAPI 接收检测结果，根据规则决定边缘完成或云端分析。
- 云端 Agent 支持大模型、联网搜索和 ChromaDB 本地知识库。
- Streamlit 管理平台展示媒体预览、调度日志、Agent 对话和系统状态。
- 无 Atlas 时可上传图片或视频，使用明确标注的模拟回放模式演示完整链路。

## 系统结构

```mermaid
flowchart LR
    Input["图片/视频或摄像头"] --> Edge["Atlas YOLOv5 边端"]
    Input --> Sim["无板模拟回放"]
    Edge --> Scheduler["任务调度器"]
    Sim --> Scheduler
    Scheduler -->|"简单任务"| Result["边缘检测结果"]
    Scheduler -->|"复杂任务"| API["云端 FastAPI"]
    API --> Agent["ReAct Agent"]
    Agent --> Search["联网搜索"]
    Agent --> RAG["ChromaDB 知识库"]
    API --> DB["SQLite 任务与日志"]
    Result --> DB
    DB --> UI["Streamlit 管理平台"]
    Agent --> UI
    Edge <-->|"HTTP / MQTT"| API
```

## 本地运行

1. 安装 Python 3.10 或更高版本。
2. 将 `.env.example` 复制为 `.env`。大模型 Key 可暂时留空。
3. 安装依赖：

```powershell
D:\anaconda3\envs\edgecloud\python.exe -m pip install -r requirements-dev.txt
```

4. 可直接双击 `start.bat`，或分别运行：

```powershell
D:\anaconda3\envs\edgecloud\python.exe -m cloud.api.main
D:\anaconda3\envs\edgecloud\python.exe platform/backend/main.py
D:\anaconda3\envs\edgecloud\python.exe -m streamlit run platform/frontend/app.py
```

5. 打开：

- 管理平台：http://localhost:8501
- Swagger API：http://localhost:8000/docs
- 管理后端：http://localhost:9000

MQTT 未启动时，HTTP 上传、调度、日志、知识库和管理平台仍可正常工作。

## 无板演示流程

1. 进入“检测监控”页面。
2. 上传 JPG/PNG 图片或 MP4/AVI/MOV 视频。
3. 选择自动、强制边缘或强制云端。
4. 视频每 2 秒抽取一帧，最多展示 12 张标注关键帧。
5. 查看边缘处理、云端卸载、Agent 分析和持久化日志。

模拟框仅用于无硬件时演示系统流程，页面会始终显示“模拟回放”标识。

## 调度规则

自动模式满足任一条件时转云端：

- 用户填写了语义分析问题；
- 单帧目标数达到 `MAX_EDGE_OBJECTS`，默认 8；
- 任一目标置信度低于 `MIN_EDGE_CONFIDENCE`，默认 0.55。

否则任务由边缘端直接完成。手动模式可强制选择边缘或云端。

## 数据目录

- `data/edge_cloud.db`：SQLite 任务、日志和设备心跳。
- `data/uploads/`：上传的原始媒体。
- `data/previews/`：模拟检测标注图和视频关键帧。
- `chroma_data/`：ChromaDB 向量知识库。
- `edge_queue/pending.json`：Atlas 断网待重传队列。

## 测试

```powershell
D:\anaconda3\envs\edgecloud\python.exe -m pytest -q
D:\anaconda3\envs\edgecloud\python.exe -m compileall -q cloud edge platform
```

真实 Atlas 验收时，应记录 `performance.fps` 和 `inference_time_ms`，验证 YOLOv5
推理帧率达到课程要求的 15 FPS 以上。

## 更多文档

- [API 接口](docs/API.md)
- [Atlas 接入](docs/ATLAS.md)
- [Docker 部署](docs/DOCKER.md)
- [模块设计](docs/DESIGN.md)

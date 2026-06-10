# 模块设计说明

## 边端

`edge/adapter.py` 将 YOLOv5 的 `results.xyxy` 输出转换为统一 JSON。
`edge/client.py` 负责心跳、检测结果上报、断网落盘和恢复重传。

边端在网络不可用时仍能完成 YOLOv5 推理；只有云端分析暂时不可用。

## 云端

- `cloud/api/main.py`：统一 REST/WebSocket/MQTT 入口。
- `cloud/services/scheduler.py`：边云调度规则。
- `cloud/services/storage.py`：SQLite 持久化。
- `cloud/services/media.py`：无板模拟回放和视频抽帧。
- `cloud/agent/`：LLM 与工具调用。
- `cloud/knowledge_base/`：ChromaDB 文档分块和语义检索。

LLM 未配置或调用失败时，任务会返回降级报告，检测结果仍会保存为完成状态。

## 管理平台

管理后端提供聚合健康状态和日志代理。Streamlit 前端提供：

- 图片/视频上传和标注关键帧；
- 边缘/云端调度结果及任务详情；
- 持久化日志筛选；
- Agent 会话与工具执行记录；
- 知识库上传、检索和删除；
- 云端、MQTT、Agent、设备状态。

## 数据协议

检测框统一使用原图像素坐标：

```json
{
  "class": "person",
  "class_id": 0,
  "confidence": 0.92,
  "bbox": {"x1": 10, "y1": 20, "x2": 100, "y2": 240}
}
```

任务通过 `task_id` 保证幂等。Atlas 因响应丢失而重复发送同一任务时，云端返回已存在任务，
不会产生重复记录。

# API 接口

完整交互文档运行后访问 `http://localhost:8000/docs`。

## 边端接口

### `POST /api/edge/heartbeat`

```json
{
  "device_id": "atlas_edge_001",
  "mode": "atlas",
  "capabilities": {"yolov5": true},
  "system_info": {"board": "Atlas"}
}
```

### `POST /api/edge/detections`

```json
{
  "task_id": "unique-task-id",
  "device_id": "atlas_edge_001",
  "source_name": "camera-0",
  "media_type": "image",
  "mode": "atlas",
  "dispatch_mode": "auto",
  "query": "",
  "detections": [
    {
      "class": "person",
      "class_id": 0,
      "confidence": 0.92,
      "bbox": {"x1": 10, "y1": 20, "x2": 100, "y2": 240}
    }
  ],
  "stats": {"class_counts": {"person": 1}, "total_detections": 1},
  "performance": {"inference_time_ms": 31.2, "fps": 32.05}
}
```

旧接口 `POST /api/detection` 保持兼容。

## 管理接口

- `POST /api/tasks/upload`：multipart 上传媒体，字段为 `file`、`dispatch_mode`、`query`。
- `GET /api/tasks`：任务列表。
- `GET /api/tasks/{task_id}`：任务详情。
- `GET /api/previews/{filename}`：标注预览图。
- `GET /api/logs`：调度日志。
- `DELETE /api/logs`：清空日志。
- `GET /api/devices`：边端设备和在线状态。
- `GET /api/status`：云端综合状态。

## Agent 与知识库

- `POST /api/chat`：字段包括 `message`、`session_id`、`enabled_tools`。
- `POST /api/chat/reset?session_id=...`：重置指定会话。
- `POST /api/knowledge/upload-file`：上传 TXT、Markdown、PDF 等文档。
- `POST /api/knowledge/search`：语义检索。
- `GET /api/knowledge/sources`：文档来源列表。
- `DELETE /api/knowledge/{source}`：删除一个来源。
- `DELETE /api/knowledge/clear`：清空知识库。

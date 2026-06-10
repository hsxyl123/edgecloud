# Atlas YOLOv5 接入

Atlas 不需要容器化。板端运行已有 YOLOv5 环境，通过 HTTP 或 MQTT 将结果发送到电脑。

## 网络准备

1. Atlas 与电脑处于同一局域网。
2. 在电脑执行 `ipconfig`，取得局域网 IPv4 地址。
3. 确认 Windows 防火墙允许 TCP 8000；使用 MQTT 时同时允许 1883。
4. Atlas 测试：`curl http://电脑IP:8000/api/status`。

## Jupyter 示例

将项目中的 `edge` 文件夹复制到 Atlas 的 Notebook 工作目录，然后：

```python
import time
from edge.client import EdgeClient

client = EdgeClient(
    cloud_url="http://电脑IP:8000",
    device_id="atlas_edge_001",
    queue_path="./edge_queue/pending.json",
)
client.start_background_sync(interval_seconds=10)

start = time.perf_counter()
results = model(image)  # 已有 YOLOv5 推理代码
elapsed_ms = (time.perf_counter() - start) * 1000

response = client.submit_yolov5_results(
    results,
    source_name="uploaded.jpg",
    dispatch_mode="auto",
    performance={
        "inference_time_ms": round(elapsed_ms, 2),
        "fps": round(1000 / elapsed_ms, 2),
    },
)
print(response)
```

断网时返回 `status=queued`，结果写入 `edge_queue/pending.json`。后台线程恢复心跳后会自动重传。

## MQTT Topic

云端同时订阅：

- `edge/{device_id}/heartbeat`
- `edge/{device_id}/detection`

Payload 与 HTTP JSON 完全相同。推荐首次接入优先使用 HTTP，便于从 Swagger 和日志排查。

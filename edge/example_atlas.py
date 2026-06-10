"""Minimal integration example for an Atlas/Jupyter YOLOv5 notebook."""

import os
import time

from edge.client import EdgeClient


def report_yolov5_result(results, inference_time_ms: float, source_name: str):
    client = EdgeClient(
        cloud_url=os.getenv("CLOUD_API_URL", "http://电脑IP:8000"),
        device_id=os.getenv("EDGE_DEVICE_ID", "atlas_edge_001"),
    )
    client.start_background_sync()
    return client.submit_yolov5_results(
        results,
        source_name=source_name,
        performance={
            "inference_time_ms": inference_time_ms,
            "fps": round(1000 / inference_time_ms, 2) if inference_time_ms else 0,
            "reported_at": time.time(),
        },
    )

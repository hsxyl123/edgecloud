"""Reliable Atlas edge client with heartbeat and disk-backed retry queue."""

import json
import os
import platform
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import requests

from .adapter import build_stats, convert_yolov5_results


class RetryQueue:
    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        self._lock = threading.RLock()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

    def load(self) -> list[dict]:
        with self._lock:
            if not os.path.exists(self.path):
                return []
            try:
                return json.loads(Path(self.path).read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                return []

    def save(self, items: list[dict]) -> None:
        with self._lock:
            Path(self.path).write_text(
                json.dumps(items, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def append(self, payload: dict) -> None:
        items = self.load()
        task_id = payload.get("task_id")
        if not any(item.get("task_id") == task_id for item in items):
            items.append(payload)
            self.save(items)


class EdgeClient:
    def __init__(
        self,
        cloud_url: str,
        device_id: str = "atlas_edge_001",
        queue_path: str = "./edge_queue/pending.json",
        timeout: float = 10,
    ):
        self.cloud_url = cloud_url.rstrip("/")
        self.device_id = device_id
        self.timeout = timeout
        self.queue = RetryQueue(queue_path)
        self.session = requests.Session()
        self.session.trust_env = False
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None

    def _post(self, endpoint: str, payload: dict) -> dict:
        response = self.session.post(
            f"{self.cloud_url}{endpoint}",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def heartbeat(
        self,
        capabilities: Optional[dict] = None,
        system_info: Optional[dict] = None,
    ) -> dict:
        info = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            **(system_info or {}),
        }
        return self._post(
            "/api/edge/heartbeat",
            {
                "device_id": self.device_id,
                "mode": "atlas",
                "capabilities": capabilities or {"yolov5": True},
                "system_info": info,
            },
        )

    def submit_detections(
        self,
        detections: list[dict],
        source_name: str = "atlas_stream",
        media_type: str = "image",
        dispatch_mode: str = "auto",
        query: str = "",
        performance: Optional[dict] = None,
        task_id: Optional[str] = None,
    ) -> dict:
        payload = {
            "task_id": task_id or uuid.uuid4().hex,
            "device_id": self.device_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source_name": source_name,
            "media_type": media_type,
            "mode": "atlas",
            "dispatch_mode": dispatch_mode,
            "detections": detections,
            "stats": build_stats(detections),
            "performance": performance or {},
            "query": query,
        }
        try:
            return self._post("/api/edge/detections", payload)
        except requests.RequestException as exc:
            self.queue.append(payload)
            return {
                "status": "queued",
                "task_id": payload["task_id"],
                "message": f"云端不可达，结果已缓存: {exc}",
            }

    def submit_yolov5_results(
        self,
        results: Any,
        image_index: int = 0,
        **kwargs: Any,
    ) -> dict:
        detections = convert_yolov5_results(results, image_index=image_index)
        return self.submit_detections(detections, **kwargs)

    def flush_queue(self) -> dict:
        items = self.queue.load()
        remaining = []
        sent = 0
        for payload in items:
            try:
                self._post("/api/edge/detections", payload)
                sent += 1
            except requests.RequestException:
                remaining.append(payload)
        self.queue.save(remaining)
        return {"sent": sent, "remaining": len(remaining)}

    def start_background_sync(self, interval_seconds: float = 10) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._stop_event.clear()

        def worker():
            while not self._stop_event.wait(interval_seconds):
                try:
                    self.heartbeat()
                    self.flush_queue()
                except requests.RequestException:
                    continue

        self._worker = threading.Thread(
            target=worker,
            name="edge-cloud-sync",
            daemon=True,
        )
        self._worker.start()

    def stop_background_sync(self) -> None:
        self._stop_event.set()
        if self._worker:
            self._worker.join(timeout=2)

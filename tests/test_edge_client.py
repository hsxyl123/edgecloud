import requests

from edge.adapter import convert_rows
from edge.client import EdgeClient


def test_convert_yolov5_rows():
    result = convert_rows([[1, 2, 30, 40, 0.88, 0]], {0: "person"})
    assert result == [
        {
            "class": "person",
            "class_id": 0,
            "confidence": 0.88,
            "bbox": {"x1": 1.0, "y1": 2.0, "x2": 30.0, "y2": 40.0},
        }
    ]


def test_offline_queue_and_flush(tmp_path, monkeypatch):
    client = EdgeClient(
        "http://cloud.invalid",
        queue_path=str(tmp_path / "pending.json"),
    )

    def offline(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(client.session, "post", offline)
    result = client.submit_detections([{"class": "person", "confidence": 0.9}])
    assert result["status"] == "queued"
    assert len(client.queue.load()) == 1

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"status": "ok"}

    monkeypatch.setattr(client.session, "post", lambda *args, **kwargs: Response())
    flushed = client.flush_queue()
    assert flushed == {"sent": 1, "remaining": 0}
    assert client.queue.load() == []

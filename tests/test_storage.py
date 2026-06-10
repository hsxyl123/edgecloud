from cloud.services.storage import DataStore


def task_payload(task_id="task-1"):
    return {
        "id": task_id,
        "device_id": "edge-1",
        "media_type": "image",
        "mode": "simulation",
        "dispatch_mode": "auto",
        "task_type": "simple",
        "dispatch_reason": "test",
        "status": "completed",
        "detections": [{"class": "person", "confidence": 0.9}],
        "stats": {"total_detections": 1},
    }


def test_task_log_and_device_persist_across_instances(tmp_path):
    db_path = tmp_path / "data.db"
    store = DataStore(str(db_path))
    store.create_task(task_payload())
    store.add_log("edge_process", "edge", "done", "task-1")
    store.heartbeat("edge-1", "atlas", {"yolov5": True}, {"os": "linux"})

    reopened = DataStore(str(db_path))
    assert reopened.get_task("task-1")["detections"][0]["class"] == "person"
    assert reopened.list_logs()[0]["task_id"] == "task-1"
    assert reopened.get_device("edge-1")["capabilities"]["yolov5"] is True
    assert reopened.counts() == {
        "tasks": 1,
        "logs": 1,
        "devices": 1,
        "edge_tasks": 1,
        "cloud_tasks": 0,
    }


def test_update_and_clear_logs(tmp_path):
    store = DataStore(str(tmp_path / "data.db"))
    store.create_task(task_payload())
    updated = store.update_task("task-1", status="failed", error="offline")
    assert updated["status"] == "failed"
    store.add_log("system", "cloud", "one")
    store.add_log("system", "cloud", "two")
    assert store.clear_logs() == 2
    assert store.list_logs() == []

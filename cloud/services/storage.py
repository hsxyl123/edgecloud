"""SQLite persistence for tasks, logs, and edge device heartbeats."""

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Optional


JSON_FIELDS = {
    "detections",
    "stats",
    "performance",
    "preview_paths",
    "cloud_analysis",
    "details",
    "capabilities",
    "system_info",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DataStore:
    def __init__(self, db_path: str):
        self.db_path = os.path.abspath(db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    source_name TEXT,
                    media_type TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    dispatch_mode TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    dispatch_reason TEXT NOT NULL,
                    status TEXT NOT NULL,
                    query TEXT,
                    detections TEXT NOT NULL,
                    stats TEXT NOT NULL,
                    performance TEXT NOT NULL,
                    preview_paths TEXT NOT NULL,
                    original_path TEXT,
                    cloud_analysis TEXT,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS task_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT,
                    timestamp TEXT NOT NULL,
                    type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    content TEXT NOT NULL,
                    details TEXT NOT NULL,
                    FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    last_seen TEXT NOT NULL,
                    status TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    capabilities TEXT NOT NULL,
                    system_info TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_created ON tasks(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON task_logs(timestamp DESC);
                """
            )

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> Optional[dict]:
        if row is None:
            return None
        result = dict(row)
        for field in JSON_FIELDS:
            if field in result and result[field]:
                try:
                    result[field] = json.loads(result[field])
                except (TypeError, json.JSONDecodeError):
                    pass
        return result

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    def create_task(self, task: dict) -> dict:
        now = utc_now()
        record = {
            "created_at": now,
            "updated_at": now,
            "source_name": "",
            "query": "",
            "detections": [],
            "stats": {},
            "performance": {},
            "preview_paths": [],
            "original_path": "",
            "cloud_analysis": None,
            "error": "",
            **task,
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, created_at, updated_at, device_id, source_name, media_type,
                    mode, dispatch_mode, task_type, dispatch_reason, status, query,
                    detections, stats, performance, preview_paths, original_path,
                    cloud_analysis, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"], record["created_at"], record["updated_at"],
                    record["device_id"], record["source_name"], record["media_type"],
                    record["mode"], record["dispatch_mode"], record["task_type"],
                    record["dispatch_reason"], record["status"], record["query"],
                    self._json(record["detections"]), self._json(record["stats"]),
                    self._json(record["performance"]), self._json(record["preview_paths"]),
                    record["original_path"],
                    self._json(record["cloud_analysis"]) if record["cloud_analysis"] is not None else None,
                    record["error"],
                ),
            )
        return self.get_task(record["id"])

    def update_task(self, task_id: str, **changes: Any) -> Optional[dict]:
        allowed = {
            "status", "task_type", "dispatch_reason", "detections", "stats",
            "performance", "preview_paths", "cloud_analysis", "error", "query",
        }
        updates = {k: v for k, v in changes.items() if k in allowed}
        if not updates:
            return self.get_task(task_id)
        updates["updated_at"] = utc_now()
        values = []
        assignments = []
        for key, value in updates.items():
            assignments.append(f"{key} = ?")
            if key in JSON_FIELDS and value is not None:
                value = self._json(value)
            values.append(value)
        values.append(task_id)
        with self._lock, self._connect() as conn:
            conn.execute(
                f"UPDATE tasks SET {', '.join(assignments)} WHERE id = ?",
                values,
            )
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._decode(row)

    def list_tasks(self, limit: int = 50, status: str | None = None) -> list[dict]:
        sql = "SELECT * FROM tasks"
        params: list[Any] = []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._decode(row) for row in rows]

    def add_log(
        self,
        log_type: str,
        source: str,
        content: str,
        task_id: str | None = None,
        details: dict | None = None,
    ) -> dict:
        timestamp = utc_now()
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO task_logs(task_id, timestamp, type, source, content, details)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (task_id, timestamp, log_type, source, content, self._json(details or {})),
            )
            log_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM task_logs WHERE id = ?", (log_id,)).fetchone()
        return self._decode(row)

    def list_logs(
        self,
        limit: int = 100,
        log_type: str | None = None,
        task_id: str | None = None,
    ) -> list[dict]:
        conditions = []
        params: list[Any] = []
        if log_type:
            conditions.append("type = ?")
            params.append(log_type)
        if task_id:
            conditions.append("task_id = ?")
            params.append(task_id)
        sql = "SELECT * FROM task_logs"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(limit, 1000)))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._decode(row) for row in rows]

    def clear_logs(self) -> int:
        with self._lock, self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM task_logs").fetchone()[0]
            conn.execute("DELETE FROM task_logs")
        return count

    def heartbeat(
        self,
        device_id: str,
        mode: str,
        capabilities: dict | None = None,
        system_info: dict | None = None,
    ) -> dict:
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO devices(device_id, last_seen, status, mode, capabilities, system_info)
                VALUES (?, ?, 'online', ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    last_seen=excluded.last_seen,
                    status='online',
                    mode=excluded.mode,
                    capabilities=excluded.capabilities,
                    system_info=excluded.system_info
                """,
                (
                    device_id, now, mode, self._json(capabilities or {}),
                    self._json(system_info or {}),
                ),
            )
        return self.get_device(device_id)

    def get_device(self, device_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM devices WHERE device_id = ?", (device_id,)
            ).fetchone()
        return self._decode(row)

    def list_devices(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM devices ORDER BY last_seen DESC").fetchall()
        return [self._decode(row) for row in rows]

    def counts(self) -> dict:
        with self._connect() as conn:
            task_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
            log_count = conn.execute("SELECT COUNT(*) FROM task_logs").fetchone()[0]
            device_count = conn.execute("SELECT COUNT(*) FROM devices").fetchone()[0]
            edge_count = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE task_type = 'simple'"
            ).fetchone()[0]
            cloud_count = conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE task_type = 'complex'"
            ).fetchone()[0]
        return {
            "tasks": task_count,
            "logs": log_count,
            "devices": device_count,
            "edge_tasks": edge_count,
            "cloud_tasks": cloud_count,
        }

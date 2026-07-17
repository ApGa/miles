"""Durable control-plane state.

The schema and WAL setup follow SkyRL's Apache-2.0 Tinker service design.
This implementation uses sqlite3 directly to keep the CPU service dependency-light.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .types import FutureStatus, Operation, OperationKind


_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY, tags TEXT NOT NULL, user_metadata TEXT NOT NULL,
  sdk_version TEXT NOT NULL, project_id TEXT, created_at REAL NOT NULL,
  last_heartbeat REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
  model_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, model_seq_id INTEGER NOT NULL,
  base_model TEXT NOT NULL, lora_config TEXT, user_metadata TEXT NOT NULL,
  status TEXT NOT NULL, created_at REAL NOT NULL,
  UNIQUE(session_id, model_seq_id)
);
CREATE TABLE IF NOT EXISTS sampling_sessions (
  sampling_session_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
  sampling_session_seq_id INTEGER NOT NULL, base_model TEXT, model_path TEXT,
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS futures (
  future_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, model_id TEXT,
  payload TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT,
  created_at REAL NOT NULL, completed_at REAL
);
CREATE TABLE IF NOT EXISTS checkpoints (
  model_id TEXT NOT NULL, checkpoint_id TEXT NOT NULL, kind TEXT NOT NULL,
  status TEXT NOT NULL, created_at REAL NOT NULL,
  PRIMARY KEY(model_id, checkpoint_id, kind)
);
"""


class Store:
    def __init__(self, database_url: str):
        if not database_url.startswith("sqlite"):
            raise RuntimeError("PostgreSQL URLs are accepted by configuration but require the optional SQLAlchemy store adapter")
        raw = database_url.split("///", 1)[-1]
        self.path = Path(raw)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(self, session_id: str, body: dict[str, Any]) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute("INSERT INTO sessions VALUES(?,?,?,?,?,?,?)", (session_id, json.dumps(body.get("tags", [])), json.dumps(body.get("user_metadata") or {}), body.get("sdk_version", "unknown"), body.get("project_id"), now, now))
            self._conn.commit()

    def heartbeat(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE sessions SET last_heartbeat=? WHERE session_id=?", (time.time(), session_id))
            self._conn.commit()
            return cur.rowcount == 1

    def session_exists(self, session_id: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM sessions WHERE session_id=?", (session_id,)).fetchone() is not None

    def create_model(self, model_id: str, body: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO models VALUES(?,?,?,?,?,?,?,?)", (model_id, body["session_id"], body["model_seq_id"], body["base_model"], json.dumps(body.get("lora_config")), json.dumps(body.get("user_metadata") or {}), "creating", time.time()))
            self._conn.commit()

    def update_model_status(self, model_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE models SET status=? WHERE model_id=?", (status, model_id))
            self._conn.commit()

    def get_model(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM models WHERE model_id=?", (model_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["lora_config"] = json.loads(result["lora_config"]) if result["lora_config"] else None
        result["user_metadata"] = json.loads(result["user_metadata"])
        return result

    def create_sampling_session(self, sampler_id: str, body: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO sampling_sessions VALUES(?,?,?,?,?,?)", (sampler_id, body["session_id"], body["sampling_session_seq_id"], body.get("base_model"), body.get("model_path"), time.time()))
            self._conn.commit()

    def get_sampling_session(self, sampler_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sampling_sessions WHERE sampling_session_id=?", (sampler_id,)).fetchone()
            return dict(row) if row else None

    def create_future(self, kind: OperationKind, model_id: str | None, payload: dict[str, Any]) -> Operation:
        with self._lock:
            cur = self._conn.execute("INSERT INTO futures(kind,model_id,payload,status,created_at) VALUES(?,?,?,?,?)", (kind.value, model_id, json.dumps(payload), FutureStatus.PENDING.value, time.time()))
            self._conn.commit()
            future_id = str(cur.lastrowid)
        return Operation(future_id, kind, model_id, payload)

    def claim(self, future_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE futures SET status=? WHERE future_id=? AND status=?", (FutureStatus.RUNNING.value, int(future_id), FutureStatus.PENDING.value))
            self._conn.commit()
            return cur.rowcount == 1

    def complete(self, future_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute("UPDATE futures SET status=?,result=?,completed_at=? WHERE future_id=? AND status=?", (FutureStatus.COMPLETED.value, json.dumps(result), time.time(), int(future_id), FutureStatus.RUNNING.value))
            self._conn.commit()

    def fail(self, future_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE futures SET status=?,error=?,completed_at=? WHERE future_id=? AND status IN (?,?)", (FutureStatus.FAILED.value, error, time.time(), int(future_id), FutureStatus.RUNNING.value, FutureStatus.PENDING.value))
            self._conn.commit()

    def cancel(self, future_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE futures SET status=?,error=?,completed_at=? WHERE future_id=? AND status=?", (FutureStatus.CANCELLED.value, "request cancelled", time.time(), int(future_id), FutureStatus.PENDING.value))
            self._conn.commit()
            return cur.rowcount == 1

    def pending_count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM futures WHERE status IN (?,?)",
                (FutureStatus.PENDING.value, FutureStatus.RUNNING.value),
            ).fetchone()
            return int(row[0])

    def get_future(self, future_id: str) -> dict[str, Any] | None:
        try:
            fid = int(future_id)
        except ValueError:
            return None
        with self._lock:
            row = self._conn.execute("SELECT * FROM futures WHERE future_id=?", (fid,)).fetchone()
        if not row:
            return None
        result = dict(row)
        result["payload"] = json.loads(result["payload"])
        result["result"] = json.loads(result["result"]) if result["result"] else None
        return result

    def put_checkpoint(self, model_id: str, checkpoint_id: str, kind: str, status: str = "pending") -> None:
        with self._lock:
            self._conn.execute("INSERT INTO checkpoints VALUES(?,?,?,?,?)", (model_id, checkpoint_id, kind, status, time.time()))
            self._conn.commit()

    def set_checkpoint_status(self, model_id: str, checkpoint_id: str, kind: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE checkpoints SET status=? WHERE model_id=? AND checkpoint_id=? AND kind=?", (status, model_id, checkpoint_id, kind))
            self._conn.commit()

    def checkpoint_ready(self, model_id: str, checkpoint_id: str, kind: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT status FROM checkpoints WHERE model_id=? AND checkpoint_id=? AND kind=?", (model_id, checkpoint_id, kind)).fetchone()
            return bool(row and row[0] == "completed")

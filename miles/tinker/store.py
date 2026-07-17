"""Durable stores for the Tinker control plane."""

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
 session_id TEXT PRIMARY KEY, principal TEXT NOT NULL, tags TEXT NOT NULL,
 user_metadata TEXT NOT NULL, sdk_version TEXT NOT NULL, project_id TEXT,
 created_at REAL NOT NULL, last_heartbeat REAL NOT NULL);
CREATE TABLE IF NOT EXISTS models (
 model_id TEXT PRIMARY KEY, principal TEXT NOT NULL, session_id TEXT NOT NULL,
 model_seq_id INTEGER NOT NULL, base_model TEXT NOT NULL, lora_config TEXT,
 user_metadata TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL,
 weight_version INTEGER NOT NULL DEFAULT 0,
 UNIQUE(session_id, model_seq_id));
CREATE TABLE IF NOT EXISTS sampling_sessions (
 sampling_session_id TEXT PRIMARY KEY, principal TEXT NOT NULL, session_id TEXT NOT NULL,
 sampling_session_seq_id INTEGER NOT NULL, base_model TEXT, model_path TEXT, created_at REAL NOT NULL,
 model_id TEXT, checkpoint_id TEXT, weight_version INTEGER NOT NULL DEFAULT 0, adapter_name TEXT);
CREATE TABLE IF NOT EXISTS futures (
 future_id INTEGER PRIMARY KEY AUTOINCREMENT, principal TEXT NOT NULL, kind TEXT NOT NULL,
 model_id TEXT, payload TEXT NOT NULL, status TEXT NOT NULL, result TEXT, error TEXT,
 created_at REAL NOT NULL, completed_at REAL);
CREATE TABLE IF NOT EXISTS checkpoints (
 model_id TEXT NOT NULL, principal TEXT NOT NULL, checkpoint_id TEXT NOT NULL,
 kind TEXT NOT NULL, status TEXT NOT NULL, created_at REAL NOT NULL,
 expires_at REAL, public INTEGER NOT NULL DEFAULT 0, weight_version INTEGER NOT NULL DEFAULT 0,
 PRIMARY KEY(model_id, checkpoint_id, kind));
CREATE TABLE IF NOT EXISTS audit (
 id INTEGER PRIMARY KEY AUTOINCREMENT, principal TEXT NOT NULL, timestamp REAL NOT NULL,
 event TEXT NOT NULL, model_id TEXT, tinker_path TEXT);
"""


class SQLiteStore:
    def __init__(self, database_url: str):
        raw = database_url.split("///", 1)[-1]
        self.path = Path(raw)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.submission_lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=30000")
            self._conn.executescript(_SCHEMA)
            self._migrate_schema()
            self._conn.commit()

    def _migrate_schema(self) -> None:
        """Add version bindings without invalidating pre-service databases."""
        migrations = {
            "models": {"weight_version": "INTEGER NOT NULL DEFAULT 0"},
            "checkpoints": {"weight_version": "INTEGER NOT NULL DEFAULT 0"},
            "sampling_sessions": {
                "model_id": "TEXT",
                "checkpoint_id": "TEXT",
                "weight_version": "INTEGER NOT NULL DEFAULT 0",
                "adapter_name": "TEXT",
            },
        }
        for table, columns in migrations.items():
            existing = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")}
            for column, declaration in columns.items():
                if column not in existing:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(self, session_id: str, principal: str, body: dict[str, Any]) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO sessions VALUES(?,?,?,?,?,?,?,?)",
                (session_id, principal, json.dumps(body.get("tags", [])), json.dumps(body.get("user_metadata") or {}), body.get("sdk_version", "unknown"), body.get("project_id"), now, now),
            )
            self._conn.commit()

    def session_exists(self, session_id: str, principal: str | None = None) -> bool:
        query = "SELECT 1 FROM sessions WHERE session_id=?" + (" AND principal=?" if principal else "")
        args = (session_id, principal) if principal else (session_id,)
        with self._lock:
            return self._conn.execute(query, args).fetchone() is not None

    def heartbeat(self, session_id: str, principal: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE sessions SET last_heartbeat=? WHERE session_id=? AND principal=?", (time.time(), session_id, principal))
            self._conn.commit()
            return cur.rowcount == 1

    def get_session(self, session_id: str, principal: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE session_id=? AND principal=?", (session_id, principal)).fetchone()
            return dict(row) if row else None

    def list_sessions(self, principal: str, limit: int, offset: int) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT session_id FROM sessions WHERE principal=? ORDER BY created_at DESC LIMIT ? OFFSET ?", (principal, limit, offset))]

    def assign_project(self, session_id: str, principal: str, project_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE sessions SET project_id=? WHERE session_id=? AND principal=?", (project_id, session_id, principal))
            self._conn.commit()
            return cur.rowcount == 1

    def create_model(self, model_id: str, principal: str, body: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO models(model_id,principal,session_id,model_seq_id,base_model,lora_config,user_metadata,status,created_at,weight_version) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (model_id, principal, body["session_id"], body["model_seq_id"], body["base_model"], json.dumps(body.get("lora_config")), json.dumps(body.get("user_metadata") or {}), "creating", time.time(), 0),
            )
            self._conn.commit()

    def update_model_status(self, model_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE models SET status=? WHERE model_id=?", (status, model_id))
            self._conn.commit()

    def update_model_weight_version(self, model_id: str, weight_version: int) -> None:
        with self._lock:
            self._conn.execute("UPDATE models SET weight_version=? WHERE model_id=?", (weight_version, model_id))
            self._conn.commit()

    def get_model(self, model_id: str, principal: str | None = None) -> dict[str, Any] | None:
        query = "SELECT * FROM models WHERE model_id=?" + (" AND principal=?" if principal else "")
        args = (model_id, principal) if principal else (model_id,)
        with self._lock:
            row = self._conn.execute(query, args).fetchone()
        if not row:
            return None
        result = dict(row)
        result["lora_config"] = json.loads(result["lora_config"]) if result["lora_config"] else None
        result["user_metadata"] = json.loads(result["user_metadata"])
        return result

    def list_models(self, principal: str, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            ids = [r[0] for r in self._conn.execute("SELECT model_id FROM models WHERE principal=? ORDER BY created_at DESC LIMIT ? OFFSET ?", (principal, limit, offset))]
        return [self.get_model(i) for i in ids]  # type: ignore[misc]

    def models_for_session(self, session_id: str, principal: str) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT model_id FROM models WHERE session_id=? AND principal=?", (session_id, principal))]

    def ready_models(self) -> list[dict[str, Any]]:
        with self._lock:
            ids = [r[0] for r in self._conn.execute("SELECT model_id FROM models WHERE status='ready'")]
        return [self.get_model(i) for i in ids]  # type: ignore[misc]

    def create_sampling_session(self, sampler_id: str, principal: str, body: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sampling_sessions(sampling_session_id,principal,session_id,sampling_session_seq_id,base_model,model_path,created_at) VALUES(?,?,?,?,?,?,?)",
                (sampler_id, principal, body["session_id"], body["sampling_session_seq_id"], body.get("base_model"), body.get("model_path"), time.time()),
            )
            self._conn.commit()

    def update_sampling_binding(
        self,
        sampler_id: str,
        *,
        base_model: str,
        model_id: str | None,
        checkpoint_id: str | None,
        weight_version: int,
        adapter_name: str | None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sampling_sessions SET base_model=?,model_id=?,checkpoint_id=?,weight_version=?,adapter_name=? WHERE sampling_session_id=?",
                (base_model, model_id, checkpoint_id, weight_version, adapter_name, sampler_id),
            )
            self._conn.commit()

    def list_sampling_bindings(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute("SELECT * FROM sampling_sessions ORDER BY created_at")]

    def get_sampling_session(self, sampler_id: str, principal: str | None = None) -> dict[str, Any] | None:
        query = "SELECT * FROM sampling_sessions WHERE sampling_session_id=?" + (" AND principal=?" if principal else "")
        args = (sampler_id, principal) if principal else (sampler_id,)
        with self._lock:
            row = self._conn.execute(query, args).fetchone()
            return dict(row) if row else None

    def samplers_for_session(self, session_id: str, principal: str) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT sampling_session_id FROM sampling_sessions WHERE session_id=? AND principal=?", (session_id, principal))]

    def create_future(self, principal: str, kind: OperationKind, model_id: str | None, payload: dict[str, Any]) -> Operation:
        with self._lock:
            cur = self._conn.execute("INSERT INTO futures(principal,kind,model_id,payload,status,created_at) VALUES(?,?,?,?,?,?)", (principal, kind.value, model_id, json.dumps(payload), FutureStatus.PENDING.value, time.time()))
            self._conn.commit()
            return Operation(str(cur.lastrowid), kind, model_id, payload, principal)

    def claim(self, future_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE futures SET status=? WHERE future_id=? AND status=?", (FutureStatus.RUNNING.value, int(future_id), FutureStatus.PENDING.value))
            self._conn.commit()
            return cur.rowcount == 1

    def complete(self, future_id: str, result: dict[str, Any]) -> None:
        self._terminal(future_id, FutureStatus.COMPLETED, result=result)

    def fail(self, future_id: str, error: str) -> None:
        self._terminal(future_id, FutureStatus.FAILED, error=error)

    def _terminal(self, future_id: str, status: FutureStatus, result: dict[str, Any] | None = None, error: str | None = None) -> None:
        with self._lock:
            self._conn.execute("UPDATE futures SET status=?,result=?,error=?,completed_at=? WHERE future_id=? AND status IN (?,?)", (status.value, json.dumps(result) if result is not None else None, error, time.time(), int(future_id), FutureStatus.RUNNING.value, FutureStatus.PENDING.value))
            self._conn.commit()

    def cancel(self, future_id: str, principal: str) -> bool:
        with self._lock:
            cur = self._conn.execute("UPDATE futures SET status=?,error=?,completed_at=? WHERE future_id=? AND principal=? AND status=?", (FutureStatus.CANCELLED.value, "request cancelled", time.time(), int(future_id), principal, FutureStatus.PENDING.value))
            self._conn.commit()
            return cur.rowcount == 1

    def get_future(self, future_id: str, principal: str | None = None) -> dict[str, Any] | None:
        try:
            fid = int(future_id)
        except ValueError:
            return None
        query = "SELECT * FROM futures WHERE future_id=?" + (" AND principal=?" if principal else "")
        args = (fid, principal) if principal else (fid,)
        with self._lock:
            row = self._conn.execute(query, args).fetchone()
        if not row:
            return None
        result = dict(row)
        result["payload"] = json.loads(result["payload"])
        result["result"] = json.loads(result["result"]) if result["result"] else None
        return result

    def recover_operations(self) -> list[Operation]:
        with self._lock:
            self._conn.execute("UPDATE futures SET status=?,error=?,completed_at=? WHERE status=?", (FutureStatus.FAILED.value, "service restarted while operation was running; outcome is indeterminate", time.time(), FutureStatus.RUNNING.value))
            rows = self._conn.execute("SELECT * FROM futures WHERE status=? ORDER BY future_id", (FutureStatus.PENDING.value,)).fetchall()
            self._conn.commit()
        return [Operation(str(r["future_id"]), OperationKind(r["kind"]), r["model_id"], json.loads(r["payload"]), r["principal"]) for r in rows]

    def pending_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM futures WHERE status IN (?,?)", (FutureStatus.PENDING.value, FutureStatus.RUNNING.value)).fetchone()[0])

    def put_checkpoint(self, model_id: str, principal: str, checkpoint_id: str, kind: str, *, overwrite: bool = False, ttl_seconds: int | None = None) -> None:
        expires = time.time() + ttl_seconds if ttl_seconds is not None else None
        with self._lock:
            if overwrite:
                self._conn.execute("DELETE FROM checkpoints WHERE model_id=? AND checkpoint_id=? AND kind=? AND principal=?", (model_id, checkpoint_id, kind, principal))
            self._conn.execute(
                "INSERT INTO checkpoints(model_id,principal,checkpoint_id,kind,status,created_at,expires_at,public,weight_version) VALUES(?,?,?,?,?,?,?,?,?)",
                (model_id, principal, checkpoint_id, kind, "pending", time.time(), expires, 0, 0),
            )
            self._conn.commit()

    def set_checkpoint_weight_version(self, model_id: str, checkpoint_id: str, kind: str, weight_version: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE checkpoints SET weight_version=? WHERE model_id=? AND checkpoint_id=? AND kind=?",
                (weight_version, model_id, checkpoint_id, kind),
            )
            self._conn.commit()

    def get_checkpoint_weight_version(self, model_id: str, checkpoint_id: str, kind: str) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT weight_version FROM checkpoints WHERE model_id=? AND checkpoint_id=? AND kind=?",
                (model_id, checkpoint_id, kind),
            ).fetchone()
        return int(row[0]) if row is not None else None

    def latest_completed_training_checkpoint(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE model_id=? AND kind='training' AND status='completed' ORDER BY weight_version DESC, created_at DESC LIMIT 1",
                (model_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def set_checkpoint_status(self, model_id: str, checkpoint_id: str, kind: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE checkpoints SET status=? WHERE model_id=? AND checkpoint_id=? AND kind=?", (status, model_id, checkpoint_id, kind))
            self._conn.commit()

    def checkpoint_ready(self, model_id: str, checkpoint_id: str, kind: str, principal: str | None = None) -> bool:
        query = "SELECT status,expires_at,public FROM checkpoints WHERE model_id=? AND checkpoint_id=? AND kind=?"
        args: tuple[Any, ...] = (model_id, checkpoint_id, kind)
        if principal:
            query += " AND (principal=? OR public=1)"
            args += (principal,)
        with self._lock:
            row = self._conn.execute(query, args).fetchone()
            return bool(row and row[0] == "completed" and (row[1] is None or row[1] > time.time()))

    def cleanup_expired(self) -> list[dict[str, Any]]:
        with self._lock:
            now = time.time()
            rows = [dict(row) for row in self._conn.execute("SELECT * FROM checkpoints WHERE expires_at IS NOT NULL AND expires_at<=?", (now,))]
            self._conn.execute("DELETE FROM checkpoints WHERE expires_at IS NOT NULL AND expires_at<=?", (now,))
            self._conn.commit()
            return rows

    def list_checkpoints(self, principal: str, model_id: str | None = None, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        query = "SELECT * FROM checkpoints WHERE principal=?"
        args: list[Any] = [principal]
        if model_id:
            query += " AND model_id=?"
            args.append(model_id)
        query += " AND (expires_at IS NULL OR expires_at>?) ORDER BY created_at DESC LIMIT ? OFFSET ?"
        args.extend([time.time(), limit, offset])
        with self._lock:
            return [dict(r) for r in self._conn.execute(query, args)]

    def mutate_checkpoint(self, model_id: str, principal: str, checkpoint_id: str, field: str, value: Any) -> bool:
        if field not in {"public", "expires_at"}:
            raise ValueError(field)
        with self._lock:
            cur = self._conn.execute(f"UPDATE checkpoints SET {field}=? WHERE model_id=? AND checkpoint_id=? AND principal=?", (value, model_id, checkpoint_id, principal))
            self._conn.commit()
            return cur.rowcount > 0

    def delete_checkpoint(self, model_id: str, principal: str, checkpoint_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM checkpoints WHERE model_id=? AND checkpoint_id=? AND principal=?", (model_id, checkpoint_id, principal))
            self._conn.commit()
            return cur.rowcount > 0

    def audit(self, principal: str, event: str, model_id: str | None = None, tinker_path: str | None = None) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO audit(principal,timestamp,event,model_id,tinker_path) VALUES(?,?,?,?,?)", (principal, time.time(), event, model_id, tinker_path))
            self._conn.commit()

    def audit_log(self, principal: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute("SELECT timestamp,event,model_id,tinker_path FROM audit WHERE principal=? ORDER BY timestamp DESC", (principal,))]


class _CompatRow(dict):
    def __init__(self, mapping: Any):
        super().__init__(mapping)
        self._values = list(mapping.values())

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return self._values[key]
        return super().__getitem__(key)


class _CompatResult:
    def __init__(self, result: Any, rows: list[_CompatRow]):
        self.rowcount = result.rowcount
        self._rows = rows
        self.lastrowid = rows[0][0] if rows else getattr(result, "lastrowid", None)

    def fetchone(self) -> _CompatRow | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[_CompatRow]:
        return self._rows

    def __iter__(self):
        return iter(self._rows)


class _SQLAlchemyConnectionAdapter:
    """Expose the small sqlite3 connection surface used by ``SQLiteStore``."""

    def __init__(self, engine: Any):
        self.engine = engine

    @staticmethod
    def statement(sql: str) -> tuple[str, bool]:
        returning = sql.lstrip().upper().startswith("INSERT INTO FUTURES")
        if returning:
            sql += " RETURNING future_id"
        index = 0
        while "?" in sql:
            sql = sql.replace("?", f":p{index}", 1)
            index += 1
        return sql, returning

    def execute(self, sql: str, args: Any = ()) -> _CompatResult:
        from sqlalchemy import text

        statement, _ = self.statement(sql)
        parameters = {f"p{index}": value for index, value in enumerate(args)}
        with self.engine.begin() as connection:
            result = connection.execute(text(statement), parameters)
            rows = [_CompatRow(row._mapping) for row in result] if result.returns_rows else []
            return _CompatResult(result, rows)

    def executescript(self, script: str) -> None:
        from sqlalchemy import text

        postgresql_script = script.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "BIGSERIAL PRIMARY KEY")
        with self.engine.begin() as connection:
            for statement in postgresql_script.split(";"):
                if statement.strip():
                    connection.execute(text(statement))

    def commit(self) -> None:
        # Every execute uses engine.begin(), so it has already committed.
        return None

    def close(self) -> None:
        self.engine.dispose()


class PostgreSQLStore(SQLiteStore):
    """PostgreSQL implementation sharing SQLiteStore's transactional behavior."""

    def __init__(self, database_url: str):
        from sqlalchemy import create_engine

        sync_url = database_url.replace("postgresql+asyncpg://", "postgresql+psycopg://")
        self.engine = create_engine(sync_url, pool_pre_ping=True)
        self._lock = threading.RLock()
        self.submission_lock = threading.RLock()
        self._conn = _SQLAlchemyConnectionAdapter(self.engine)
        self._conn.executescript(_SCHEMA)
        # Lightweight test adapters do not expose ``begin``. Real SQLAlchemy
        # engines do, and receive the idempotent production migration below.
        if hasattr(self.engine, "begin"):
            for statement in (
                "ALTER TABLE models ADD COLUMN IF NOT EXISTS weight_version INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE checkpoints ADD COLUMN IF NOT EXISTS weight_version INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE sampling_sessions ADD COLUMN IF NOT EXISTS model_id TEXT",
                "ALTER TABLE sampling_sessions ADD COLUMN IF NOT EXISTS checkpoint_id TEXT",
                "ALTER TABLE sampling_sessions ADD COLUMN IF NOT EXISTS weight_version INTEGER NOT NULL DEFAULT 0",
                "ALTER TABLE sampling_sessions ADD COLUMN IF NOT EXISTS adapter_name TEXT",
            ):
                self._conn.execute(statement)

    @staticmethod
    def claim_sql() -> str:
        sql, _ = _SQLAlchemyConnectionAdapter.statement("UPDATE futures SET status=? WHERE future_id=? AND status=?")
        return sql


def create_store(database_url: str) -> SQLiteStore | PostgreSQLStore:
    if database_url.startswith("sqlite"):
        return SQLiteStore(database_url)
    if database_url.startswith("postgresql"):
        return PostgreSQLStore(database_url)
    raise ValueError("unsupported database URL")


Store = SQLiteStore

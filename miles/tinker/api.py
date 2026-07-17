"""Tinker 0.22.3 compatible CPU control plane.

Protocol layout is adapted from SkyRL (Apache-2.0), NovaSkyAI commit
0835f2145b2b. See NOTICE. SkyRL is not a runtime dependency.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from .checkpoints import CheckpointMetadataStore, validate_identifier
from .config import ServiceConfig
from .scheduler import Scheduler
from .store import create_store
from .types import BackendProtocol, FutureStatus, ModelInput, OperationKind, TinkerPath

REQUESTS = Counter("miles_tinker_http_requests_total", "Tinker HTTP requests", ["method", "route", "status"])
FUTURES = Counter("miles_tinker_futures_total", "Submitted Tinker futures", ["kind"])
PENDING = Gauge("miles_tinker_pending_futures", "Submitted futures not yet terminal")


def _principal(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def _now_iso(timestamp: float | None = None) -> str:
    return datetime.fromtimestamp(timestamp or time.time(), UTC).isoformat()


def create_app(config: ServiceConfig, backend: BackendProtocol) -> FastAPI:
    store = create_store(config.database_url)
    checkpoints = CheckpointMetadataStore(config.checkpoint_dir)
    scheduler = Scheduler(store, backend, checkpoints)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        scheduler.recover()
        app.state.admitting = True
        yield
        app.state.admitting = False
        scheduler.close()
        close_backend = getattr(backend, "close", None)
        if close_backend is not None:
            close_backend()
        store.close()

    app = FastAPI(title="Miles Tinker-compatible service", version="0.2.0", lifespan=lifespan)
    app.state.config = config
    app.state.store = store
    app.state.scheduler = scheduler
    app.state.backend = backend
    app.state.admitting = True

    def valid_download_signature(request: Request) -> str | None:
        if not request.url.path.endswith("/download"):
            return None
        principal = request.query_params.get("principal")
        expires = request.query_params.get("expires")
        token = request.query_params.get("token")
        if not principal or not expires or not token:
            return None
        try:
            if int(expires) < int(time.time()):
                return None
        except ValueError:
            return None
        message = f"{principal}:{request.url.path}:{expires}".encode()
        expected = hmac.new(sorted(config.api_keys)[0].encode(), message, hashlib.sha256).hexdigest()
        return principal if hmac.compare_digest(expected, token) else None

    @app.middleware("http")
    async def authenticate_and_measure(request: Request, call_next):
        signed_principal = valid_download_signature(request)
        public = request.url.path in {"/", "/api/v1/healthz"} or signed_principal is not None
        if not app.state.admitting and not public:
            response = JSONResponse(status_code=503, content={"detail": "service is shutting down"})
        else:
            x_key = request.headers.get("x-api-key")
            authorization = request.headers.get("authorization", "")
            bearer = authorization[7:] if authorization.lower().startswith("bearer ") else None
            supplied = x_key or bearer
            if not public and (supplied is None or not any(hmac.compare_digest(supplied, key) for key in config.api_keys)):
                response = JSONResponse(status_code=401, content={"detail": "invalid API key"}, headers={"WWW-Authenticate": "Bearer"})
            else:
                request.state.principal = signed_principal or (_principal(supplied) if supplied else "public")
                response = await call_next(request)
        route = request.scope.get("route")
        template = getattr(route, "path", "unmatched")
        REQUESTS.labels(request.method, template, str(response.status_code)).inc()
        return response

    def require_model(model_id: str, principal: str) -> dict[str, Any]:
        model = store.get_model(model_id, principal)
        if model is None:
            raise HTTPException(404, "Model not found")
        return model

    def submit(principal: str, kind: OperationKind, model_id: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        with store.submission_lock:
            operation = store.create_future(principal, kind, model_id, payload)
            scheduler.submit(operation)
        FUTURES.labels(kind.value).inc()
        return {"request_id": operation.future_id, "model_id": model_id}

    def validate_input(value: dict[str, Any]) -> None:
        try:
            ModelInput.model_validate(value)
        except Exception as exc:
            raise HTTPException(422, f"invalid model input: {exc}") from exc

    def cleanup_expired() -> None:
        for row in store.cleanup_expired():
            checkpoints.delete(row["model_id"], row["checkpoint_id"], sampler=row["kind"] == "sampler")

    def checkpoint_dict(row: dict[str, Any]) -> dict[str, Any]:
        sampler = row["kind"] == "sampler"
        return {
            "checkpoint_id": row["checkpoint_id"],
            "checkpoint_type": row["kind"],
            "time": _now_iso(row["created_at"]),
            "tinker_path": f"tinker://{row['model_id']}/{'sampler_weights' if sampler else 'weights'}/{row['checkpoint_id']}",
            "size_bytes": None,
            "public": bool(row["public"]),
            "expires_at": _now_iso(row["expires_at"]) if row["expires_at"] else None,
        }

    def training_run(model: dict[str, Any], principal: str) -> dict[str, Any]:
        rows = store.list_checkpoints(principal, model["model_id"])
        training = next((checkpoint_dict(row) for row in rows if row["kind"] == "training"), None)
        sampler = next((checkpoint_dict(row) for row in rows if row["kind"] == "sampler"), None)
        lora = model["lora_config"] or {}
        rank = lora.get("rank", 0)
        return {
            "training_run_id": model["model_id"],
            "base_model": model["base_model"],
            "model_owner": principal,
            "is_lora": rank > 0,
            "corrupted": False,
            "lora_rank": rank if rank > 0 else None,
            "last_request_time": _now_iso(model["created_at"]),
            "last_checkpoint": training,
            "last_sampler_checkpoint": sampler,
            "user_metadata": model["user_metadata"],
        }

    def parse_checkpoint_path(model_id: str, checkpoint_path: str, principal: str) -> tuple[str, str]:
        parts = checkpoint_path.split("/", 1)
        if len(parts) == 2 and parts[0] in {"weights", "sampler_weights"}:
            kind, checkpoint_id = ("training" if parts[0] == "weights" else "sampler"), parts[1]
        else:
            checkpoint_id = checkpoint_path
            rows = store.list_checkpoints(principal, model_id)
            match = next((row for row in rows if row["checkpoint_id"] == checkpoint_id), None)
            if not match:
                raise HTTPException(404, "Checkpoint not found")
            kind = match["kind"]
        try:
            validate_identifier(checkpoint_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return kind, checkpoint_id

    @app.get("/")
    async def root():
        return {"service": "miles-tinker", "status": "ok"}

    @app.get("/api/v1/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        PENDING.set(store.pending_count())
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/api/v1/client/config")
    async def client_config(_: dict[str, Any]):
        return {"pjwt_auth_enabled": False, "proto_write_fwdbwd": False, "fwd_via_fwdbwd": False, "use_pyqwest_transport": False, "parallel_fwdbwd_chunks": True}

    @app.post("/api/v1/auth/token")
    async def auth_token(request: Request):
        return {"jwt": request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ")}

    @app.get("/api/v1/get_server_capabilities")
    async def capabilities():
        return {"supported_models": [{"model_name": name} for name in config.supported_models]}

    @app.post("/api/v1/create_session")
    async def create_session(body: dict[str, Any], request: Request):
        session_id = f"session_{uuid4().hex}"
        store.create_session(session_id, request.state.principal, body)
        return {"type": "create_session", "session_id": session_id}

    @app.post("/api/v1/session_heartbeat")
    async def heartbeat(body: dict[str, Any], request: Request):
        if not store.heartbeat(str(body.get("session_id", "")), request.state.principal):
            raise HTTPException(404, "Session not found")
        return {"type": "session_heartbeat"}

    @app.post("/api/v1/create_model")
    async def create_model(body: dict[str, Any], request: Request):
        principal = request.state.principal
        if not store.session_exists(str(body.get("session_id", "")), principal):
            raise HTTPException(404, "Session not found")
        if body.get("base_model") not in config.supported_models:
            raise HTTPException(400, "Unsupported base model")
        lora = body.get("lora_config")
        if lora is not None and (not isinstance(lora.get("rank"), int) or lora["rank"] < 0):
            raise HTTPException(422, "LoRA rank must be a non-negative integer")
        model_id = f"model_{uuid4().hex}"
        with store.submission_lock:
            store.create_model(model_id, principal, body)
            response = submit(principal, OperationKind.CREATE_MODEL, model_id, {"base_model": body["base_model"], "lora_config": lora})
        return response

    @app.post("/api/v1/get_info")
    async def get_info(body: dict[str, Any], request: Request):
        model = require_model(str(body.get("model_id", "")), request.state.principal)
        lora = model["lora_config"] or {}
        rank = lora.get("rank", 0)
        return {"type": "get_info", "model_id": model["model_id"], "model_name": model["base_model"], "is_lora": rank > 0, "lora_rank": rank if rank > 0 else None, "model_data": {"model_name": model["base_model"], "tokenizer_id": model["base_model"]}}

    def validate_training_payload(payload: dict[str, Any]) -> None:
        # tinker 0.22.3 forward_backward_custom computes gradients client-side and
        # sends ordinary importance-sampling tensors. Older/private clients have
        # used these serialized-callable spellings; reject them recursively.
        callable_keys = {"custom_loss", "loss_fn_bytes", "loss_fn_pickle", "serialized_loss_fn", "callable", "pickled_callable"}

        def contains_serialized_callable(value: Any) -> bool:
            if isinstance(value, dict):
                return any(key.lower() in callable_keys or "pickle" in key.lower() or "callable" in key.lower() or contains_serialized_callable(item) for key, item in value.items())
            if isinstance(value, list):
                return any(contains_serialized_callable(item) for item in value)
            return False

        serialized = contains_serialized_callable(payload) or payload.get("loss_fn") in {"custom", "trusted_custom", "serialized_callable"}
        if serialized and not config.allow_trusted_custom_loss:
            raise HTTPException(403, "trusted serialized custom loss is disabled")
        data = payload.get("data")
        if not isinstance(data, list) or not data:
            raise HTTPException(422, "data must be a non-empty list")
        for datum in data:
            validate_input(datum.get("model_input", {}))

    @app.post("/api/v1/forward")
    async def forward(body: dict[str, Any], request: Request):
        model_id = str(body.get("model_id", ""))
        require_model(model_id, request.state.principal)
        payload = body.get("forward_input") or {}
        validate_training_payload(payload)
        return submit(request.state.principal, OperationKind.FORWARD, model_id, payload)

    @app.post("/api/v1/forward_backward")
    async def forward_backward(body: dict[str, Any], request: Request):
        model_id = str(body.get("model_id", ""))
        require_model(model_id, request.state.principal)
        payload = body.get("forward_backward_input") or {}
        validate_training_payload(payload)
        return submit(request.state.principal, OperationKind.FORWARD_BACKWARD, model_id, payload)

    @app.post("/api/v1/optim_step")
    async def optim_step(body: dict[str, Any], request: Request):
        model_id = str(body.get("model_id", ""))
        require_model(model_id, request.state.principal)
        return submit(request.state.principal, OperationKind.OPTIM_STEP, model_id, {"adam_params": body.get("adam_params") or {}})

    def save_common(body: dict[str, Any], request: Request, *, sampler: bool) -> dict[str, Any]:
        principal = request.state.principal
        model_id = str(body.get("model_id", ""))
        model = require_model(model_id, principal)
        checkpoint_id = body.get("path") or f"ss{body.get('sampling_session_seq_id')}_seq{body.get('seq_id')}"
        try:
            validate_identifier(str(checkpoint_id))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        ttl = body.get("ttl_seconds")
        if ttl is not None and (not isinstance(ttl, int) or ttl <= 0):
            raise HTTPException(422, "ttl_seconds must be positive")
        sampler_id = None
        if sampler and body.get("sampling_session_seq_id") is not None:
            sampler_id = f"sampling_{uuid4().hex}"
            store.create_sampling_session(sampler_id, principal, {"session_id": model["session_id"], "sampling_session_seq_id": body["sampling_session_seq_id"], "model_path": f"tinker://{model_id}/sampler_weights/{checkpoint_id}"})
        try:
            store.put_checkpoint(model_id, principal, str(checkpoint_id), "sampler" if sampler else "training", overwrite=bool(body.get("overwrite", False)), ttl_seconds=ttl)
        except Exception as exc:
            raise HTTPException(409, "checkpoint already exists") from exc
        expires_at = time.time() + ttl if ttl else None
        kind = OperationKind.SAVE_WEIGHTS_FOR_SAMPLER if sampler else OperationKind.SAVE_WEIGHTS
        return submit(principal, kind, model_id, {"checkpoint_id": str(checkpoint_id), "sampling_session_id": sampler_id, "expires_at": expires_at})

    @app.post("/api/v1/save_weights")
    async def save_weights(body: dict[str, Any], request: Request):
        return save_common(body, request, sampler=False)

    @app.post("/api/v1/save_weights_for_sampler")
    async def save_weights_for_sampler(body: dict[str, Any], request: Request):
        return save_common(body, request, sampler=True)

    @app.post("/api/v1/load_weights")
    async def load_weights(body: dict[str, Any], request: Request):
        principal = request.state.principal
        model_id = str(body.get("model_id", ""))
        require_model(model_id, principal)
        parsed = TinkerPath.parse(str(body.get("path", "")))
        if parsed is None or parsed.kind != "weights" or not store.checkpoint_ready(parsed.model_id, parsed.checkpoint_id, "training", principal):
            raise HTTPException(400, "path must reference a completed training checkpoint")
        return submit(principal, OperationKind.LOAD_WEIGHTS, model_id, {"source_model_id": parsed.model_id, "checkpoint_id": parsed.checkpoint_id, "optimizer": bool(body.get("optimizer", False))})

    @app.post("/api/v1/create_sampling_session")
    async def create_sampling_session(body: dict[str, Any], request: Request):
        principal = request.state.principal
        if not store.session_exists(str(body.get("session_id", "")), principal):
            raise HTTPException(404, "Session not found")
        if (body.get("base_model") is None) == (body.get("model_path") is None):
            raise HTTPException(400, "exactly one model source is required")
        sampler_id = f"sampling_{uuid4().hex}"
        store.create_sampling_session(sampler_id, principal, body)
        return {"type": "create_sampling_session", "sampling_session_id": sampler_id}

    @app.get("/api/v1/samplers/{sampler_id}")
    async def get_sampler(sampler_id: str, request: Request):
        sampler = store.get_sampling_session(sampler_id, request.state.principal)
        if not sampler:
            raise HTTPException(404, "Sampler not found")
        base_model = sampler.get("base_model")
        if base_model is None:
            parsed = TinkerPath.parse(sampler["model_path"])
            model = require_model(parsed.model_id if parsed else "", request.state.principal)
            base_model = model["base_model"]
        return {"sampler_id": sampler_id, "base_model": base_model, "model_path": sampler.get("model_path")}

    @app.post("/api/v1/asample")
    async def sample(body: dict[str, Any], request: Request):
        principal = request.state.principal
        validate_input(body.get("prompt", {}))
        model_id = None
        if body.get("sampling_session_id"):
            sampler = store.get_sampling_session(body["sampling_session_id"], principal)
            if not sampler:
                raise HTTPException(404, "Sampling session not found")
            body = dict(body) | {"base_model": sampler.get("base_model"), "model_path": sampler.get("model_path")}
        if body.get("model_path"):
            parsed = TinkerPath.parse(body["model_path"])
            if parsed is None or parsed.kind not in {"", "sampler_weights"} or not store.checkpoint_ready(parsed.model_id, parsed.checkpoint_id, "sampler", principal):
                raise HTTPException(400, "model_path must reference completed sampler weights")
            model_id = parsed.model_id
        elif not body.get("base_model"):
            raise HTTPException(400, "a model source is required")
        return submit(principal, OperationKind.SAMPLE, model_id, body)

    @app.post("/api/v1/retrieve_future")
    async def retrieve_future(body: dict[str, Any], request: Request):
        future = store.get_future(str(body.get("request_id", "")), request.state.principal)
        if not future:
            raise HTTPException(404, "Future not found")
        status = FutureStatus(future["status"])
        if status in {FutureStatus.PENDING, FutureStatus.RUNNING}:
            return {"type": "try_again", "request_id": str(future["future_id"]), "queue_state": "active"}
        if status == FutureStatus.COMPLETED:
            return future["result"]
        return {"error": future["error"] or status.value, "category": "server" if status == FutureStatus.FAILED else "user"}

    @app.delete("/api/v1/futures/{future_id}")
    async def cancel_future(future_id: str, request: Request):
        if not store.cancel(future_id, request.state.principal):
            raise HTTPException(409, "future is unavailable, running, or terminal")
        return {"request_id": future_id, "status": "cancelled"}

    @app.post("/api/v1/unload_model")
    async def unload(body: dict[str, Any], request: Request):
        model_id = str(body.get("model_id", ""))
        require_model(model_id, request.state.principal)
        return submit(request.state.principal, OperationKind.UNLOAD_MODEL, model_id, {})

    @app.post("/api/v1/weights_info")
    async def weights_info(body: dict[str, Any], request: Request):
        parsed = TinkerPath.parse(str(body.get("tinker_path", "")))
        if parsed is None:
            raise HTTPException(400, "invalid tinker path")
        model = require_model(parsed.model_id, request.state.principal)
        lora = model["lora_config"] or {}
        rank = lora.get("rank", 0)
        return {"base_model": model["base_model"], "is_lora": rank > 0, "lora_rank": rank if rank > 0 else None, "train_unembed": lora.get("train_unembed"), "train_mlp": lora.get("train_mlp"), "train_attn": lora.get("train_attn")}

    # RestClient administration routes.
    @app.get("/api/v1/training_runs/{model_id}")
    async def get_training_run(model_id: str, request: Request):
        return training_run(require_model(model_id, request.state.principal), request.state.principal)

    @app.get("/api/v1/training_runs")
    async def list_training_runs(request: Request, limit: int = 20, offset: int = 0):
        models = store.list_models(request.state.principal, limit, offset)
        return {"training_runs": [training_run(model, request.state.principal) for model in models], "cursor": {"offset": offset, "limit": limit, "total_count": len(store.list_models(request.state.principal, 100000, 0))}}

    @app.get("/api/v1/training_runs/{model_id}/checkpoints")
    async def list_model_checkpoints(model_id: str, request: Request):
        require_model(model_id, request.state.principal)
        cleanup_expired()
        return {"checkpoints": [checkpoint_dict(row) for row in store.list_checkpoints(request.state.principal, model_id)]}

    @app.get("/api/v1/checkpoints")
    async def list_user_checkpoints(request: Request, limit: int = 100, offset: int = 0):
        cleanup_expired()
        all_rows = store.list_checkpoints(request.state.principal, None, 100000, 0)
        rows = all_rows[offset : offset + limit]
        return {"checkpoints": [checkpoint_dict(row) for row in rows], "cursor": {"offset": offset, "limit": limit, "total_count": len(all_rows)}}

    @app.get("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_path:path}/archive")
    async def checkpoint_archive(model_id: str, checkpoint_path: str, request: Request):
        kind, checkpoint_id = parse_checkpoint_path(model_id, checkpoint_path, request.state.principal)
        if not store.checkpoint_ready(model_id, checkpoint_id, kind, request.state.principal):
            raise HTTPException(404, "Checkpoint not found")
        expires_at = datetime.now(UTC) + timedelta(minutes=15)
        expires = str(int(expires_at.timestamp()))
        path = f"/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_path}/download"
        principal = request.state.principal
        token = hmac.new(sorted(config.api_keys)[0].encode(), f"{principal}:{path}:{expires}".encode(), hashlib.sha256).hexdigest()
        return {
            "url": f"{str(request.base_url).rstrip('/')}{path}?principal={principal}&expires={expires}&token={token}",
            "expires": expires_at.isoformat(),
        }

    @app.get("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_path:path}/download")
    async def checkpoint_download(model_id: str, checkpoint_path: str, request: Request):
        kind, checkpoint_id = parse_checkpoint_path(model_id, checkpoint_path, request.state.principal)
        path = checkpoints._path(model_id, checkpoint_id, sampler=kind == "sampler")
        if not path.exists():
            raise HTTPException(404, "Checkpoint archive not found")
        return FileResponse(path, media_type="application/json", filename=f"{checkpoint_id}.json")

    @app.delete("/api/v1/training_runs/{model_id}/checkpoints/{kind_segment}/{checkpoint_id}", status_code=204)
    async def delete_checkpoint(model_id: str, kind_segment: str, checkpoint_id: str, request: Request):
        if kind_segment not in {"weights", "sampler_weights"}:
            raise HTTPException(404, "Checkpoint not found")
        try:
            validate_identifier(checkpoint_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not store.delete_checkpoint(model_id, request.state.principal, checkpoint_id):
            raise HTTPException(404, "Checkpoint not found")
        checkpoints.delete(model_id, checkpoint_id, sampler=kind_segment == "sampler_weights")
        store.audit(request.state.principal, "checkpoint.delete", model_id)
        return Response(status_code=204)

    @app.delete("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_id}", status_code=204)
    async def delete_checkpoint_by_id(model_id: str, checkpoint_id: str, request: Request):
        kind, checkpoint_id = parse_checkpoint_path(model_id, checkpoint_id, request.state.principal)
        if not store.delete_checkpoint(model_id, request.state.principal, checkpoint_id):
            raise HTTPException(404, "Checkpoint not found")
        checkpoints.delete(model_id, checkpoint_id, sampler=kind == "sampler")
        store.audit(request.state.principal, "checkpoint.delete", model_id)
        return Response(status_code=204)

    @app.post("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_path:path}/publish", status_code=204)
    async def publish_checkpoint(model_id: str, checkpoint_path: str, request: Request):
        _, checkpoint_id = parse_checkpoint_path(model_id, checkpoint_path, request.state.principal)
        if not store.mutate_checkpoint(model_id, request.state.principal, checkpoint_id, "public", 1):
            raise HTTPException(404, "Checkpoint not found")
        store.audit(request.state.principal, "checkpoint.publish", model_id)
        return Response(status_code=204)

    @app.delete("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_path:path}/publish", status_code=204)
    async def unpublish_checkpoint(model_id: str, checkpoint_path: str, request: Request):
        _, checkpoint_id = parse_checkpoint_path(model_id, checkpoint_path, request.state.principal)
        if not store.mutate_checkpoint(model_id, request.state.principal, checkpoint_id, "public", 0):
            raise HTTPException(404, "Checkpoint not found")
        return Response(status_code=204)

    @app.put("/api/v1/training_runs/{model_id}/checkpoints/{checkpoint_path:path}/ttl", status_code=204)
    async def checkpoint_ttl(model_id: str, checkpoint_path: str, body: dict[str, Any], request: Request):
        _, checkpoint_id = parse_checkpoint_path(model_id, checkpoint_path, request.state.principal)
        ttl = body.get("ttl_seconds")
        if ttl is not None and (not isinstance(ttl, int) or ttl <= 0):
            raise HTTPException(400, "ttl_seconds must be positive")
        expires = time.time() + ttl if ttl else None
        if not store.mutate_checkpoint(model_id, request.state.principal, checkpoint_id, "expires_at", expires):
            raise HTTPException(404, "Checkpoint not found")
        return Response(status_code=204)

    @app.get("/api/v1/sessions/{session_id}")
    async def get_session(session_id: str, request: Request):
        if not store.get_session(session_id, request.state.principal):
            raise HTTPException(404, "Session not found")
        return {"training_run_ids": store.models_for_session(session_id, request.state.principal), "sampler_ids": store.samplers_for_session(session_id, request.state.principal)}

    @app.get("/api/v1/sessions")
    async def list_sessions(request: Request, limit: int = 20, offset: int = 0):
        return {"sessions": store.list_sessions(request.state.principal, limit, offset)}

    @app.put("/api/v1/sessions/{session_id}/project", status_code=204)
    async def assign_project(session_id: str, body: dict[str, Any], request: Request):
        if not body.get("project_id"):
            raise HTTPException(400, "project_id is required")
        if not store.assign_project(session_id, request.state.principal, body["project_id"]):
            raise HTTPException(404, "Session not found")
        return Response(status_code=204)

    @app.get("/api/v1/audit")
    async def audit_log(request: Request):
        return {"entries": [{**row, "timestamp": _now_iso(row["timestamp"]), "purpose": None} for row in store.audit_log(request.state.principal)]}

    @app.post("/api/v1/telemetry")
    async def telemetry(_: dict[str, Any]):
        return {"status": "accepted"}

    return app

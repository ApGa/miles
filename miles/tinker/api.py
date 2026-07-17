"""FastAPI implementation of the Tinker 0.22.3 HTTP protocol.

Protocol shapes and route layout are adapted from SkyRL's Apache-2.0 Tinker
service at NovaSkyAI commit 0835f2145b2b. This is an independent adaptation;
SkyRL is not imported at runtime. See NOTICE.
"""

from __future__ import annotations

import hmac
import re
import time
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

from .backend import BackendProtocol
from .checkpoints import CheckpointMetadataStore
from .config import ServiceConfig
from .scheduler import Scheduler
from .store import Store
from .types import FutureStatus, ModelInput, OperationKind, TinkerPath

REQUESTS = Counter("miles_tinker_http_requests_total", "Tinker HTTP requests", ["method", "path", "status"])
FUTURES = Counter("miles_tinker_futures_total", "Submitted Tinker futures", ["kind"])
PENDING = Gauge("miles_tinker_pending_futures", "Submitted futures not yet terminal")
_CHECKPOINT_ID = re.compile(r"^[A-Za-z0-9_-]{1,255}$")


def create_app(config: ServiceConfig, backend: BackendProtocol) -> FastAPI:
    if not config.database_url.startswith("sqlite"):
        # Configuration accepts PostgreSQL URLs so deployments can select the SQLAlchemy
        # adapter without changing their configuration. This CPU reference store is SQLite.
        raise RuntimeError("PostgreSQL execution requires the optional SQLAlchemy store adapter")
    store = Store(config.database_url)
    checkpoints = CheckpointMetadataStore(config.checkpoint_dir)
    scheduler = Scheduler(store, backend, checkpoints)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        scheduler.close()
        store.close()

    app = FastAPI(title="Miles Tinker-compatible service", version="0.1.0", lifespan=lifespan)
    app.state.config = config
    app.state.store = store
    app.state.scheduler = scheduler
    app.state.backend = backend

    @app.middleware("http")
    async def authenticate_and_measure(request: Request, call_next):
        if request.url.path in {"/", "/api/v1/healthz"}:
            response = await call_next(request)
        else:
            x_key = request.headers.get("x-api-key")
            authorization = request.headers.get("authorization", "")
            bearer = authorization[7:] if authorization.lower().startswith("bearer ") else None
            supplied = x_key or bearer
            if supplied is None or not any(hmac.compare_digest(supplied, key) for key in config.api_keys):
                response = JSONResponse(status_code=401, content={"detail": "invalid API key"}, headers={"WWW-Authenticate": "Bearer"})
            else:
                response = await call_next(request)
        REQUESTS.labels(request.method, request.url.path, str(response.status_code)).inc()
        return response

    def require_model(model_id: str) -> dict[str, Any]:
        model = store.get_model(model_id)
        if model is None:
            raise HTTPException(404, "Model not found")
        return model

    def submit(kind: OperationKind, model_id: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        operation = store.create_future(kind, model_id, payload)
        FUTURES.labels(kind.value).inc()
        scheduler.submit(operation)
        return {"request_id": operation.future_id, "model_id": model_id}

    def validate_input(value: dict[str, Any]) -> None:
        try:
            ModelInput.model_validate(value)
        except Exception as exc:
            raise HTTPException(422, f"invalid model input: {exc}") from exc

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

    @app.get("/api/v1/get_server_capabilities")
    async def capabilities():
        return {"supported_models": [{"model_name": name} for name in config.supported_models]}

    @app.post("/api/v1/create_session")
    async def create_session(body: dict[str, Any]):
        session_id = f"session_{uuid4().hex}"
        store.create_session(session_id, body)
        return {"type": "create_session", "session_id": session_id}

    @app.post("/api/v1/session_heartbeat")
    async def heartbeat(body: dict[str, Any]):
        if not store.heartbeat(str(body.get("session_id", ""))):
            raise HTTPException(404, "Session not found")
        return {"type": "session_heartbeat"}

    @app.post("/api/v1/create_model")
    async def create_model(body: dict[str, Any]):
        if not store.session_exists(str(body.get("session_id", ""))):
            raise HTTPException(404, "Session not found")
        if body.get("base_model") not in config.supported_models:
            raise HTTPException(400, "Unsupported base model")
        lora = body.get("lora_config")
        if lora is not None and (not isinstance(lora.get("rank"), int) or lora["rank"] < 0):
            raise HTTPException(422, "LoRA rank must be a non-negative integer")
        model_id = f"model_{uuid4().hex}"
        store.create_model(model_id, body)
        return submit(OperationKind.CREATE_MODEL, model_id, {"base_model": body["base_model"], "lora_config": lora})

    @app.post("/api/v1/get_info")
    async def get_info(body: dict[str, Any]):
        model = require_model(str(body.get("model_id", "")))
        lora = model["lora_config"]
        rank = lora.get("rank") if lora else 0
        return {"type": "get_info", "model_id": model["model_id"], "model_name": model["base_model"], "is_lora": bool(rank > 0), "lora_rank": rank if rank > 0 else None, "model_data": {"model_name": model["base_model"], "tokenizer_id": model["base_model"]}}

    def validate_training_payload(payload: dict[str, Any]) -> None:
        if payload.get("loss_fn") in {"custom", "trusted_custom"} or "custom_loss" in payload:
            if not config.allow_trusted_custom_loss:
                raise HTTPException(403, "trusted pickled custom loss is disabled")
        data = payload.get("data")
        if not isinstance(data, list) or not data:
            raise HTTPException(422, "data must be a non-empty list")
        for datum in data:
            validate_input(datum.get("model_input", {}))

    @app.post("/api/v1/forward")
    async def forward(body: dict[str, Any]):
        model_id = str(body.get("model_id", "")); require_model(model_id)
        payload = body.get("forward_input") or {}
        validate_training_payload(payload)
        return submit(OperationKind.FORWARD, model_id, payload)

    @app.post("/api/v1/forward_backward")
    async def forward_backward(body: dict[str, Any]):
        model_id = str(body.get("model_id", "")); require_model(model_id)
        payload = body.get("forward_backward_input") or {}
        validate_training_payload(payload)
        return submit(OperationKind.FORWARD_BACKWARD, model_id, payload)

    @app.post("/api/v1/optim_step")
    async def optim_step(body: dict[str, Any]):
        model_id = str(body.get("model_id", "")); require_model(model_id)
        return submit(OperationKind.OPTIM_STEP, model_id, {"adam_params": body.get("adam_params") or {}})

    @app.post("/api/v1/save_weights")
    async def save_weights(body: dict[str, Any]):
        model_id = str(body.get("model_id", "")); require_model(model_id)
        checkpoint_id = str(body.get("path", ""))
        if not _CHECKPOINT_ID.fullmatch(checkpoint_id):
            raise HTTPException(422, "invalid checkpoint name")
        try: store.put_checkpoint(model_id, checkpoint_id, "training")
        except Exception as exc: raise HTTPException(409, "checkpoint already exists") from exc
        return submit(OperationKind.SAVE_WEIGHTS, model_id, {"checkpoint_id": checkpoint_id})

    @app.post("/api/v1/save_weights_for_sampler")
    async def save_weights_for_sampler(body: dict[str, Any]):
        model_id = str(body.get("model_id", "")); model = require_model(model_id)
        checkpoint_id = body.get("path") or f"ss{body.get('sampling_session_seq_id')}_seq{body.get('seq_id')}"
        if not _CHECKPOINT_ID.fullmatch(str(checkpoint_id)):
            raise HTTPException(422, "invalid checkpoint name")
        sampler_id = None
        if body.get("sampling_session_seq_id") is not None:
            sampler_id = f"sampling_{uuid4().hex}"
            sampler_body = {"session_id": model["session_id"], "sampling_session_seq_id": body["sampling_session_seq_id"], "model_path": f"tinker://{model_id}/sampler_weights/{checkpoint_id}"}
            store.create_sampling_session(sampler_id, sampler_body)
        try: store.put_checkpoint(model_id, str(checkpoint_id), "sampler")
        except Exception as exc: raise HTTPException(409, "checkpoint already exists") from exc
        return submit(OperationKind.SAVE_WEIGHTS_FOR_SAMPLER, model_id, {"checkpoint_id": str(checkpoint_id), "sampling_session_id": sampler_id})

    @app.post("/api/v1/load_weights")
    async def load_weights(body: dict[str, Any]):
        model_id = str(body.get("model_id", "")); require_model(model_id)
        parsed = TinkerPath.parse(str(body.get("path", "")))
        if parsed is None or parsed.kind != "weights" or not store.checkpoint_ready(parsed.model_id, parsed.checkpoint_id, "training"):
            raise HTTPException(400, "path must reference a completed tinker://.../weights/... checkpoint")
        return submit(OperationKind.LOAD_WEIGHTS, model_id, {"source_model_id": parsed.model_id, "checkpoint_id": parsed.checkpoint_id})

    @app.post("/api/v1/create_sampling_session")
    async def create_sampling_session(body: dict[str, Any]):
        if not store.session_exists(str(body.get("session_id", ""))): raise HTTPException(404, "Session not found")
        if (body.get("base_model") is None) == (body.get("model_path") is None): raise HTTPException(400, "exactly one model source is required")
        sampler_id = f"sampling_{uuid4().hex}"
        store.create_sampling_session(sampler_id, body)
        return {"type": "create_sampling_session", "sampling_session_id": sampler_id}

    @app.get("/api/v1/samplers/{sampler_id}")
    async def get_sampler(sampler_id: str):
        sampler = store.get_sampling_session(sampler_id)
        if not sampler: raise HTTPException(404, "Sampler not found")
        base_model = sampler.get("base_model")
        if base_model is None:
            parsed = TinkerPath.parse(sampler["model_path"]); model = require_model(parsed.model_id if parsed else "")
            base_model = model["base_model"]
        return {"sampler_id": sampler_id, "base_model": base_model, "model_path": sampler.get("model_path")}

    @app.post("/api/v1/asample")
    async def sample(body: dict[str, Any]):
        validate_input(body.get("prompt", {}))
        model_id = None
        if body.get("sampling_session_id"):
            sampler = store.get_sampling_session(body["sampling_session_id"])
            if not sampler: raise HTTPException(404, "Sampling session not found")
            body = dict(body) | {"base_model": sampler.get("base_model"), "model_path": sampler.get("model_path")}
        if body.get("model_path"):
            parsed = TinkerPath.parse(body["model_path"])
            if parsed is None or parsed.kind not in {"", "sampler_weights"} or not store.checkpoint_ready(parsed.model_id, parsed.checkpoint_id, "sampler"):
                raise HTTPException(400, "model_path must reference completed sampler weights")
            model_id = parsed.model_id
        elif not body.get("base_model"):
            raise HTTPException(400, "a model source is required")
        return submit(OperationKind.SAMPLE, model_id, body)

    @app.post("/api/v1/retrieve_future")
    async def retrieve_future(body: dict[str, Any]):
        future = store.get_future(str(body.get("request_id", "")))
        if not future: raise HTTPException(404, "Future not found")
        status = FutureStatus(future["status"])
        if status in {FutureStatus.PENDING, FutureStatus.RUNNING}:
            return {"type": "try_again", "request_id": str(future["future_id"]), "queue_state": "active"}
        if status == FutureStatus.COMPLETED: return future["result"]
        return {"error": future["error"] or status.value, "category": "server" if status == FutureStatus.FAILED else "user"}

    @app.delete("/api/v1/futures/{future_id}")
    async def cancel_future(future_id: str):
        if not store.cancel(future_id): raise HTTPException(409, "future is already running or terminal")
        return {"request_id": future_id, "status": "cancelled"}

    @app.post("/api/v1/unload_model")
    async def unload(body: dict[str, Any]):
        model_id = str(body.get("model_id", "")); require_model(model_id)
        return submit(OperationKind.UNLOAD_MODEL, model_id, {})

    @app.post("/api/v1/weights_info")
    async def weights_info(body: dict[str, Any]):
        parsed = TinkerPath.parse(str(body.get("tinker_path", "")))
        if parsed is None: raise HTTPException(400, "invalid tinker path")
        model = require_model(parsed.model_id); lora = model["lora_config"] or {}; rank = lora.get("rank", 0)
        return {"base_model": model["base_model"], "is_lora": rank > 0, "lora_rank": rank if rank > 0 else None, "train_unembed": lora.get("train_unembed"), "train_mlp": lora.get("train_mlp"), "train_attn": lora.get("train_attn")}

    @app.post("/api/v1/telemetry")
    async def telemetry(_: dict[str, Any]): return {"status": "accepted"}

    return app

from __future__ import annotations

import threading
import time

import httpx

from miles.tinker.config import ServiceConfig
from miles.tinker.store import Store
from miles.tinker.types import OperationKind


HEADERS = {"X-API-Key": "tml-test-key"}


def post(service, path, body):
    return httpx.post(f"{service['url']}{path}", json=body, headers=HEADERS, timeout=5)


def wait_future(service, request_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = post(service, "/api/v1/retrieve_future", {"request_id": request_id})
        data = response.json()
        if data.get("type") != "try_again":
            return data
        time.sleep(0.01)
    raise AssertionError("future did not complete")


def raw_model(service):
    session = post(service, "/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "0.22.3", "type": "create_session"}).json()["session_id"]
    future = post(service, "/api/v1/create_model", {"session_id": session, "model_seq_id": int(time.time_ns()), "base_model": "fake/model", "lora_config": {"rank": 2, "train_mlp": True, "train_attn": True, "train_unembed": True}, "type": "create_model"}).json()
    return wait_future(service, future["request_id"])["model_id"]


def training_body(model_id, model_input=None, loss_fn="cross_entropy"):
    return {
        "model_id": model_id,
        "forward_backward_input": {
            "data": [{"model_input": model_input or {"chunks": [{"type": "encoded_text", "tokens": [1, 2]}]}, "loss_fn_inputs": {"target_tokens": {"data": [2, 3], "dtype": "int64", "shape": [2]}}}],
            "loss_fn": loss_fn,
        },
    }


def test_multimodal_payload_validation_and_trusted_loss_gate(service):
    model_id = raw_model(service)
    vlm = {"chunks": [{"type": "encoded_text", "tokens": [1]}, {"type": "image", "data": "iVBORw0KGgo=", "format": "png", "expected_tokens": 16}, {"type": "image_asset_pointer", "location": "file:///tmp/example.jpeg", "format": "jpeg", "expected_tokens": 8}]}
    accepted = post(service, "/api/v1/forward_backward", training_body(model_id, vlm))
    assert accepted.status_code == 200
    assert "loss_fn_outputs" in wait_future(service, accepted.json()["request_id"])

    malformed = {"chunks": [{"type": "image", "format": "gif", "data": "bad"}]}
    assert post(service, "/api/v1/forward_backward", training_body(model_id, malformed)).status_code == 422

    trusted = training_body(model_id, loss_fn="trusted_custom")
    trusted["forward_backward_input"]["custom_loss"] = "gASV..."
    denied = post(service, "/api/v1/forward_backward", trusted)
    assert denied.status_code == 403
    assert "disabled" in denied.text

    nested = training_body(model_id)
    nested["forward_backward_input"]["loss_fn_config"] = {"pickled_callable": "gASV..."}
    assert post(service, "/api/v1/forward_backward", nested).status_code == 403


def test_pending_future_cancellation_and_model_barrier(service):
    model_id = raw_model(service)
    backend = service["backend"]
    entered = threading.Event()
    release = threading.Event()
    original = backend.forward

    def blocked_forward(target, payload, *, backward):
        if target == model_id:
            entered.set()
            assert release.wait(3)
        return original(target, payload, backward=backward)

    backend.forward = blocked_forward
    first = post(service, "/api/v1/forward_backward", training_body(model_id)).json()["request_id"]
    assert entered.wait(2)
    second = post(service, "/api/v1/optim_step", {"model_id": model_id, "adam_params": {"learning_rate": 0.1}}).json()["request_id"]
    cancelled = httpx.delete(f"{service['url']}/api/v1/futures/{second}", headers=HEADERS)
    assert cancelled.status_code == 200
    release.set()
    assert "loss_fn_outputs" in wait_future(service, first)
    terminal = wait_future(service, second)
    assert terminal["error"] == "request cancelled" and terminal["category"] == "user"
    backend.forward = original


def test_sqlite_wal_and_durable_session_future(tmp_path):
    url = f"sqlite:///{tmp_path / 'durable.db'}"
    first = Store(url)
    first.create_session("session_saved", "principal", {"tags": [], "sdk_version": "0.22.3"})
    operation = first.create_future("principal", OperationKind.SAMPLE, None, {"value": 1})
    with first._lock:
        mode = first._conn.execute("PRAGMA journal_mode").fetchone()[0]
    first.close()

    second = Store(url)
    assert mode == "wal"
    assert second.session_exists("session_saved", "principal")
    assert second.get_future(operation.future_id)["status"] == "pending"
    second.close()


def test_postgresql_url_is_accepted_by_configuration():
    config = ServiceConfig(database_url="postgresql+asyncpg://user:pass@db/service")
    assert config.database_url.startswith("postgresql")


def test_health_bearer_auth_and_prometheus(service):
    assert httpx.get(f"{service['url']}/api/v1/healthz").json() == {"status": "ok"}
    service["app"].state.admitting = False
    try:
        assert post(service, "/api/v1/client/config", {}).status_code == 503
    finally:
        service["app"].state.admitting = True
    metrics = httpx.get(f"{service['url']}/metrics", headers={"Authorization": "Bearer tml-test-key"})
    assert metrics.status_code == 200
    assert "miles_tinker_http_requests_total" in metrics.text

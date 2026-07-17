from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
import httpx
from tinker import ServiceClient, types

from miles.tinker.backend import FakeBackend
from miles.tinker.checkpoints import CheckpointMetadataStore
from miles.tinker.scheduler import Scheduler
from miles.tinker.store import PostgreSQLStore, Store, create_store
from miles.tinker.types import OperationKind

HEADERS = {"X-API-Key": "tml-test-key"}
OTHER = {"X-API-Key": "tml-other-key"}


def post(service, path, body, headers=HEADERS):
    return httpx.post(f"{service['url']}{path}", json=body, headers=headers, timeout=5)


def wait(service, request_id, headers=HEADERS):
    for _ in range(500):
        response = post(service, "/api/v1/retrieve_future", {"request_id": request_id}, headers)
        if response.status_code != 200 or response.json().get("type") != "try_again":
            return response
        time.sleep(0.005)
    raise AssertionError("future did not finish")


def raw_model(service):
    session = post(service, "/api/v1/create_session", {"tags": [], "user_metadata": {}, "sdk_version": "0.22.3"}).json()["session_id"]
    queued = post(service, "/api/v1/create_model", {"session_id": session, "model_seq_id": time.time_ns(), "base_model": "fake/model", "lora_config": {"rank": 2}}).json()
    return session, wait(service, queued["request_id"]).json()["model_id"]


def payload(model_id, marker):
    return {"model_id": model_id, "forward_backward_input": {"loss_fn": "cross_entropy", "data": [{"model_input": {"chunks": [{"type": "encoded_text", "tokens": [marker]}]}, "loss_fn_inputs": {"target_tokens": {"data": [marker], "dtype": "int64"}}}]}}


def test_rest_client_admin_routes_and_checkpoint_lifecycle(service):
    sdk = ServiceClient(api_key="tml-test-key", base_url=service["url"], max_retries=0, project_id="initial")
    training = sdk.create_lora_training_client("fake/model", rank=3)
    saved = training.save_state("admin", ttl_seconds=120).result()
    training.save_state("admin", overwrite=True, ttl_seconds=240).result()
    rest = sdk.create_rest_client()

    run = rest.get_training_run(training.model_id).result()
    assert run.training_run_id == training.model_id and run.lora_rank == 3
    assert any(item.training_run_id == training.model_id for item in rest.list_training_runs().result().training_runs)
    listed = rest.list_checkpoints(training.model_id).result()
    checkpoint = next(item for item in listed.checkpoints if item.checkpoint_id == "admin")
    assert checkpoint.expires_at is not None
    assert rest.list_user_checkpoints().result().cursor.total_count >= 1

    archive = rest.get_checkpoint_archive_url(training.model_id, "admin").result()
    download = httpx.get(archive.url)
    assert download.status_code == 200 and download.json()["checkpoint_id"] == "admin"

    rest.publish_checkpoint_from_tinker_path(saved.path).result()
    assert next(item for item in rest.list_checkpoints(training.model_id).result().checkpoints if item.checkpoint_id == "admin").public
    rest.unpublish_checkpoint_from_tinker_path(saved.path).result()
    rest.set_checkpoint_ttl_from_tinker_path(saved.path, 300).result()

    session_id = sdk.holder.get_session_id()
    assert training.model_id in rest.get_session(session_id).result().training_run_ids
    assert session_id in rest.list_sessions().result().sessions
    rest.assign_session_project(session_id, "project-two").result()
    assert isinstance(rest.get_audit_log().result().entries, list)

    rest.delete_checkpoint_from_tinker_path(saved.path).result()
    assert not rest.list_checkpoints(training.model_id).result().checkpoints

    training.save_state("expires", ttl_seconds=1).result()
    time.sleep(1.05)
    assert not rest.list_checkpoints(training.model_id).result().checkpoints


def test_topk_auth_token_and_principal_isolation(service):
    sdk = ServiceClient(api_key="tml-test-key", base_url=service["url"], max_retries=0)
    sampler = sdk.create_sampling_client(base_model="fake/model")
    result = sampler.sample(types.ModelInput.from_ints([4, 5, 6]), 1, types.SamplingParams(max_tokens=1), topk_prompt_logprobs=2).result()
    assert result.topk_prompt_logprobs == [None, [(5, -0.25), (6, -1.25)], [(6, -0.25), (7, -1.25)]]
    assert post(service, "/api/v1/auth/token", {}).json()["jwt"] == "tml-test-key"

    _, model_id = raw_model(service)
    forbidden = post(service, "/api/v1/get_info", {"model_id": model_id}, OTHER)
    assert forbidden.status_code == 404
    queued = post(service, "/api/v1/optim_step", {"model_id": model_id, "adam_params": {}}, HEADERS).json()
    assert post(service, "/api/v1/retrieve_future", {"request_id": queued["request_id"]}, OTHER).status_code == 404
    assert httpx.delete(f"{service['url']}/api/v1/futures/{queued['request_id']}", headers=OTHER).status_code == 409


def test_concurrent_same_model_submission_follows_durable_ids(service):
    _, model_id = raw_model(service)
    backend = service["backend"]
    original = backend.forward
    observed: list[int] = []
    lock = threading.Lock()

    def recording(target, body, *, backward):
        marker = body["data"][0]["model_input"]["chunks"][0]["tokens"][0]
        with lock:
            observed.append(marker)
        return original(target, body, backward=backward)

    backend.forward = recording
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            responses = list(executor.map(lambda marker: (marker, post(service, "/api/v1/forward_backward", payload(model_id, marker)).json()), range(8)))
        expected = [marker for marker, response in sorted(responses, key=lambda item: int(item[1]["request_id"]))]
        for _, response in responses:
            assert wait(service, response["request_id"]).status_code == 200
        assert observed == expected
    finally:
        backend.forward = original


def test_restart_marks_running_and_replays_pending(tmp_path):
    url = f"sqlite:///{tmp_path / 'restart.db'}"
    principal = "p"
    first = Store(url)
    first.create_session("s", principal, {"sdk_version": "0.22.3"})
    first.create_model("model_restart", principal, {"session_id": "s", "model_seq_id": 0, "base_model": "fake/model", "lora_config": {"rank": 2}})
    first.update_model_status("model_restart", "ready")
    running = first.create_future(principal, OperationKind.OPTIM_STEP, "model_restart", {"adam_params": {}})
    assert first.claim(running.future_id)
    pending = first.create_future(principal, OperationKind.OPTIM_STEP, "model_restart", {"adam_params": {}})
    first.close()

    second = Store(url)
    backend = FakeBackend()
    scheduler = Scheduler(second, backend, CheckpointMetadataStore(tmp_path / "checkpoints"))
    scheduler.recover()
    for _ in range(200):
        if second.get_future(pending.future_id)["status"] == "completed":
            break
        time.sleep(0.005)
    assert "indeterminate" in second.get_future(running.future_id)["error"]
    assert second.get_future(pending.future_id)["status"] == "completed"
    assert ("restore_model", "model_restart") in backend.calls
    scheduler.close()
    second.close()


def test_scheduler_shutdown_drains_active_work(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'shutdown.db'}")
    backend = FakeBackend()
    scheduler = Scheduler(store, backend, CheckpointMetadataStore(tmp_path / "cp"))
    backend.models["m"] = {"base_model": "fake/model", "lora_config": {}, "step": 0, "gradients": 0}
    operation = store.create_future("p", OperationKind.OPTIM_STEP, "m", {"adam_params": {}})
    entered = threading.Event()
    release = threading.Event()
    original = backend.optim_step

    def blocked(model_id, params):
        entered.set()
        release.wait()
        return original(model_id, params)

    backend.optim_step = blocked
    scheduler.submit(operation)
    assert entered.wait(1)
    closer = threading.Thread(target=scheduler.close)
    closer.start()
    time.sleep(0.05)
    assert closer.is_alive()
    release.set()
    closer.join(2)
    assert not closer.is_alive() and store.get_future(operation.future_id)["status"] == "completed"
    store.close()


def test_checkpoint_traversal_and_postgresql_adapter_selection(tmp_path, monkeypatch):
    metadata = CheckpointMetadataStore(tmp_path / "root")
    for bad in ("../escape", "a/b", ""):
        try:
            metadata.write("model", bad, sampler=False, metadata={})
        except ValueError:
            pass
        else:
            raise AssertionError("unsafe identifier accepted")

    captured = {}

    class Engine:
        def dispose(self):
            pass

    monkeypatch.setattr("sqlalchemy.create_engine", lambda url, **kwargs: captured.setdefault("engine", Engine()) or captured.update(url=url))

    # Use an explicit function because the lambda's first truthy value is returned.
    def fake_engine(url, **kwargs):
        captured["url"] = url
        return Engine()

    monkeypatch.setattr("sqlalchemy.create_engine", fake_engine)
    monkeypatch.setattr("miles.tinker.store._SQLAlchemyConnectionAdapter.executescript", lambda self, script: None)
    selected = create_store("postgresql+asyncpg://user:pass@db/control")
    assert isinstance(selected, PostgreSQLStore)
    assert captured["url"].startswith("postgresql+psycopg://")
    assert PostgreSQLStore.claim_sql() == "UPDATE futures SET status=:p0 WHERE future_id=:p1 AND status=:p2"
    selected.close()

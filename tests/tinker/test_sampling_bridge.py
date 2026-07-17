from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
import time
from types import SimpleNamespace

from miles.tinker.miles_backend import MilesBackend, SGLangRolloutAdapter
from miles.tinker.sampling import from_sglang_response, to_sglang_request
from miles.tinker.session import SessionRegistry
from miles.tinker.store import Store


class Trainer:
    def export_sampler(self, request):
        return request

    def close(self):
        pass


class RecordingEngine:
    def __init__(self, base):
        self.base = base
        self.loads = []
        self.loras = []
        self.requests = []

    def load_full_weights(self, path, weight_version):
        self.loads.append((path, str(weight_version)))

    def load_lora(self, path, name):
        self.loras.append((path, name))

    def generate(self, request):
        self.requests.append(request)
        return {
            "meta_info": {
                "output_token_logprobs": [(-0.3, 11, "z")],
                "input_token_logprobs": [None, (-0.2, 2, "b")],
                "input_top_logprobs": [None, [(-0.2, 2, "b"), (-1.0, 3, "c")]],
                "finish_reason": {"type": "stop"},
            }
        }


def make_backend(tmp_path):
    engines = {}

    def engine_factory(base):
        engines[base] = RecordingEngine(base)
        return engines[base]

    bridge = MilesBackend(
        trainer_factory=lambda **kwargs: Trainer(),
        engine_factory=engine_factory,
        checkpoint_root=tmp_path,
    )
    return bridge, engines


def payload(session_id, model_path=None):
    value = {
        "sampling_session_id": session_id,
        "prompt": {
            "chunks": [
                {"type": "encoded_text", "tokens": [1, 2]},
                {"type": "image", "format": "png", "data": "AAAA"},
                {"type": "image_asset_pointer", "format": "jpeg", "location": "file:///x.jpg"},
            ]
        },
        "sampling_params": {"max_tokens": 3, "seed": 7, "temperature": 0.5},
        "prompt_logprobs": True,
        "topk_prompt_logprobs": 2,
    }
    if model_path:
        value["model_path"] = model_path
    return value


def test_independent_sessions_versions_and_unique_lora_names(tmp_path):
    bridge, engines = make_backend(tmp_path)
    bridge.create_model("m", "base", {"rank": 4})
    bridge.models["m"]["weight_version"] = 4
    first = bridge.sessions.bind("session/a", base_model="base", model_path="tinker://m/sampler_weights/c1", model_id="m", checkpoint_id="c1", weight_version=1, is_lora=True)
    second = bridge.sessions.bind("session/b", base_model="base", model_path="tinker://m/sampler_weights/c2", model_id="m", checkpoint_id="c2", weight_version=3, is_lora=True)
    assert first.adapter_name != second.adapter_name

    one = bridge.sample("m", payload("session/a"))
    two = bridge.sample("m", payload("session/b"))
    assert len(engines["base"].loras) == 2
    assert engines["base"].requests[0]["lora_path"] == first.adapter_name
    assert engines["base"].requests[1]["lora_path"] == second.adapter_name
    assert one["metadata"] == {"current_weight_version": 4, "behavior_weight_version": 1, "staleness": 3}
    assert two["metadata"]["staleness"] == 1


def test_only_affected_engine_version_is_loaded(tmp_path):
    bridge, engines = make_backend(tmp_path)
    bridge.sessions.bind("s-a", base_model="base-a", model_path="/weights/a", weight_version=2)
    bridge.sessions.bind("s-b", base_model="base-b", model_path="/weights/b", weight_version=5)
    bridge.sample(None, payload("s-a"))
    bridge.sample(None, payload("s-a"))
    assert engines["base-a"].loads == [("/weights/a", "2")]
    assert "base-b" not in engines
    bridge.sample(None, payload("s-b"))
    assert engines["base-b"].loads == [("/weights/b", "5")]


def test_full_weight_residency_reloads_v1_v2_v1(tmp_path):
    bridge, engines = make_backend(tmp_path)
    bridge.sessions.bind("v1", base_model="base", model_path="/weights/v1", weight_version=1)
    bridge.sessions.bind("v2", base_model="base", model_path="/weights/v2", weight_version=2)

    bridge.sample(None, payload("v1"))
    bridge.sample(None, payload("v2"))
    bridge.sample(None, payload("v1"))

    assert engines["base"].loads == [
        ("/weights/v1", "1"),
        ("/weights/v2", "2"),
        ("/weights/v1", "1"),
    ]


def test_reload_and_generation_are_excluded_by_same_engine_lock(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    class BlockingEngine(RecordingEngine):
        def generate(self, request):
            if not self.requests:
                entered.set()
                assert release.wait(2)
            return super().generate(request)

    engines = {}

    def factory(base):
        engines[base] = BlockingEngine(base)
        return engines[base]

    bridge = MilesBackend(
        trainer_factory=lambda **kwargs: Trainer(),
        engine_factory=factory,
        checkpoint_root=tmp_path,
    )
    bridge.sessions.bind("v1", base_model="base", model_path="/weights/v1", weight_version=1)
    bridge.sessions.bind("v2", base_model="base", model_path="/weights/v2", weight_version=2)
    first = threading.Thread(target=bridge.sample, args=(None, payload("v1")))
    first.start()
    assert entered.wait(1)
    second = threading.Thread(target=bridge.sample, args=(None, payload("v2")))
    second.start()
    time.sleep(0.05)
    assert engines["base"].loads == [("/weights/v1", "1")]
    release.set()
    first.join(2)
    second.join(2)
    assert engines["base"].loads == [("/weights/v1", "1"), ("/weights/v2", "2")]


def test_resolver_handles_coroutines_and_ray_actor_remote(monkeypatch):
    async def coroutine(value):
        await asyncio.sleep(0)
        return value + 1

    assert MilesBackend.resolve_call(coroutine, 2) == 3

    class RemoteMethod:
        def remote(self, value):
            return SimpleNamespace(value=value + 2)

    fake_ray = SimpleNamespace(get=lambda ref: ref.value)
    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    assert MilesBackend.resolve_call(RemoteMethod(), 3) == 5

    class FakeObjectRef:
        def __init__(self, value):
            self.value = value

    FakeObjectRef.__module__ = "ray._raylet"
    assert MilesBackend.resolve_call(lambda: FakeObjectRef(9)) == 9


def test_production_adapter_uses_sglang_disk_and_generation_methods():
    calls = []

    class DiskMethod:
        def remote(self, path, *, weight_version):
            calls.append(("full", path, weight_version))
            return SimpleNamespace(value="loaded")

    class LoRAMethod:
        def remote(self, *, lora_name, lora_path, pinned):
            calls.append(("lora", lora_name, lora_path, pinned))
            return SimpleNamespace(value="adapter-loaded")

    class GenerateMethod:
        def remote(self, request):
            calls.append(("generate", request))
            return SimpleNamespace(value={"ok": True})

    engine = SimpleNamespace(
        update_weights_from_disk=DiskMethod(),
        load_lora_adapter=LoRAMethod(),
        generate=GenerateMethod(),
    )
    adapter = SGLangRolloutAdapter(engine)
    fake_ray = SimpleNamespace(get=lambda ref: ref.value)
    original = sys.modules.get("ray")
    sys.modules["ray"] = fake_ray
    try:
        assert adapter.load_full_weights("/checkpoint", 7) == "loaded"
        assert adapter.load_lora("/adapter", "session-name") == "adapter-loaded"
        assert adapter.generate({"input_ids": [1]}) == {"ok": True}
    finally:
        if original is None:
            sys.modules.pop("ray", None)
        else:
            sys.modules["ray"] = original
    assert calls == [
        ("full", "/checkpoint", "7"),
        ("lora", "session-name", "/adapter", True),
        ("generate", {"input_ids": [1]}),
    ]


def test_sglang_request_and_response_translation():
    request = to_sglang_request(payload("s"), lora_path="adapter")
    assert request["input_ids"] == [1, 2]
    assert request["image_data"] == ["data:image/png;base64,AAAA", "file:///x.jpg"]
    assert request["sampling_params"] == {"max_new_tokens": 3, "sampling_seed": 7, "temperature": 0.5}
    assert request["return_logprob"] and request["top_logprobs_num"] == 2

    result = from_sglang_response(
        {
            "meta_info": {
                "output_token_logprobs": [(-0.4, 8, "x")],
                "input_token_logprobs": [None, (-0.1, 2, "b")],
                "input_top_logprobs": [None, [(-0.1, 2, "b")]],
                "finish_reason": {"type": "length"},
            }
        },
        current_version=6,
        behavior_version=4,
    )
    assert result["sequences"] == [{"tokens": [8], "logprobs": [-0.4], "stop_reason": "length"}]
    assert result["prompt_logprobs"] == [None, -0.1]
    assert result["topk_prompt_logprobs"] == [None, [(2, -0.1)]]
    assert result["metadata"]["staleness"] == 2


def test_sqlite_safe_version_migration_and_registry_recovery(tmp_path):
    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE models (model_id TEXT PRIMARY KEY, principal TEXT, session_id TEXT, model_seq_id INTEGER,
          base_model TEXT, lora_config TEXT, user_metadata TEXT, status TEXT, created_at REAL);
        CREATE TABLE sampling_sessions (sampling_session_id TEXT PRIMARY KEY, principal TEXT, session_id TEXT,
          sampling_session_seq_id INTEGER, base_model TEXT, model_path TEXT, created_at REAL);
        INSERT INTO sampling_sessions VALUES ('sampler','p','s',1,'base','/weights',1.0);
        """
    )
    connection.commit()
    connection.close()

    store = Store(f"sqlite:///{path}")
    columns = {row[1] for row in store._conn.execute("PRAGMA table_info(sampling_sessions)")}
    assert {"model_id", "checkpoint_id", "weight_version", "adapter_name"} <= columns
    registry = SessionRegistry(store)
    registry.bind("sampler", base_model="base", model_path="/weights", weight_version=7, is_lora=True)
    restored = SessionRegistry(store).restore()
    assert restored[0].weight_version == 7 and restored[0].adapter_name == "tinker-sampler"
    store.close()

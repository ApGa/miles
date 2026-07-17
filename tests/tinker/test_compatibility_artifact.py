from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

import httpx
from fastapi.testclient import TestClient
from starlette.routing import Match
from tinker import ServiceClient, types

from miles.tinker import ServiceConfig, create_app
from miles.tinker.backend import FakeBackend
from scripts.launch_tinker_service import build_parser, config_from_args, load_factory, main

ROOT = Path(__file__).parents[2]
COMPATIBILITY = ROOT / "compatibility" / "tinker-0.22.3"
WHEEL_SHA256 = "42b1a571c7a848f756bbedd841b9e2fe17d4dcec6f9fea88aa6da3e01849648f"


def _load(name: str):
    return json.loads((COMPATIBILITY / name).read_text())


def _client(service):
    return ServiceClient(api_key="tml-test-key", base_url=service["url"], max_retries=0)


def _datum():
    return types.Datum(
        model_input=types.ModelInput.from_ints([1, 2, 3]),
        loss_fn_inputs={"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]},
    )


def test_exact_sdk_version_wheel_hash_and_source_inventory():
    contract = _load("sdk-contract.json")
    assert importlib.metadata.version("tinker") == contract["sdk"]["version"] == "0.22.3"
    assert contract["sdk"]["wheel"] == {
        "filename": "tinker-0.22.3-py3-none-any.whl",
        "sha256": WHEEL_SHA256,
        "size_bytes": 232521,
    }
    package_root = Path(__import__("tinker").__file__).parent.parent
    for source in contract["sdk"]["source_files"]:
        installed = package_root / source["path"]
        assert installed.stat().st_size == source["size_bytes"]
        assert hashlib.sha256(installed.read_bytes()).hexdigest() == source["sha256"]


def test_all_generated_sdk_routes_are_implemented():
    contract = _load("sdk-contract.json")
    app = create_app(ServiceConfig(database_url="sqlite:///:memory:"), FakeBackend())

    def concrete(path: str) -> str:
        if path.startswith("f'") or path.startswith('f"'):
            path = path[2:-1]
        return re.sub(r"\{[^}]+\}", "contract-id", path)

    for required in contract["http_routes"]:
        scope = {"type": "http", "path": concrete(required["path"]), "method": required["http_method"], "root_path": "", "app": app}
        assert any(route.matches(scope)[0] == Match.FULL for route in app.routes), required


def test_all_cookbook_rows_have_executable_and_honest_classification():
    matrix = _load("capability-matrix.json")
    inventory = _load("cookbook-recipes.json")
    assert len(matrix["rows"]) == len(inventory["rows"]) == 49
    assert matrix["provenance"]["tinker_cookbook_commit"] == inventory["cookbook_commit"]
    assert matrix["provenance"]["skyrl_commit"] == "0835f2145b2b"
    assert matrix["provenance"]["astraflow_commit"] == "9417152f9443"
    assert {row["entrypoint"] for row in matrix["rows"]} == {row["entrypoint"] for row in inventory["rows"]}
    open_rows = [row for row in matrix["rows"] if row["open_checkpoint"]]
    proprietary = [row for row in matrix["rows"] if not row["open_checkpoint"]]
    assert len(open_rows) == 42 and len(proprietary) == 7
    assert all("cpu_contract_pass" in row["evidence_status"] and "gpu_unvalidated" in row["evidence_status"] for row in open_rows)
    assert all(row["cpu_contract_tests"] and all((ROOT / test.split("::", 1)[0]).is_file() for test in row["cpu_contract_tests"]) for row in open_rows)
    assert all(row["evidence_status"] == ["unsupported_proprietary"] and not row["cpu_contract_tests"] for row in proprietary)
    assert all(row["family"] == "audio" for row in proprietary)
    assert all(("external_environment_contract" in row["evidence_status"]) == row["external_environment_contract"] for row in open_rows)


def test_official_client_rl_dpo_custom_loss_contract(service):
    training = _client(service).create_lora_training_client("fake/model", rank=2)
    assert training.forward_backward([_datum()], "importance_sampling").result().metrics["num_datums:sum"] == 1.0

    # Tinker 0.22.3's public custom-loss helper requires local PyTorch and
    # computes gradients client-side. The server-side serialized-callable wire
    # variant is therefore tested over real HTTP with the same unpatched SDK's
    # model ID; it must remain denied by default.
    response = httpx.post(
        f"{service['url']}/api/v1/forward_backward",
        headers={"X-API-Key": "tml-test-key"},
        json={
            "model_id": training.model_id,
            "forward_backward_input": {
                "data": [],
                "loss_fn": "trusted_custom",
                "custom_loss": "gASV...",
            },
        },
    )
    assert response.status_code == 403 and "disabled" in response.text


def test_official_client_distillation_sdft_and_evaluation_logprobs(service):
    sampler = _client(service).create_sampling_client(base_model="fake/model")
    prompt = types.ModelInput.from_ints([21, 22, 23])
    result = sampler.sample(prompt, 1, types.SamplingParams(max_tokens=2), include_prompt_logprobs=True, topk_prompt_logprobs=2).result()
    assert result.prompt_logprobs == [None, -0.25, -0.25]
    assert result.topk_prompt_logprobs[1] == [(22, -0.25), (23, -1.25)]
    assert sampler.compute_logprobs(prompt).result() == [None, -0.25, -0.25]


def test_official_client_tool_and_multi_agent_sampling(service):
    sdk = _client(service)
    tool_agent = sdk.create_sampling_client(base_model="fake/model")
    peer_agent = sdk.create_sampling_client(base_model="fake/model")
    params = types.SamplingParams(max_tokens=2, seed=11)
    assert tool_agent.sample(types.ModelInput.from_ints([101]), 1, params).result().sequences[0].tokens == [11, 12]
    assert peer_agent.sample(types.ModelInput.from_ints([202]), 1, params).result().sequences[0].tokens == [11, 12]


def test_official_client_multimodal_input(service):
    sampler = _client(service).create_sampling_client(base_model="fake/model")
    prompt = types.ModelInput(
        chunks=[
            types.EncodedTextChunk(tokens=[1]),
            types.ImageChunk(data=b"png", format="png", expected_tokens=4),
            types.ImageAssetPointerChunk(location="file:///image.jpeg", format="jpeg", expected_tokens=8),
        ]
    )
    assert sampler.sample(prompt, 1, types.SamplingParams(max_tokens=1)).result().sequences[0].tokens == [0]


def test_lifespan_closes_backend_resources(tmp_path):
    backend = FakeBackend()
    app = create_app(ServiceConfig(database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", checkpoint_dir=tmp_path / "cp"), backend)
    with TestClient(app) as http:
        assert http.get("/api/v1/healthz").status_code == 200
    assert backend.calls[-1] == ("close", None)


def test_launcher_cli_overrides_environment_and_factory_signatures(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("MILES_TINKER_API_KEYS", "env-key")
    monkeypatch.setenv("MILES_TINKER_MODELS", "env/model")
    monkeypatch.setenv("MILES_TINKER_DATABASE_URL", f"sqlite:///{tmp_path / 'env.db'}")
    monkeypatch.setenv("MILES_TINKER_ALLOW_TRUSTED_CUSTOM_LOSS", "true")
    disabled = config_from_args(build_parser().parse_args(["--no-allow-pickled-losses"]))
    assert disabled.allow_trusted_custom_loss is False
    args = build_parser().parse_args(
        [
            "--backend-factory",
            "miles.tinker.backend:FakeBackend",
            "--api-keys",
            "cli-a,cli-b",
            "--model-allowlist",
            "one/model,two/model",
            "--database-url",
            f"sqlite:///{tmp_path / 'cli.db'}",
            "--checkpoint-root",
            str(tmp_path / "checkpoints"),
            "--allow-pickled-losses",
        ]
    )
    config = config_from_args(args)
    assert config.api_keys == frozenset({"cli-a", "cli-b"})
    assert config.supported_models == ("one/model", "two/model")
    assert config.checkpoint_dir == tmp_path / "checkpoints"
    assert config.allow_trusted_custom_loss
    assert isinstance(load_factory("miles.tinker.backend:FakeBackend", config), FakeBackend)

    captured = {}
    monkeypatch.setattr("scripts.launch_tinker_service.load_factory", lambda spec, cfg: captured.setdefault("config", cfg) or FakeBackend())
    monkeypatch.setattr("scripts.launch_tinker_service.uvicorn.run", lambda app, host, port: captured.update(host=host, port=port))
    main(["--backend-factory", "x:y", "--host", "0.0.0.0", "--port", "9001", "--allow-pickled-losses"])
    assert captured["host"] == "0.0.0.0" and captured["port"] == 9001
    assert "RCE" in capsys.readouterr().err

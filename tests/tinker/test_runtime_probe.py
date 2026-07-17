from __future__ import annotations

import json
from types import SimpleNamespace

from miles.tinker.backend import FakeBackend
from miles.tinker import runtime_probe


class FakeCuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def device_count():
        return 1

    @staticmethod
    def get_device_name(_index):
        return "Fake GPU"


def test_runtime_probe_collects_all_imports_without_stopping(monkeypatch, tmp_path):
    output = tmp_path / "capabilities.json"

    def fake_import(module_name):
        if module_name == "torch":
            return SimpleNamespace(cuda=FakeCuda(), __version__="2.test")
        if module_name in {"ray", "megatron.core"}:
            raise ModuleNotFoundError(module_name)
        return SimpleNamespace()

    monkeypatch.setattr(runtime_probe.importlib, "import_module", fake_import)
    monkeypatch.setattr(runtime_probe, "_package_version", lambda name: f"{name}-version")
    monkeypatch.setenv("MILES_TINKER_PROBE_OUTPUT", str(output))
    backend = runtime_probe.create_backend()

    result = json.loads(output.read_text())
    assert isinstance(backend, FakeBackend)
    assert result["cuda_available"] is True
    assert result["runtime_ready"] is False
    assert result["imports"]["torch"]["available"] is True
    assert result["imports"]["ray"]["error_type"] == "ModuleNotFoundError"
    assert result["imports"]["megatron.core"]["available"] is False
    assert result["imports"]["sglang"]["available"] is True

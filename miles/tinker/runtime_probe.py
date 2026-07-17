"""GPU-runtime preflight backend for the exact service launcher."""

from __future__ import annotations

import importlib
import json
from importlib.metadata import PackageNotFoundError, version

from .backend import FakeBackend


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def create_backend() -> FakeBackend:
    """Import the production runtime and return the protocol fake backend.

    This is an image-capability preflight. It deliberately does not load a model;
    the next smoke replaces it with the real Miles backend factory.
    """

    torch = importlib.import_module("torch")
    ray = importlib.import_module("ray")
    importlib.import_module("sglang")
    importlib.import_module("megatron.core")
    importlib.import_module("miles.backends.megatron_utils.actor")
    importlib.import_module("miles.backends.experimental.fsdp_utils.actor")
    importlib.import_module("miles.backends.sglang_utils.sglang_engine")
    if not torch.cuda.is_available():
        raise RuntimeError("Miles Tinker GPU runtime probe requires CUDA")
    payload = {
        "event": "MILES_TINKER_RUNTIME_PROBE",
        "cuda_available": True,
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "ray": ray.__version__,
        "sglang": _package_version("sglang"),
        "tinker": _package_version("tinker"),
    }
    print(json.dumps(payload, sort_keys=True), flush=True)
    return FakeBackend()

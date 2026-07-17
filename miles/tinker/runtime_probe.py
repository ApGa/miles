"""GPU-runtime capability inventory for the exact service launcher."""

from __future__ import annotations

import importlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .backend import FakeBackend


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def create_backend() -> FakeBackend:
    """Inventory production imports and return the protocol fake backend.

    This is an image-capability preflight, not a model smoke. Each import is
    attempted independently so one missing dependency does not hide the rest.
    Set ``MILES_TINKER_PROBE_STRICT=1`` to fail launch when any capability is
    unavailable.
    """

    imports: dict[str, dict[str, Any]] = {}
    modules = (
        "torch",
        "ray",
        "sglang",
        "megatron.core",
        "miles.backends.megatron_utils.actor",
        "miles.backends.experimental.fsdp_utils.actor",
        "miles.backends.sglang_utils.sglang_engine",
    )
    loaded: dict[str, Any] = {}
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            imports[module_name] = {
                "available": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        else:
            loaded[module_name] = module
            imports[module_name] = {"available": True}

    torch = loaded.get("torch")
    cuda_available = bool(torch is not None and torch.cuda.is_available())
    payload = {
        "event": "MILES_TINKER_RUNTIME_PROBE",
        "runtime_ready": cuda_available and all(item["available"] for item in imports.values()),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "torch": getattr(torch, "__version__", None),
        "ray": _package_version("ray"),
        "sglang": _package_version("sglang"),
        "tinker": _package_version("tinker"),
        "imports": imports,
    }
    print(json.dumps(payload, sort_keys=True), flush=True)
    output = os.getenv("MILES_TINKER_PROBE_OUTPUT")
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if os.getenv("MILES_TINKER_PROBE_STRICT", "").lower() in {"1", "true", "yes"}:
        if not payload["runtime_ready"]:
            raise RuntimeError("Miles GPU runtime capability probe failed; see inventory")
    return FakeBackend()

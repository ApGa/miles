"""Lazy, CPU-importable bridge from Tinker operations to Miles services."""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

from miles.ray.train.service_protocol import (
    CheckpointRequest,
    ForwardBackwardRequest,
    ForwardRequest,
    OptimStepRequest,
    OptimizerStepIndeterminateError,
    RestoreRequest,
    SamplerExportRequest,
)

from .sampling import from_sglang_response, to_sglang_request
from .session import SessionRegistry
from .types import BackendProtocol, TinkerPath


def _result(value: Any) -> Any:
    """Unwrap dataclass protocol results without importing backend libraries."""
    return value.outputs if hasattr(value, "outputs") else value


class MilesBackend(BackendProtocol):
    """BackendProtocol implementation with injected trainer and rollout factories.

    Factories are required so constructing the HTTP control plane in a CPU-only
    process never imports Ray, Megatron, or SGLang.
    """

    def __init__(
        self,
        *,
        trainer_factory: Callable[..., Any],
        engine_factory: Callable[[str], Any],
        checkpoint_root: str | Path,
        store: Any | None = None,
        training_adapter: Callable[[str, dict[str, Any], bool], Any] | None = None,
    ) -> None:
        self.trainer_factory = trainer_factory
        self.engine_factory = engine_factory
        self.checkpoint_root = Path(checkpoint_root)
        self.store = store
        self.sessions = SessionRegistry(store)
        self.training_adapter = training_adapter or (lambda _model_id, payload, _backward: payload)
        self.trainers: dict[str, Any] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.engines: dict[str, Any] = {}
        self.engine_versions: dict[str, set[tuple[str | None, int]]] = {}
        self.engine_locks: dict[str, threading.RLock] = {}
        self.pending: dict[str, str] = {}
        self.checkpoint_versions: dict[tuple[str, str], int] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _operation_id(kind: str, model_id: str) -> str:
        return f"{kind}:{model_id}:{uuid4().hex}"

    def _checkpoint_path(self, model_id: str, checkpoint_id: str, sampler: bool = False) -> Path:
        kind = "sampler_weights" if sampler else "weights"
        return self.checkpoint_root / model_id / kind / checkpoint_id

    def create_model(self, model_id: str, base_model: str, lora_config: dict[str, Any] | None) -> dict[str, Any]:
        trainer = self.trainer_factory(model_id=model_id, base_model=base_model, lora_config=lora_config)
        with self._lock:
            self.trainers[model_id] = trainer
            self.models[model_id] = {"base_model": base_model, "lora_config": lora_config, "weight_version": 0}
        return {"model_id": model_id, "type": "create_model"}

    def restore_model(self, model_id: str, base_model: str, lora_config: dict[str, Any] | None) -> None:
        if model_id not in self.trainers:
            self.create_model(model_id, base_model, lora_config)
        if self.store is not None:
            row = self.store.get_model(model_id)
            if row is not None:
                self.models[model_id]["weight_version"] = int(row.get("weight_version") or 0)

    def forward(self, model_id: str, payload: dict[str, Any], *, backward: bool) -> dict[str, Any]:
        trainer = self.trainers[model_id]
        operation_id = self._operation_id("forward_backward" if backward else "forward", model_id)
        adapted_payload = self.training_adapter(model_id, payload, backward)
        if not backward:
            return _result(trainer.forward(ForwardRequest(operation_id, adapted_payload)))
        try:
            result = trainer.forward_backward(ForwardBackwardRequest(operation_id, adapted_payload))
        except Exception:
            # Backward failure leaves unknown partial gradients. Discard on every
            # actor before allowing later work for this model.
            trainer.discard_pending_gradients(operation_id)
            self.pending.pop(model_id, None)
            raise
        self.pending[model_id] = result.pending_operation_id
        if hasattr(result, "losses"):
            return {"loss_fn_output_type": "MilesLossReturn", "loss_fn_outputs": [], "metrics": dict(result.losses)}
        return _result(result)

    def optim_step(self, model_id: str, adam_params: dict[str, Any]) -> dict[str, Any]:
        trainer = self.trainers[model_id]
        operation_id = self._operation_id("optim_step", model_id)
        pending_id = self.pending.get(model_id)
        if pending_id is None:
            raise RuntimeError("optimizer step requested without a successful forward_backward")
        try:
            result = trainer.optim_step(OptimStepRequest(operation_id, pending_id, adam_params))
        except Exception as exc:
            # Never replay this call. Some ranks may already have changed weights.
            self.pending.pop(model_id, None)
            if isinstance(exc, OptimizerStepIndeterminateError):
                raise
            raise OptimizerStepIndeterminateError(operation_id, f"optimizer outcome is indeterminate: {exc}") from exc
        self.pending.pop(model_id, None)
        self.models[model_id]["weight_version"] += 1
        if self.store is not None:
            self.store.update_model_weight_version(model_id, self.models[model_id]["weight_version"])
        if isinstance(result, dict):
            return result
        return {"metrics": {"weight_version": float(self.models[model_id]["weight_version"])}}

    def save(self, model_id: str, checkpoint_id: str, *, for_sampler: bool) -> None:
        trainer = self.trainers[model_id]
        version = int(self.models[model_id]["weight_version"])
        path = self._checkpoint_path(model_id, checkpoint_id, sampler=for_sampler)
        operation_id = self._operation_id("export" if for_sampler else "save", model_id)
        if for_sampler:
            trainer.export_sampler(SamplerExportRequest(operation_id, str(path), version))
        else:
            trainer.save_model(CheckpointRequest(operation_id, str(path), rollout_id=version))
        self.checkpoint_versions[(model_id, checkpoint_id)] = version
        if self.store is not None:
            self.store.set_checkpoint_weight_version(model_id, checkpoint_id, "sampler" if for_sampler else "training", version)

    def load(self, model_id: str, source_model_id: str, checkpoint_id: str, *, optimizer: bool) -> None:
        trainer = self.trainers[model_id]
        path = self._checkpoint_path(source_model_id, checkpoint_id)
        operation_id = self._operation_id("load", model_id)
        trainer.load_model(CheckpointRequest(operation_id, str(path), include_optimizer=optimizer))
        version = self.checkpoint_versions.get((source_model_id, checkpoint_id))
        if version is None and self.store is not None:
            version = self.store.get_checkpoint_weight_version(source_model_id, checkpoint_id, "training")
        self.models[model_id]["weight_version"] = version or 0
        if self.store is not None:
            self.store.update_model_weight_version(model_id, self.models[model_id]["weight_version"])

    def restore(self, model_id: str, checkpoint_id: str) -> None:
        trainer = self.trainers[model_id]
        path = self._checkpoint_path(model_id, checkpoint_id)
        operation_id = self._operation_id("restore", model_id)
        trainer.restore(RestoreRequest(operation_id, str(path)))
        self.pending.pop(model_id, None)

    @staticmethod
    def _invoke(method: Any, *args: Any, **kwargs: Any) -> Any:
        value = method(*args, **kwargs)
        if inspect.isawaitable(value):
            raise RuntimeError("async rollout methods require a synchronous adapter factory")
        return value

    def _engine(self, base_model: str) -> Any:
        with self._lock:
            if base_model not in self.engines:
                self.engines[base_model] = self.engine_factory(base_model)
                self.engine_versions[base_model] = set()
                self.engine_locks[base_model] = threading.RLock()
            return self.engines[base_model]

    def _load_binding(self, engine: Any, binding: Any) -> None:
        key = (binding.adapter_name, binding.weight_version)
        loaded = self.engine_versions[binding.base_model]
        if key in loaded:
            return
        with self.engine_locks[binding.base_model]:
            if key in loaded:
                return
            if binding.model_path:
                parsed = TinkerPath.parse(binding.model_path)
                source_path = str(self._checkpoint_path(parsed.model_id, parsed.checkpoint_id, sampler=True)) if parsed is not None else binding.model_path
                if binding.adapter_name:
                    method = getattr(engine, "load_lora_adapter", None) or getattr(engine, "load_lora_adapter_from_distributed", None)
                    if method is None:
                        raise NotImplementedError("rollout engine does not expose a LoRA adapter load method")
                    self._invoke(method, source_path, binding.adapter_name)
                else:
                    self._invoke(
                        engine.update_weights_from_disk,
                        source_path,
                        weight_version=str(binding.weight_version),
                    )
            loaded.add(key)

    def sample(self, model_id: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        sampler_id = payload.get("sampling_session_id") or f"ephemeral-{uuid4().hex}"
        binding = self.sessions.get(sampler_id)
        if binding is None:
            parsed = TinkerPath.parse(payload.get("model_path", "")) if payload.get("model_path") else None
            source_model = model_id or (parsed.model_id if parsed else None)
            model = self.models.get(source_model or "", {})
            base_model = payload.get("base_model") or model.get("base_model")
            if not base_model:
                raise ValueError("sampling request does not resolve to a base model")
            checkpoint_id = parsed.checkpoint_id if parsed else None
            version = self.checkpoint_versions.get((source_model, checkpoint_id)) if source_model and checkpoint_id else None
            if version is None and self.store is not None and source_model and checkpoint_id:
                version = self.store.get_checkpoint_weight_version(source_model, checkpoint_id, "sampler")
            version = version or 0
            binding = self.sessions.bind(
                sampler_id,
                base_model=base_model,
                model_path=payload.get("model_path"),
                model_id=source_model,
                checkpoint_id=checkpoint_id,
                weight_version=version,
                is_lora=bool(model.get("lora_config")),
            )
        engine = self._engine(binding.base_model)
        self._load_binding(engine, binding)
        request = to_sglang_request(payload, lora_path=binding.adapter_name)
        response = self._invoke(engine.generate, request)
        current = int(self.models.get(binding.model_id or "", {}).get("weight_version", binding.weight_version))
        return from_sglang_response(response, current_version=current, behavior_version=binding.weight_version)

    def unload(self, model_id: str) -> None:
        trainer = self.trainers.pop(model_id, None)
        self.models.pop(model_id, None)
        self.pending.pop(model_id, None)
        if trainer is not None and hasattr(trainer, "close"):
            trainer.close()

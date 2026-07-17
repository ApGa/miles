"""Backend boundary for the control plane. No GPU or Ray imports belong here."""

from __future__ import annotations

import copy
import threading
from typing import Any

from .types import BackendProtocol


class BackendNotConfigured(RuntimeError):
    pass


class FakeBackend(BackendProtocol):
    """Deterministic in-memory backend intended only for protocol tests."""

    def __init__(self) -> None:
        self.models: dict[str, dict[str, Any]] = {}
        self.checkpoints: dict[tuple[str, str], dict[str, Any]] = {}
        self.calls: list[tuple[str, str | None]] = []
        self._lock = threading.RLock()
        self.fail_next: str | None = None

    def _record(self, name: str, model_id: str | None) -> None:
        with self._lock:
            self.calls.append((name, model_id))
            if self.fail_next == name:
                self.fail_next = None
                raise RuntimeError(f"injected {name} failure")

    def create_model(self, model_id: str, base_model: str, lora_config: dict[str, Any] | None) -> dict[str, Any]:
        self._record("create_model", model_id)
        with self._lock:
            self.models[model_id] = {"base_model": base_model, "lora_config": lora_config, "step": 0, "gradients": 0}
        return {"model_id": model_id, "type": "create_model"}

    def restore_model(
        self,
        model_id: str,
        base_model: str,
        lora_config: dict[str, Any] | None,
        weight_version: int = 0,
    ) -> None:
        self._record("restore_model", model_id)
        with self._lock:
            self.models.setdefault(model_id, {"base_model": base_model, "lora_config": lora_config, "step": weight_version, "gradients": 0})

    def forward(self, model_id: str, payload: dict[str, Any], *, backward: bool) -> dict[str, Any]:
        self._record("forward_backward" if backward else "forward", model_id)
        data = payload.get("data", [])
        if backward:
            with self._lock:
                self.models[model_id]["gradients"] += len(data)
        outputs = []
        for datum in data:
            target = datum.get("loss_fn_inputs", {}).get("target_tokens", {})
            count = len(target.get("data", []))
            outputs.append({"loss": {"data": [float(count)], "dtype": "float32", "shape": [1]}})
        return {"loss_fn_output_type": "FakeLossReturn", "loss_fn_outputs": outputs, "metrics": {"num_datums:sum": float(len(data))}}

    def optim_step(self, model_id: str, adam_params: dict[str, Any]) -> dict[str, Any]:
        self._record("optim_step", model_id)
        with self._lock:
            state = self.models[model_id]
            state["step"] += 1
            state["gradients"] = 0
            step = state["step"]
        return {"metrics": {"step": float(step), "learning_rate": float(adam_params.get("learning_rate", 0.0))}}

    def save(self, model_id: str, checkpoint_id: str, *, for_sampler: bool) -> None:
        self._record("save_weights_for_sampler" if for_sampler else "save_weights", model_id)
        with self._lock:
            self.checkpoints[(model_id, checkpoint_id)] = copy.deepcopy(self.models[model_id])

    def load(self, model_id: str, source_model_id: str, checkpoint_id: str, *, optimizer: bool) -> None:
        self._record("load_weights_with_optimizer" if optimizer else "load_weights", model_id)
        with self._lock:
            snapshot = self.checkpoints[(source_model_id, checkpoint_id)]
            current = self.models[model_id]
            restored = copy.deepcopy(snapshot)
            if not optimizer:
                restored["step"] = current["step"]
            self.models[model_id] = restored | {"base_model": current["base_model"], "lora_config": current["lora_config"]}

    def sample(self, model_id: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        self._record("sample", model_id)
        chunks = payload["prompt"]["chunks"]
        prompt_tokens = [token for chunk in chunks if chunk.get("type", "encoded_text") == "encoded_text" for token in chunk.get("tokens", [])]
        params = payload.get("sampling_params", {})
        max_tokens = params.get("max_tokens") or 1
        seed = params.get("seed") or 0
        sequences = []
        for index in range(payload.get("num_samples", 1)):
            tokens = [int((seed + index + offset) % 32000) for offset in range(max_tokens)]
            sequences.append({"tokens": tokens, "logprobs": [-0.5] * len(tokens), "stop_reason": "length"})
        prompt_lp = None
        if payload.get("prompt_logprobs"):
            prompt_lp = [None] + [-0.25] * max(0, len(prompt_tokens) - 1)
        topk = None
        if (k := int(payload.get("topk_prompt_logprobs", 0))) > 0:
            topk = [None] + [[(token + rank, -0.25 - rank) for rank in range(k)] for token in prompt_tokens[1:]]
        return {"type": "sample", "sequences": sequences, "prompt_logprobs": prompt_lp, "topk_prompt_logprobs": topk}

    def unload(self, model_id: str) -> None:
        self._record("unload_model", model_id)
        with self._lock:
            self.models.pop(model_id, None)

    def close(self) -> None:
        self._record("close", None)

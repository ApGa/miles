"""Durable sampling-session and engine-version bindings."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any
from urllib.parse import quote

from .types import TinkerPath


@dataclass(frozen=True, slots=True)
class SamplingSessionBinding:
    sampling_session_id: str
    base_model: str
    model_path: str | None
    model_id: str | None
    checkpoint_id: str | None
    weight_version: int
    adapter_name: str | None


class SessionRegistry:
    """Resolve and persist independent sampler identities.

    The supplied store is deliberately duck-typed so importing this module does
    not initialize SQLite, Ray, or SGLang.
    """

    def __init__(self, store: Any | None = None):
        self.store = store
        self._bindings: dict[str, SamplingSessionBinding] = {}
        self._lock = RLock()

    @staticmethod
    def adapter_name(session_id: str) -> str:
        return f"tinker-{quote(session_id, safe='')}"

    def bind(
        self,
        sampling_session_id: str,
        *,
        base_model: str,
        model_path: str | None = None,
        model_id: str | None = None,
        checkpoint_id: str | None = None,
        weight_version: int = 0,
        is_lora: bool = False,
    ) -> SamplingSessionBinding:
        parsed = TinkerPath.parse(model_path) if model_path else None
        model_id = model_id or (parsed.model_id if parsed else None)
        checkpoint_id = checkpoint_id or (parsed.checkpoint_id if parsed else None)
        binding = SamplingSessionBinding(
            sampling_session_id=sampling_session_id,
            base_model=base_model,
            model_path=model_path,
            model_id=model_id,
            checkpoint_id=checkpoint_id,
            weight_version=weight_version,
            adapter_name=self.adapter_name(sampling_session_id) if is_lora else None,
        )
        with self._lock:
            self._bindings[sampling_session_id] = binding
            if self.store is not None and hasattr(self.store, "update_sampling_binding"):
                self.store.update_sampling_binding(
                    sampling_session_id,
                    base_model=base_model,
                    model_id=model_id,
                    checkpoint_id=checkpoint_id,
                    weight_version=weight_version,
                    adapter_name=binding.adapter_name,
                )
        return binding

    def get(self, sampling_session_id: str) -> SamplingSessionBinding | None:
        with self._lock:
            binding = self._bindings.get(sampling_session_id)
        if binding is not None or self.store is None or not hasattr(self.store, "get_sampling_session"):
            return binding
        row = self.store.get_sampling_session(sampling_session_id)
        if row is None or row.get("base_model") is None:
            return None
        binding = SamplingSessionBinding(
            sampling_session_id=sampling_session_id,
            base_model=row["base_model"],
            model_path=row.get("model_path"),
            model_id=row.get("model_id"),
            checkpoint_id=row.get("checkpoint_id"),
            weight_version=int(row.get("weight_version") or 0),
            adapter_name=row.get("adapter_name"),
        )
        with self._lock:
            self._bindings[sampling_session_id] = binding
        return binding

    def restore(self) -> list[SamplingSessionBinding]:
        if self.store is None or not hasattr(self.store, "list_sampling_bindings"):
            return []
        restored = []
        for row in self.store.list_sampling_bindings():
            if row.get("base_model") is None:
                continue
            restored.append(
                self.bind(
                    row["sampling_session_id"],
                    base_model=row["base_model"],
                    model_path=row.get("model_path"),
                    model_id=row.get("model_id"),
                    checkpoint_id=row.get("checkpoint_id"),
                    weight_version=int(row.get("weight_version") or 0),
                    is_lora=bool(row.get("adapter_name")),
                )
            )
        return restored

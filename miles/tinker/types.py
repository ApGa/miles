"""Wire-neutral types for the Tinker-compatible control plane.

Portions of the protocol vocabulary are adapted from SkyRL, Apache-2.0,
NovaSkyAI commit 0835f2145b2b. See NOTICE in this directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator


class OperationKind(StrEnum):
    CREATE_MODEL = "create_model"
    FORWARD = "forward"
    FORWARD_BACKWARD = "forward_backward"
    OPTIM_STEP = "optim_step"
    SAVE_WEIGHTS = "save_weights"
    SAVE_WEIGHTS_FOR_SAMPLER = "save_weights_for_sampler"
    LOAD_WEIGHTS = "load_weights"
    SAMPLE = "sample"
    UNLOAD_MODEL = "unload_model"


class ModelUnrecoverableError(RuntimeError):
    """A persisted model has no completed optimizer checkpoint to restore."""


class FutureStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EncodedTextChunk(BaseModel):
    type: Literal["encoded_text"] = "encoded_text"
    tokens: list[int]


class ImageChunk(BaseModel):
    type: Literal["image"] = "image"
    data: str
    format: Literal["png", "jpeg"]
    expected_tokens: int | None = Field(default=None, ge=0)


class ImageAssetPointerChunk(BaseModel):
    type: Literal["image_asset_pointer"] = "image_asset_pointer"
    location: str = Field(min_length=1)
    format: Literal["png", "jpeg"]
    expected_tokens: int | None = Field(default=None, ge=0)


class ModelInput(BaseModel):
    chunks: list[EncodedTextChunk | ImageChunk | ImageAssetPointerChunk]

    @model_validator(mode="before")
    @classmethod
    def discriminate_chunks(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        chunks = value.get("chunks", [])
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            if "type" not in chunk:
                candidates = [k for k in ("tokens", "data", "location") if k in chunk]
                if len(candidates) != 1:
                    raise ValueError("model input chunks must have one unambiguous payload")
                chunk["type"] = {"tokens": "encoded_text", "data": "image", "location": "image_asset_pointer"}[candidates[0]]
        return value


class TinkerPath(BaseModel):
    model_id: str
    kind: str
    checkpoint_id: str

    @classmethod
    def parse(cls, value: str) -> TinkerPath | None:
        parsed = urlparse(value)
        parts = [part for part in parsed.path.split("/") if part]
        if parsed.scheme != "tinker" or not parsed.netloc:
            return None
        if len(parts) == 1:
            return cls(model_id=parsed.netloc, kind="", checkpoint_id=parts[0])
        if len(parts) == 2:
            return cls(model_id=parsed.netloc, kind=parts[0], checkpoint_id=parts[1])
        return None


@dataclass(frozen=True)
class Operation:
    future_id: str
    kind: OperationKind
    model_id: str | None
    payload: dict[str, Any]
    principal: str


@runtime_checkable
class BackendProtocol(Protocol):
    """The deliberately small CPU/GPU boundary. Implementations own model state."""

    def create_model(self, model_id: str, base_model: str, lora_config: dict[str, Any] | None) -> dict[str, Any]: ...
    def restore_model(
        self,
        model_id: str,
        base_model: str,
        lora_config: dict[str, Any] | None,
        weight_version: int = 0,
    ) -> None: ...
    def forward(self, model_id: str, payload: dict[str, Any], *, backward: bool) -> dict[str, Any]: ...
    def optim_step(self, model_id: str, adam_params: dict[str, Any]) -> dict[str, Any]: ...
    def save(self, model_id: str, checkpoint_id: str, *, for_sampler: bool) -> None: ...
    def load(self, model_id: str, source_model_id: str, checkpoint_id: str, *, optimizer: bool) -> None: ...
    def sample(self, model_id: str | None, payload: dict[str, Any]) -> dict[str, Any]: ...
    def unload(self, model_id: str) -> None: ...

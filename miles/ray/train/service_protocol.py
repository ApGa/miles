"""CPU-safe protocol shared by service-mode trainer implementations.

This module intentionally imports no Ray, Megatron, SGLang, or torch modules.
Operation ids make split forward/backward and optimizer calls unambiguous. An
optimizer transport failure is always indeterminate: callers must restore a
checkpoint instead of replaying the step.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable


class OperationDisposition(StrEnum):
    COMPLETED = "completed"
    RETRYABLE = "retryable"
    INDETERMINATE = "indeterminate"


class TrainerOperationError(RuntimeError):
    """Base error carrying whether an operation can safely be retried."""

    disposition = OperationDisposition.RETRYABLE

    def __init__(self, operation_id: str, message: str):
        super().__init__(message)
        self.operation_id = operation_id


class PendingStepError(TrainerOperationError):
    """The requested operation conflicts with resident gradients."""


class OptimizerStepIndeterminateError(TrainerOperationError):
    """An optimizer call failed after one or more ranks may have mutated state."""

    disposition = OperationDisposition.INDETERMINATE


@dataclass(frozen=True, slots=True)
class ForwardRequest:
    operation_id: str
    payload: Any
    rollout_id: int = 0


@dataclass(frozen=True, slots=True)
class ForwardBackwardRequest:
    operation_id: str
    payload: Any
    rollout_id: int = 0
    attempt: int = 0


@dataclass(frozen=True, slots=True)
class OptimStepRequest:
    operation_id: str
    pending_operation_id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CheckpointRequest:
    operation_id: str
    path: str
    include_optimizer: bool = True
    rollout_id: int = 0


@dataclass(frozen=True, slots=True)
class SamplerExportRequest:
    operation_id: str
    path: str
    weight_version: int


@dataclass(frozen=True, slots=True)
class RestoreRequest:
    operation_id: str
    path: str
    include_optimizer: bool = True


@dataclass(slots=True)
class PendingStep:
    """Metadata retained while gradients remain in trainer buffers."""

    operation_id: str
    rollout_id: int
    step_id: int = 0
    attempt: int = 0
    losses: Mapping[str, float] = field(default_factory=dict)
    grad_norm: float = 0.0
    outcome: Any = None
    valid_step: bool = True
    opaque: Any = None


@dataclass(frozen=True, slots=True)
class ForwardResult:
    operation_id: str
    outputs: Any


@dataclass(frozen=True, slots=True)
class ForwardBackwardResult:
    operation_id: str
    pending_operation_id: str
    losses: Mapping[str, float] = field(default_factory=dict)
    outcome: Any = None


@dataclass(frozen=True, slots=True)
class OptimStepResult:
    operation_id: str
    pending_operation_id: str
    losses: Mapping[str, float] = field(default_factory=dict)
    grad_norm: float = 0.0
    outcome: Any = None


@dataclass(frozen=True, slots=True)
class CheckpointResult:
    operation_id: str
    path: str


@dataclass(frozen=True, slots=True)
class SamplerExportResult:
    operation_id: str
    path: str
    weight_version: int


class PendingStepState:
    """Small state machine used by GPU actors and deterministic CPU tests."""

    def __init__(self) -> None:
        self._pending_step: PendingStep | None = None

    @property
    def pending_step(self) -> PendingStep | None:
        return self._pending_step

    def require_idle(self, operation_id: str, operation: str) -> None:
        if self._pending_step is not None:
            raise PendingStepError(
                operation_id,
                f"cannot {operation} while gradients for operation {self._pending_step.operation_id!r} are pending",
            )

    def begin(self, pending: PendingStep) -> None:
        self.require_idle(pending.operation_id, "start forward_backward")
        self._pending_step = pending

    def require(self, operation_id: str, pending_operation_id: str) -> PendingStep:
        if self._pending_step is None:
            raise PendingStepError(operation_id, "optimizer step requested without pending gradients")
        if self._pending_step.operation_id != pending_operation_id:
            raise PendingStepError(
                operation_id,
                f"pending operation mismatch: expected {self._pending_step.operation_id!r}, got {pending_operation_id!r}",
            )
        return self._pending_step

    def clear(self) -> PendingStep | None:
        pending, self._pending_step = self._pending_step, None
        return pending


def raise_fsdp_sampler_export_not_implemented() -> None:
    """Shared CPU-testable statement of the experimental FSDP limitation."""
    raise NotImplementedError("FSDP sampler export requires a collective GPU-aware full-state-dict gather and HF serialization")


@runtime_checkable
class TrainerServiceProtocol(Protocol):
    """Collective trainer API consumed by the Tinker backend bridge."""

    def forward(self, request: ForwardRequest) -> ForwardResult: ...
    def forward_backward(self, request: ForwardBackwardRequest) -> ForwardBackwardResult: ...
    def optim_step(self, request: OptimStepRequest) -> OptimStepResult: ...
    def save_model(self, request: CheckpointRequest) -> CheckpointResult: ...
    def load_model(self, request: CheckpointRequest) -> CheckpointResult: ...
    def export_sampler(self, request: SamplerExportRequest) -> SamplerExportResult: ...
    def discard_pending_gradients(self, operation_id: str) -> None: ...
    def restore(self, request: RestoreRequest) -> CheckpointResult: ...

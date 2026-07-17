from __future__ import annotations

from argparse import Namespace

import pytest

from miles.ray.train.service_protocol import (
    CheckpointResult,
    ForwardBackwardResult,
    ForwardResult,
    OptimStepResult,
    OptimizerStepIndeterminateError,
    PendingStep,
    PendingStepError,
    PendingStepState,
    SamplerExportResult,
    TrainerServiceProtocol,
    raise_fsdp_sampler_export_not_implemented,
)
from miles.tinker.checkpoints import CheckpointMetadataStore
from miles.tinker.miles_backend import MilesBackend
from miles.tinker.scheduler import Scheduler
from miles.tinker.store import Store
from miles.utils.argparse_utils import inplace_modify_args


class MockTrainer:
    def __init__(self, fail_backward=False, fail_optim=False):
        self.calls = []
        self.fail_backward = fail_backward
        self.fail_optim = fail_optim

    def forward(self, request):
        self.calls.append("forward")
        return ForwardResult(request.operation_id, {"ok": True})

    def forward_backward(self, request):
        self.calls.append("forward_backward")
        if self.fail_backward:
            raise RuntimeError("backward failed")
        return ForwardBackwardResult(request.operation_id, request.operation_id, {"loss": 1.0})

    def optim_step(self, request):
        self.calls.append("optim_step")
        if self.fail_optim:
            raise RuntimeError("transport failed")
        return OptimStepResult(request.operation_id, request.pending_operation_id, {"loss": 1.0}, 2.0)

    def save_model(self, request):
        self.calls.append("save")
        return CheckpointResult(request.operation_id, request.path)

    def load_model(self, request):
        self.calls.append("load")
        return CheckpointResult(request.operation_id, request.path)

    def export_sampler(self, request):
        self.calls.append("export")
        return SamplerExportResult(request.operation_id, request.path, request.weight_version)

    def discard_pending_gradients(self, operation_id):
        self.calls.append("discard")

    def restore(self, request):
        self.calls.append("restore")
        return CheckpointResult(request.operation_id, request.path)


class Engine:
    def generate(self, request):
        return {
            "meta_info": {
                "output_token_logprobs": [(-0.2, 9, "x")],
                "input_token_logprobs": [None, (-0.1, 2, "b")],
                "finish_reason": {"type": "length"},
            }
        }


def backend(tmp_path, trainer):
    return MilesBackend(
        trainer_factory=lambda **kwargs: trainer,
        engine_factory=lambda base: Engine(),
        checkpoint_root=tmp_path,
    )


def test_direct_and_service_use_consecutive_primitives(tmp_path):
    direct_calls = []

    def direct_train():
        direct_calls.append("forward_backward")
        direct_calls.append("optim_step")

    direct_train()
    trainer = MockTrainer()
    bridge = backend(tmp_path, trainer)
    bridge.create_model("m", "base", None)
    bridge.forward("m", {"data": []}, backward=True)
    bridge.optim_step("m", {})
    assert direct_calls == trainer.calls[:2] == ["forward_backward", "optim_step"]
    assert isinstance(trainer, TrainerServiceProtocol)


def test_pending_state_guards_nested_mismatch_and_missing():
    state = PendingStepState()
    state.begin(PendingStep("backward-1", 1))
    with pytest.raises(PendingStepError, match="pending"):
        state.require_idle("save-1", "save")
    with pytest.raises(PendingStepError, match="mismatch"):
        state.require("optim-1", "other")
    state.clear()
    with pytest.raises(PendingStepError, match="without pending"):
        state.require("optim-2", "backward-1")


def test_backward_failure_discards_and_optimizer_failure_is_not_retried(tmp_path):
    failed_backward = MockTrainer(fail_backward=True)
    bridge = backend(tmp_path, failed_backward)
    bridge.create_model("m", "base", None)
    with pytest.raises(RuntimeError, match="backward failed"):
        bridge.forward("m", {}, backward=True)
    assert failed_backward.calls == ["forward_backward", "discard"]

    failed_optim = MockTrainer(fail_optim=True)
    bridge = backend(tmp_path, failed_optim)
    bridge.create_model("m", "base", None)
    bridge.forward("m", {}, backward=True)
    with pytest.raises(OptimizerStepIndeterminateError, match="indeterminate"):
        bridge.optim_step("m", {})
    assert failed_optim.calls.count("optim_step") == 1
    assert "m" not in bridge.pending


def _persist_ready_model(store, model_id, version):
    store.create_session("session", "principal", {"sdk_version": "test"})
    store.create_model(
        model_id,
        "principal",
        {"session_id": "session", "model_seq_id": 1, "base_model": "base", "lora_config": None},
    )
    store.update_model_status(model_id, "ready")
    store.update_model_weight_version(model_id, version)


def test_scheduler_restores_latest_completed_training_checkpoint_with_optimizer(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'restore.db'}")
    _persist_ready_model(store, "model", 3)
    for checkpoint_id, version in (("older", 1), ("latest", 2)):
        store.put_checkpoint("model", "principal", checkpoint_id, "training")
        store.set_checkpoint_weight_version("model", checkpoint_id, "training", version)
        store.set_checkpoint_status("model", checkpoint_id, "training", "completed")
    trainer = MockTrainer()
    bridge = MilesBackend(
        trainer_factory=lambda **kwargs: trainer,
        engine_factory=lambda base: Engine(),
        checkpoint_root=tmp_path,
        store=store,
    )
    scheduler = Scheduler(store, bridge, CheckpointMetadataStore(tmp_path / "metadata"))

    scheduler.recover()

    assert trainer.calls == ["restore"]
    assert bridge.models["model"]["weight_version"] == 2
    assert store.get_model("model")["weight_version"] == 2
    scheduler.close()
    store.close()


def test_scheduler_marks_nonzero_model_without_checkpoint_unrecoverable(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'unrecoverable.db'}")
    _persist_ready_model(store, "model", 1)
    trainer = MockTrainer()
    bridge = MilesBackend(
        trainer_factory=lambda **kwargs: trainer,
        engine_factory=lambda base: Engine(),
        checkpoint_root=tmp_path,
        store=store,
    )
    scheduler = Scheduler(store, bridge, CheckpointMetadataStore(tmp_path / "metadata"))

    scheduler.recover()

    assert store.get_model("model")["status"] == "unrecoverable"
    assert "model" not in bridge.models
    scheduler.close()
    store.close()


def test_checkpoint_argument_overrides_restore_even_on_failure():
    args = Namespace(load="old", no_load_optim=False)
    with pytest.raises(RuntimeError):
        with inplace_modify_args(args, {"load": "new", "no_load_optim": True}):
            assert (args.load, args.no_load_optim) == ("new", True)
            raise RuntimeError("load failed")
    assert (args.load, args.no_load_optim) == ("old", False)


def test_fsdp_sampler_export_limitation_is_explicit():
    with pytest.raises(NotImplementedError, match="collective GPU-aware full-state-dict gather"):
        raise_fsdp_sampler_export_not_implemented()

"""Per-model durable-ID ordered scheduler."""

from __future__ import annotations

import queue
import threading
from typing import Any

from .checkpoints import CheckpointMetadataStore, checkpoint_uri
from .types import BackendProtocol, ModelUnrecoverableError, Operation, OperationKind


class Scheduler:
    def __init__(self, store: Any, backend: BackendProtocol, checkpoints: CheckpointMetadataStore):
        self.store = store
        self.backend = backend
        self.checkpoints = checkpoints
        self._queues: dict[str, queue.PriorityQueue[tuple[int, Operation | None]]] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        self._closed = False

    def recover(self) -> None:
        unrecoverable: dict[str, str] = {}
        for model in self.store.ready_models():
            model_id = model["model_id"]
            try:
                self.backend.restore_model(
                    model_id,
                    model["base_model"],
                    model["lora_config"],
                    int(model.get("weight_version") or 0),
                )
            except ModelUnrecoverableError as exc:
                unrecoverable[model_id] = str(exc)
                self.store.update_model_status(model_id, "unrecoverable")
        for operation in self.store.recover_operations():
            if operation.model_id in unrecoverable:
                self.store.fail(operation.future_id, unrecoverable[operation.model_id])
            else:
                self.submit(operation)

    def submit(self, operation: Operation) -> None:
        key = operation.model_id or "__sampling__"
        with self._lock:
            if self._closed:
                raise RuntimeError("scheduler is closed")
            work_queue = self._queues.get(key)
            if work_queue is None:
                work_queue = queue.PriorityQueue()
                self._queues[key] = work_queue
                thread = threading.Thread(target=self._worker, args=(work_queue,), daemon=False, name=f"tinker-{key}")
                self._threads[key] = thread
                thread.start()
            work_queue.put((int(operation.future_id), operation))

    def _worker(self, work_queue: queue.PriorityQueue[tuple[int, Operation | None]]) -> None:
        while True:
            _, operation = work_queue.get()
            try:
                if operation is None:
                    return
                if not self.store.claim(operation.future_id):
                    continue
                try:
                    result = self._execute(operation)
                except Exception as exc:
                    self.store.fail(operation.future_id, f"{type(exc).__name__}: {exc}")
                else:
                    self.store.complete(operation.future_id, result)
            finally:
                work_queue.task_done()

    def _execute(self, op: Operation) -> dict[str, Any]:
        payload = op.payload
        model_id = op.model_id
        if op.kind == OperationKind.CREATE_MODEL:
            assert model_id
            result = self.backend.create_model(model_id, payload["base_model"], payload.get("lora_config"))
            self.store.update_model_status(model_id, "ready")
            return result
        if op.kind in {OperationKind.FORWARD, OperationKind.FORWARD_BACKWARD}:
            assert model_id
            return self.backend.forward(model_id, payload, backward=op.kind == OperationKind.FORWARD_BACKWARD)
        if op.kind == OperationKind.OPTIM_STEP:
            assert model_id
            return self.backend.optim_step(model_id, payload["adam_params"])
        if op.kind in {OperationKind.SAVE_WEIGHTS, OperationKind.SAVE_WEIGHTS_FOR_SAMPLER}:
            assert model_id
            sampler = op.kind == OperationKind.SAVE_WEIGHTS_FOR_SAMPLER
            checkpoint_id = payload["checkpoint_id"]
            checkpoint_kind = "sampler" if sampler else "training"
            try:
                self.backend.save(model_id, checkpoint_id, for_sampler=sampler)
                self.checkpoints.write(model_id, checkpoint_id, sampler=sampler, metadata={"model_id": model_id, "checkpoint_id": checkpoint_id, "kind": checkpoint_kind, "expires_at": payload.get("expires_at")})
            except Exception:
                self.store.set_checkpoint_status(model_id, checkpoint_id, checkpoint_kind, "failed")
                raise
            self.store.set_checkpoint_status(model_id, checkpoint_id, checkpoint_kind, "completed")
            result: dict[str, Any] = {"path": checkpoint_uri(model_id, checkpoint_id, sampler=sampler), "type": op.kind.value}
            if payload.get("sampling_session_id"):
                result["sampling_session_id"] = payload["sampling_session_id"]
            return result
        if op.kind == OperationKind.LOAD_WEIGHTS:
            assert model_id
            self.backend.load(model_id, payload["source_model_id"], payload["checkpoint_id"], optimizer=bool(payload.get("optimizer", False)))
            return {"path": checkpoint_uri(payload["source_model_id"], payload["checkpoint_id"]), "type": "load_weights"}
        if op.kind == OperationKind.SAMPLE:
            return self.backend.sample(model_id, payload)
        if op.kind == OperationKind.UNLOAD_MODEL:
            assert model_id
            self.backend.unload(model_id)
            self.store.update_model_status(model_id, "unloaded")
            return {"model_id": model_id, "type": "unload_model"}
        raise ValueError(f"unsupported operation {op.kind}")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            queues = list(self._queues.values())
            threads = list(self._threads.values())
        for work_queue in queues:
            work_queue.join()
        for work_queue in queues:
            work_queue.put((2**63 - 1, None))
        for thread in threads:
            thread.join()

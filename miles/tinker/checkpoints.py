from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_IDENTIFIER = re.compile(r"^[A-Za-z0-9_-]{1,255}$")


def validate_identifier(value: str) -> str:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"unsafe checkpoint identifier: {value!r}")
    return value


def checkpoint_uri(model_id: str, checkpoint_id: str, *, sampler: bool = False) -> str:
    validate_identifier(model_id)
    validate_identifier(checkpoint_id)
    kind = "sampler_weights" if sampler else "weights"
    return f"tinker://{model_id}/{kind}/{checkpoint_id}"


class CheckpointMetadataStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, model_id: str, checkpoint_id: str, *, sampler: bool) -> Path:
        validate_identifier(model_id)
        validate_identifier(checkpoint_id)
        directory = (self.root / model_id / ("sampler_weights" if sampler else "weights")).resolve()
        if self.root not in directory.parents:
            raise ValueError("checkpoint path escapes configured root")
        return directory / f"{checkpoint_id}.json"

    def write(self, model_id: str, checkpoint_id: str, *, sampler: bool, metadata: dict[str, Any]) -> Path:
        path = self._path(model_id, checkpoint_id, sampler=sampler)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        directory_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return path

    def exists(self, model_id: str, checkpoint_id: str, *, sampler: bool) -> bool:
        return self._path(model_id, checkpoint_id, sampler=sampler).exists()

    def delete(self, model_id: str, checkpoint_id: str, *, sampler: bool) -> None:
        path = self._path(model_id, checkpoint_id, sampler=sampler)
        path.unlink(missing_ok=True)

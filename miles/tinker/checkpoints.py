from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def checkpoint_uri(model_id: str, checkpoint_id: str, *, sampler: bool = False) -> str:
    kind = "sampler_weights" if sampler else "weights"
    return f"tinker://{model_id}/{kind}/{checkpoint_id}"


class CheckpointMetadataStore:
    """Small durable manifest alongside backend-owned checkpoint data."""

    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, model_id: str, checkpoint_id: str, *, sampler: bool, metadata: dict[str, Any]) -> Path:
        directory = self.root / model_id / ("sampler_weights" if sampler else "weights")
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{checkpoint_id}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
        return path

    def exists(self, model_id: str, checkpoint_id: str, *, sampler: bool) -> bool:
        directory = self.root / model_id / ("sampler_weights" if sampler else "weights")
        return (directory / f"{checkpoint_id}.json").exists()

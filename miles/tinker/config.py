from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class ServiceConfig:
    database_url: str = "sqlite:///./tinker-service.db"
    api_keys: frozenset[str] = field(default_factory=lambda: frozenset({"tml-local"}))
    supported_models: tuple[str, ...] = ("fake/model",)
    checkpoint_dir: Path = Path("./tinker-checkpoints")
    allow_trusted_custom_loss: bool = False
    future_poll_seconds: float = 0.05

    def __post_init__(self) -> None:
        scheme = urlparse(self.database_url).scheme.split("+")[0]
        if scheme not in {"sqlite", "postgresql"}:
            raise ValueError("database_url must use sqlite or postgresql")
        if not self.api_keys:
            raise ValueError("at least one API key is required")

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        keys = os.getenv("MILES_TINKER_API_KEYS", "tml-local")
        models = os.getenv("MILES_TINKER_MODELS", "fake/model")
        return cls(
            database_url=os.getenv("MILES_TINKER_DATABASE_URL", "sqlite:///./tinker-service.db"),
            api_keys=frozenset(x.strip() for x in keys.split(",") if x.strip()),
            supported_models=tuple(x.strip() for x in models.split(",") if x.strip()),
            checkpoint_dir=Path(os.getenv("MILES_TINKER_CHECKPOINT_DIR", "./tinker-checkpoints")),
            allow_trusted_custom_loss=os.getenv("MILES_TINKER_ALLOW_TRUSTED_CUSTOM_LOSS", "").lower() in {"1", "true", "yes"},
        )

    @property
    def sqlite_path(self) -> Path:
        if not self.database_url.startswith("sqlite"):
            raise RuntimeError("the built-in store currently executes only against SQLite")
        raw = self.database_url.split("///", 1)[-1]
        return Path(raw)

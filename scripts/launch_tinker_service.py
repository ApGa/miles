#!/usr/bin/env python3
"""Launch the Tinker-compatible service with an externally supplied backend."""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

import uvicorn

from miles.tinker import ServiceConfig, create_app


def load_factory(spec: str, config: ServiceConfig) -> Any:
    """Load ``MODULE:CALLABLE`` and invoke a zero-arg or config-aware factory."""
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("backend factory must be MODULE:CALLABLE")
    factory: Callable[..., Any] = getattr(importlib.import_module(module_name), attribute)
    signature = inspect.signature(factory)
    try:
        signature.bind(config)
    except TypeError:
        try:
            signature.bind()
        except TypeError as exc:
            raise TypeError("backend factory must accept ServiceConfig or no arguments") from exc
        return factory()
    return factory(config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend-factory",
        default=os.getenv("MILES_TINKER_BACKEND_FACTORY"),
        help="MODULE:CALLABLE returning BackendProtocol (or MILES_TINKER_BACKEND_FACTORY)",
    )
    parser.add_argument("--host", default=os.getenv("MILES_TINKER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MILES_TINKER_PORT", "8000")))
    parser.add_argument("--api-keys", help="comma-separated API keys; overrides MILES_TINKER_API_KEYS")
    parser.add_argument("--database-url", help="overrides MILES_TINKER_DATABASE_URL")
    parser.add_argument("--checkpoint-root", help="overrides MILES_TINKER_CHECKPOINT_DIR")
    parser.add_argument("--model-allowlist", help="comma-separated models; overrides MILES_TINKER_MODELS")
    parser.add_argument(
        "--allow-pickled-losses",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="allow trusted pickled custom losses (remote-code-execution risk)",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> ServiceConfig:
    config = ServiceConfig.from_env()
    overrides: dict[str, Any] = {}
    if args.api_keys is not None:
        overrides["api_keys"] = frozenset(item.strip() for item in args.api_keys.split(",") if item.strip())
    if args.database_url is not None:
        overrides["database_url"] = args.database_url
    if args.checkpoint_root is not None:
        from pathlib import Path

        overrides["checkpoint_dir"] = Path(args.checkpoint_root)
    if args.model_allowlist is not None:
        overrides["supported_models"] = tuple(item.strip() for item in args.model_allowlist.split(",") if item.strip())
    if args.allow_pickled_losses is not None:
        overrides["allow_trusted_custom_loss"] = args.allow_pickled_losses
    return replace(config, **overrides)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.backend_factory:
        build_parser().error("--backend-factory or MILES_TINKER_BACKEND_FACTORY is required")
    config = config_from_args(args)
    if config.allow_trusted_custom_loss:
        print(
            "WARNING: PICKLED LOSSES ENABLED. Deserializing a loss can execute arbitrary code (RCE). Use only with authenticated, fully trusted clients.",
            file=sys.stderr,
        )
    backend = load_factory(args.backend_factory, config)
    uvicorn.run(create_app(config, backend), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

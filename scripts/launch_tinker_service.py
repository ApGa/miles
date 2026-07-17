#!/usr/bin/env python3
"""Launch the CPU control plane with an externally supplied backend factory."""

from __future__ import annotations

import argparse
import importlib
from typing import Any

import uvicorn

from miles.tinker import ServiceConfig, create_app


def load_factory(spec: str) -> Any:
    module_name, separator, attribute = spec.partition(":")
    if not separator:
        raise ValueError("backend factory must be MODULE:CALLABLE")
    factory = getattr(importlib.import_module(module_name), attribute)
    return factory()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend-factory", required=True, help="MODULE:CALLABLE returning BackendProtocol")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(create_app(ServiceConfig.from_env(), load_factory(args.backend_factory)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

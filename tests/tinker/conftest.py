from __future__ import annotations

import socket
import threading
import time

import pytest
import uvicorn

from miles.tinker.api import create_app
from miles.tinker.backend import FakeBackend
from miles.tinker.config import ServiceConfig


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    root = tmp_path_factory.mktemp("tinker-service")
    backend = FakeBackend()
    config = ServiceConfig(
        database_url=f"sqlite:///{root / 'control.db'}",
        checkpoint_dir=root / "checkpoints",
        api_keys=frozenset({"tml-test-key", "tml-other-key"}),
        supported_models=("fake/model",),
    )
    app = create_app(config, backend)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.01)
    assert server.started
    yield {"url": f"http://127.0.0.1:{port}", "backend": backend, "app": app, "config": config}
    server.should_exit = True
    thread.join(timeout=5)

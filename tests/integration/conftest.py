from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import pytest
import torch
from pikapro.showdown import ServerConfig

from p0.format_config import FORMAT
from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.runtime import showdown
from p0.teams.corpus import pack_showdown_team
from tests.team_fixtures import DEFAULT_TEST_TEAM


@pytest.fixture(scope="session")
def battle_format() -> str:
    """Canonical battle format identifier (e.g. gen9ou) under test."""
    return FORMAT.battle_format


@pytest.fixture(scope="session")
def sample_team() -> str:
    """
    Return a packed team string converted from standard Showdown export text.

    Packed format is required for direct wire transmission when initializing
    Showdown player sessions.
    """
    return pack_showdown_team(DEFAULT_TEST_TEAM)


@pytest.fixture
def showdown_logs(monkeypatch):
    """Isolate default server logs, including servers started inside the evaluation CLI."""
    with TemporaryDirectory() as directory:
        paths = replace(showdown.DEFAULT_PATHS, artifacts_root=Path(directory))
        monkeypatch.setattr(showdown, "DEFAULT_PATHS", paths)
        yield paths.artifacts_root


class LocalServer(NamedTuple):
    websocket_url: str
    authentication_url: str = ""


@pytest.fixture
def showdown_server(showdown_assets, showdown_logs):
    """Run a local Showdown server for one test."""
    port = showdown.allocate_loopback_ports(1)[0]
    server_configuration = LocalServer(
        websocket_url=f"ws://localhost:{port}/showdown/websocket",
        authentication_url=f"http://localhost:{port}/action.php",
    )
    with showdown.start_showdown_servers(1, ports=(port,)):
        yield server_configuration


def _integration_devices() -> tuple[torch.device, ...]:
    """
    Parse requested test devices from P0_INTEGRATION_DEVICES environment variable.

    Defaults to checking both CPU and CUDA (if CUDA is actually available on the host).
    Deduplicates device entries while preserving order, falling back to CPU if empty.
    """
    requested = tuple(
        value.strip().lower()
        for value in os.getenv("P0_INTEGRATION_DEVICES", "cpu,cuda").split(",")
        if value.strip()
    )
    devices: list[torch.device] = []
    for name in requested:
        if name == "cpu":
            devices.append(torch.device("cpu"))
        elif name == "cuda" and torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        elif name != "cuda":
            raise ValueError(f"Unsupported integration-test device {name!r}")
    return tuple(dict.fromkeys(devices)) or (torch.device("cpu"),)


@pytest.fixture(params=_integration_devices(), ids=lambda device: device.type)
def model_device(request: pytest.FixtureRequest) -> torch.device:
    """Parametrize tests across available execution devices (e.g., CPU, CUDA)."""
    return request.param


@pytest.fixture
def model_policy(model_device: torch.device):
    """
    Instantiate a minimal Transformer policy in eval mode for integration testing.

    Uses small dimensions (d_model=32, 1 reducer layer) to keep forward pass execution
    fast while exercising the complete forward pipeline and action masking on the target device.
    """
    policy = build_policy(
        ModelConfig(d_model=32, nhead=2, reducer_layers=1, dim_feedforward=128),
        default_runtime_resources(),
    )
    return policy.to(model_device).eval()


@contextmanager
def _live_server(directory: Path, port: int, login_port: int | None = None):
    """Run the pinned server with isolated test permissions and optional signed login."""
    server_log = directory / "showdown.log"
    with server_log.open("w") as output:
        process = subprocess.Popen(
            [
                "node",
                "--require",
                str(Path(__file__).with_name("live_server.cjs")),
                "pokemon-showdown",
                "start",
                *([] if login_port else ["--no-security"]),
                "--skip-build",
                str(port),
            ],
            cwd=showdown.DEFAULT_PATHS.showdown_root,
            env=os.environ | {"P0_LOGIN_PORT": str(login_port or "")},
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 20
            while True:
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(f"Test Showdown did not start: {server_log.read_text()}")
                    time.sleep(0.05)
            yield ServerConfig(f"ws://127.0.0.1:{port}/showdown/websocket")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)


@pytest.fixture(scope="module")
def forced_result_server(showdown_assets, tmp_path_factory):
    (port,) = showdown.allocate_loopback_ports(1)
    with _live_server(tmp_path_factory.mktemp("forced-results"), port) as server:
        yield server


@pytest.fixture(scope="module")
def secure_server(showdown_assets, tmp_path_factory):
    port, login_port = showdown.allocate_loopback_ports(2)
    with _live_server(tmp_path_factory.mktemp("signed-login"), port, login_port) as server:
        yield server.websocket_url, f"http://127.0.0.1:{login_port}/api/login"

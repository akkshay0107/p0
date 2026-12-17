from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from poke_env import LocalhostServerConfiguration, ServerConfiguration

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


@pytest.fixture
def showdown_server(showdown_assets, showdown_logs):
    """Run a local Showdown server for one test."""
    port = showdown.allocate_loopback_ports(1)[0]
    server_configuration = ServerConfiguration(
        websocket_url=f"ws://localhost:{port}/showdown/websocket",
        authentication_url=LocalhostServerConfiguration.authentication_url,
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

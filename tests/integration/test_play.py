"""Live completion tests for the play command."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from pikapro.showdown import ServerConfig, SessionHandler, ShowdownClient

from p0.cli.play import run_bot
from p0.format_config import FORMAT
from p0.teams.corpus import pack_showdown_team
from p0.training.checkpoint import CheckpointStore
from p0.training.config import BotConfig
from tests.team_fixtures import DEFAULT_TEST_TEAM, default_test_corpus


@pytest.mark.heavy
@pytest.mark.integration
class TestPlayCommand:
    @pytest.mark.asyncio
    async def test_password_requires_explicit_login_service(self, model_policy, tmp_path):
        checkpoint = tmp_path / "policy.pt"
        CheckpointStore().save_policy(checkpoint, model_policy)
        with pytest.raises(ValueError, match="bot.authentication_url"):
            await run_bot(
                checkpoint,
                default_test_corpus(),
                BotConfig(),
                "LocalBot",
                "test",
                challenge_limit=1,
                opponent=None,
            )

    @pytest.mark.asyncio
    async def test_challenge_limit_waits_for_parent_series(
        self, showdown_server, model_policy, tmp_path: Path
    ) -> None:
        """The command exits only after all children of its accepted Bo3 finish."""
        checkpoint = tmp_path / "policy.pt"
        team_file = tmp_path / "team.txt"
        config_file = tmp_path / "play-config.yaml"
        log_file = tmp_path / "play.log"
        CheckpointStore().save_policy(checkpoint, model_policy)
        team_file.write_text(DEFAULT_TEST_TEAM)
        config_file.write_text(
            "bot:\n"
            f"  websocket_url: {json.dumps(showdown_server.websocket_url)}\n"
            f"  authentication_url: {json.dumps(showdown_server.authentication_url)}\n",
            encoding="utf-8",
        )
        (tmp_path / "sitecustomize.py").write_text(
            "import sys\nsys.modules['poke_env'] = None\nprint('poke-env blocked', flush=True)\n"
        )
        opponent = ShowdownClient(
            "PlayOpponent",
            server=ServerConfig(showdown_server.websocket_url),
            handler=SessionHandler("random"),
        )
        process: subprocess.Popen[str] | None = None
        try:
            await opponent.connect()
            with log_file.open("w") as output:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "p0.cli.play",
                        "--config",
                        str(config_file),
                        "--checkpoint",
                        str(checkpoint),
                        "--team-file",
                        str(team_file),
                        "--challenge-limit",
                        "1",
                        "--opponent",
                        "PlayOpponent",
                    ],
                    stdout=output,
                    stderr=output,
                    text=True,
                    env=os.environ
                    | {
                        "PYTHONPATH": str(tmp_path),
                        "SHOWDOWN_USERNAME": "PlayLifecycleBot",
                        "SHOWDOWN_PASSWORD": "",
                    },
                )
                deadline = asyncio.get_running_loop().time() + 30
                while "logged in name='PlayLifecycleBot'" not in log_file.read_text():
                    if process.poll() is not None:
                        pytest.fail(f"Play command exited during startup: {log_file.read_text()}")
                    if asyncio.get_running_loop().time() >= deadline:
                        pytest.fail(f"Play command did not log in: {log_file.read_text()}")
                    await asyncio.sleep(0.1)

                (series,) = await asyncio.wait_for(
                    opponent.challenge(
                        "PlayLifecycleBot", FORMAT.bo3_format, pack_showdown_team(DEFAULT_TEST_TEAM)
                    ),
                    timeout=120,
                )
                exit_code = await asyncio.wait_for(asyncio.to_thread(process.wait), timeout=120)

            assert exit_code == 0, log_file.read_text()
            assert "poke-env blocked" in log_file.read_text()
            assert series.finished and series.room in log_file.read_text()
            assert "series end" in log_file.read_text()
            assert 2 <= len(opponent.results) == len(series.games) <= 3
            assert all(battle.finished for battle in opponent.results)
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                await asyncio.to_thread(process.wait, timeout=10)
            await opponent.close()

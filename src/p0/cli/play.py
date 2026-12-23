"""Play a checkpoint against Showdown challengers."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import sys
from collections.abc import Sequence
from pathlib import Path

from pikapro.showdown import LOCAL, ServerConfig, ShowdownClient

from p0.format_config import FORMAT
from p0.paths import DEFAULT_PATHS
from p0.pikapro.client import PasswordClient, play_series
from p0.rl_player import RLPlayer, load_player_policy
from p0.teams.corpus import TeamCorpus, corpus_from_team_files, load_team_corpus
from p0.training.config import BotConfig, load_config

logger = logging.getLogger(__name__)


async def run_bot(
    checkpoint: Path,
    team_source: TeamCorpus,
    bot: BotConfig,
    username: str,
    password: str | None,
    *,
    opponent: str | None,
) -> None:
    """Accept one challenge at a time until cancelled."""
    player = RLPlayer(load_player_policy(checkpoint))
    url = bot.websocket_url or LOCAL.websocket_url
    if password:
        if not bot.authentication_url:
            raise ValueError("Set bot.websocket_url and bot.authentication_url for password login.")
        client = PasswordClient(username, password, url, bot.authentication_url, player)
    else:
        client = ShowdownClient(username, server=ServerConfig(url), handler=player)

    rng = random.Random()
    async with client:
        while True:
            await play_series(client, opponent, team_source, rng)


def play(
    checkpoint: Path,
    *,
    config_path: Path | None,
    team_files: Sequence[Path] | None,
    pool: str,
    opponent: str | None,
) -> int:
    """Prepare the teams and account, then run the bot. Returns the exit code."""
    try:
        bot = load_config(config_path).bot
        username = os.getenv("SHOWDOWN_USERNAME", bot.username)
        if not username.strip():
            raise ValueError("SHOWDOWN_USERNAME must not be empty.")
        team_source = (
            corpus_from_team_files(team_files, FORMAT.bo3_format)
            if team_files
            else load_team_corpus(DEFAULT_PATHS.teams_root / pool, FORMAT.bo3_format)
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Error preparing live play: {exc}", file=sys.stderr)
        return 1

    try:
        asyncio.run(
            run_bot(
                checkpoint,
                team_source,
                bot,
                username,
                os.getenv("SHOWDOWN_PASSWORD") or None,
                opponent=opponent,
            )
        )
    except KeyboardInterrupt:
        logger.info("Exiting on user interrupt.")
    except (OSError, RuntimeError, ValueError) as exc:
        logger.error("Run error: %s", exc)
        return 1
    return 0

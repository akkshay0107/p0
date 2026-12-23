"""Evaluation harness for policy and baseline opponents in Pokemon Showdown Bo3."""

from __future__ import annotations

import asyncio
import logging
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pikapro.showdown import BattleRoom, ServerConfig, SessionHandler, ShowdownClient, to_id

from p0.format_config import FORMAT
from p0.model.policy import PolicyNet
from p0.pikapro.client import play_series
from p0.rl_player import RLPlayer
from p0.teams.corpus import TeamCorpus, load_team_corpus

logger = logging.getLogger(__name__)


def wilson_score_interval(wins: int, total: int) -> tuple[float, float]:
    """Calculate the Wilson 95% score confidence interval."""
    if total == 0:
        return 0.0, 0.0
    p = wins / total
    z = 1.96
    denominator = 1 + (z**2) / total
    center = p + (z**2) / (2 * total)
    spread = z * math.sqrt((p * (1 - p) + (z**2) / (4 * total)) / total)
    lower = (center - spread) / denominator
    upper = (center + spread) / denominator
    return max(0.0, lower), min(1.0, upper)


class Baseline(SessionHandler):
    """Count a built-in policy failure as a fallback in the client result."""

    async def choose(self, rooms: list[BattleRoom]) -> list[str | None]:
        choices = await super().choose(rooms)
        if "default" in choices:
            raise RuntimeError("Pikapro baseline could not choose an action")
        return choices


def create_eval_player(spec: PolicyNet | str | None, *, seed: int) -> RLPlayer | Baseline:
    """Select a checkpoint handler or a stock Pikapro baseline."""
    if isinstance(spec, PolicyNet):
        return RLPlayer(spec)
    match (spec or "random").lower().strip():
        case "random":
            return Baseline("random", seed=seed)
        case "max_power" | "max_base_power":
            return Baseline("max_base_power", seed=seed)
        case "simple_heuristics" | "heuristic" | "heuristics":
            return Baseline("simple_heuristics", seed=seed)
        case _:
            raise ValueError(f"Unknown evaluation opponent type {spec!r}")


@dataclass(frozen=True, slots=True)
class MatchupResult:
    """Summary of games and win rates from an evaluation matchup."""

    policy_a: str
    policy_b: str
    total_games: int
    wins_a: int
    wins_b: int
    ties: int
    win_rate_a: float
    confidence_interval_a: tuple[float, float]
    team_category: str = "default"
    per_team_results: Mapping[str, Any] = field(default_factory=dict)
    per_team_a_results: Mapping[str, Any] = field(default_factory=dict)
    per_team_b_results: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_a": self.policy_a,
            "policy_b": self.policy_b,
            "team_category": self.team_category,
            "total_games": self.total_games,
            "wins_a": self.wins_a,
            "wins_b": self.wins_b,
            "ties": self.ties,
            "win_rate_a": self.win_rate_a,
            "confidence_interval_a": list(self.confidence_interval_a),
            "per_team_results": dict(self.per_team_results),
            "per_team_a_results": dict(self.per_team_a_results),
            "per_team_b_results": dict(self.per_team_b_results),
        }


def _record(store: dict[str, dict[str, Any]], key: str, won: bool) -> None:
    """Count one series result for a team key and refresh its win rate."""
    stats = store.setdefault(key, {"wins": 0, "games": 0, "win_rate": 0.0})
    stats["games"] += 1
    if won:
        stats["wins"] += 1
    stats["win_rate"] = stats["wins"] / stats["games"]


class EvaluationHarness:
    """Coordinates and runs matchups between policies and baseline opponents."""

    def __init__(
        self,
        *,
        teams_path: Path | None = None,
        episodes_per_matchup: int = 20,
        seed: int = 0,
    ) -> None:
        self.teams_path = teams_path
        self.format_id = FORMAT.bo3_format
        self.episodes_per_matchup = episodes_per_matchup
        self.rng = random.Random(seed)

    def build_team_source(self) -> TeamCorpus:
        """Load the team corpus from the configured teams path."""
        if self.teams_path is None:
            raise ValueError("Evaluation requires teams_path to build a team source")

        return load_team_corpus(self.teams_path, self.format_id)

    async def run_matchup(
        self,
        name_a: str,
        policy_a: PolicyNet | str | None,
        name_b: str,
        policy_b: PolicyNet | str | None,
        *,
        team_source: TeamCorpus,
        server_configuration: ServerConfig,
        team_category: str = "default",
    ) -> MatchupResult:
        """
        Run a matchup between two players on the given team source.

        Plays episodes_per_matchup Bo3 series one after another, one battle
        at a time, and scores each series by the parent-series winner that
        both clients receive. Counts and win rates are per series, not per
        game. Team seeds come from the evaluator RNG, so a fixed evaluator
        seed repeats the team draws. Both player connections are closed on
        exit, including on failure.

        Raises ValueError when a policy name is not a supported built-in
        opponent. Raises RuntimeError on a fallback, an incomplete or
        disputed parent result, or an unexpected winner. Raises
        TimeoutError when a series result does not arrive within 120 seconds.

        Arguments:
            name_a: Label for player A in the result.
            policy_a: Policy network for player A, or a built-in opponent name
                ("random", "max_power", "simple_heuristics"); None means "random".
            name_b: Label for player B in the result.
            policy_b: Policy network or built-in opponent name for player B.
            team_source: Source both players sample their teams from.
            server_configuration: Showdown server both players connect to.
            team_category: Label stored in the result for this team source.

        Returns:
            MatchupResult with series counts, ties, player A's win rate and
            Wilson confidence interval, and win counts keyed by packed team
            strings for team pairs and for each side's teams.
        """
        logger.info(
            "Starting matchup: %s vs %s (%d episodes)",
            name_a,
            name_b,
            self.episodes_per_matchup,
        )
        seed_a, seed_b = (self.rng.randint(0, 1_000_000) for _ in range(2))
        rng_a, rng_b = random.Random(seed_a), random.Random(seed_b)
        player_a = ShowdownClient(
            f"evala{self.rng.randint(1000, 9999)}",
            server=server_configuration,
            handler=create_eval_player(policy_a, seed=seed_a),
            reconnect=False,
        )
        player_b = ShowdownClient(
            f"evalb{self.rng.randint(1000, 9999)}",
            server=server_configuration,
            handler=create_eval_player(policy_b, seed=seed_b),
            reconnect=False,
        )
        per_team: dict[str, dict[str, Any]] = {}
        per_team_a: dict[str, dict[str, Any]] = {}
        per_team_b: dict[str, dict[str, Any]] = {}
        wins_a = wins_b = 0
        async with player_a, player_b:
            for _ in range(self.episodes_per_matchup):
                async with asyncio.timeout(120):
                    (team_a, a), (team_b, b) = await asyncio.gather(
                        play_series(player_a, player_b.user_id, team_source, rng_a, challenge=True),
                        play_series(player_b, player_a.user_id, team_source, rng_b),
                    )
                if (a.room, a.winner, a.tie) != (b.room, b.winner, b.tie):
                    raise RuntimeError("Evaluation clients received different parent results")
                winner = to_id(a.winner) if a.winner else None
                if not a.tie and winner not in {player_a.user_id, player_b.user_id}:
                    raise RuntimeError(f"Unexpected parent-series winner {winner!r}")
                won_a, won_b = winner == player_a.user_id, winner == player_b.user_id
                wins_a += won_a
                wins_b += won_b
                _record(per_team, f"{team_a}:{team_b}", won_a)
                _record(per_team_a, team_a, won_a)
                _record(per_team_b, team_b, won_b)

        total_games = self.episodes_per_matchup
        ties = total_games - wins_a - wins_b
        win_rate_a = wins_a / max(1, total_games)
        ci_a = wilson_score_interval(wins_a, total_games)

        return MatchupResult(
            policy_a=name_a,
            policy_b=name_b,
            total_games=total_games,
            wins_a=wins_a,
            wins_b=wins_b,
            ties=ties,
            win_rate_a=win_rate_a,
            confidence_interval_a=ci_a,
            team_category=team_category,
            per_team_results=per_team,
            per_team_a_results=per_team_a,
            per_team_b_results=per_team_b,
        )

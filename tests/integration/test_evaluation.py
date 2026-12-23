from __future__ import annotations

import asyncio
import random

import pytest
from pikapro.showdown import ServerConfig, SessionHandler, ShowdownClient

from p0.evaluation.harness import EvaluationHarness
from p0.format_config import FORMAT
from tests.team_fixtures import default_test_corpus


class _ResultDrivingPlayer(SessionHandler):
    """Send result commands through real child battles on the isolated server."""

    client: ShowdownClient

    def __init__(self, outcomes: tuple[str, ...]) -> None:
        self.outcomes = outcomes
        self.commanded_games: set[str] = set()
        super().__init__("random")

    async def choose(self, rooms):
        for room in rooms:
            if room.turn and room.id not in self.commanded_games:
                outcome = self.outcomes[len(self.commanded_games)]
                self.commanded_games.add(room.id)
                command = "/forcetie" if outcome == "tie" else f"/forcewin {outcome}"
                await self.client.send(command, room.id)
        return await super().choose(rooms)


@pytest.mark.heavy
class TestEvaluation:
    @pytest.mark.integration
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("outcomes", "expected_winner"),
        (
            (("a", "tie", "tie"), "a"),
            (("b", "tie", "tie"), "b"),
            (("a", "b", "tie"), None),
            (("a", "a"), "a"),
            (("a", "b", "a"), "a"),
        ),
    )
    async def test_parent_series_result_with_ties(
        self, forced_result_server, outcomes: tuple[str, ...], expected_winner: str | None
    ) -> None:
        label = "".join(outcome[0] for outcome in outcomes)
        name_a = f"TieA{label}"
        name_b = f"TieB{label}"
        commands = tuple(
            name_a if outcome == "a" else name_b if outcome == "b" else "tie"
            for outcome in outcomes
        )
        source = default_test_corpus()
        driver = _ResultDrivingPlayer(commands)
        first = driver.client = ShowdownClient(name_a, server=forced_result_server, handler=driver)
        second = ShowdownClient(name_b, server=forced_result_server, handler=SessionHandler())
        async with first, second, asyncio.timeout(30):
            (a,), (b,) = await asyncio.gather(
                first.challenge(name_b, FORMAT.bo3_format, source.sample(random.Random(0))),
                second.accept_challenges(
                    name_a, team=source.sample(random.Random(1)), format=FORMAT.bo3_format
                ),
            )
            assert a.finished and b.finished
            assert a.room == b.room
            assert a.winner == b.winner
            expected = (
                name_a if expected_winner == "a" else name_b if expected_winner == "b" else None
            )
            assert a.winner == expected
            assert a.tie == b.tie == (expected is None)
            assert len(driver.commanded_games) == len(outcomes)

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_evaluation_harness_completes_matchup(self, showdown_server) -> None:
        """
        Verify EvaluationHarness runs a live matchup between baseline random players and tracks stats.

        Checks that the matchup completes without unhandled exceptions, computes win rates,
        aggregates results per team archetype, and produces a complete dictionary serialization
        containing confidence intervals and metadata suitable for logging.
        """

        harness = EvaluationHarness(
            episodes_per_matchup=1,
            seed=42,
        )
        fallback = default_test_corpus()

        result = await harness.run_matchup(
            name_a="RandomA",
            policy_a=None,
            name_b="RandomB",
            policy_b=None,
            team_category="fallback",
            team_source=fallback,
            server_configuration=ServerConfig(showdown_server.websocket_url),
        )

        assert result.policy_a == "RandomA"
        assert result.policy_b == "RandomB"
        assert result.team_category == "fallback"
        assert result.total_games == 1
        assert result.wins_a + result.wins_b == 1
        assert result.ties == 0
        assert result.win_rate_a in (0.0, 1.0)
        assert len(result.per_team_results) == 1
        stats = next(iter(result.per_team_results.values()))
        assert stats["games"] == 1
        assert stats["wins"] == result.wins_a
        assert stats["win_rate"] == pytest.approx(stats["wins"] / stats["games"])

        # Verify dictionary serialization schema matches downstream reporting contracts
        dct = result.to_dict()
        assert set(dct) == {
            "policy_a",
            "policy_b",
            "team_category",
            "total_games",
            "wins_a",
            "wins_b",
            "ties",
            "win_rate_a",
            "confidence_interval_a",
            "per_team_results",
            "per_team_a_results",
            "per_team_b_results",
        }
        assert dct["confidence_interval_a"] == list(result.confidence_interval_a)
        assert dct["total_games"] == 1
        assert len(dct["per_team_results"]) == 1

    @pytest.mark.integration
    @pytest.mark.asyncio
    @pytest.mark.parametrize("policy_side", ("a", "b"))
    async def test_live_evaluation_runs_model_policy_against_random_opponent(
        self,
        showdown_server,
        model_policy,
        policy_side: str,
    ) -> None:
        """Verify live evaluation works symmetrically when the neural policy is player A or player B."""
        policy_a = model_policy if policy_side == "a" else None
        policy_b = model_policy if policy_side == "b" else None
        name_a = "ModelA" if policy_a is not None else "RandomA"
        name_b = "ModelB" if policy_b is not None else "RandomB"

        result = await EvaluationHarness(
            episodes_per_matchup=1,
            seed=23,
        ).run_matchup(
            name_a=name_a,
            policy_a=policy_a,
            name_b=name_b,
            policy_b=policy_b,
            team_category="fallback",
            team_source=default_test_corpus(),
            server_configuration=ServerConfig(showdown_server.websocket_url),
        )

        assert (result.policy_a, result.policy_b) == (name_a, name_b)
        assert result.total_games == 1
        assert result.wins_a + result.wins_b + result.ties == result.total_games
        assert result.win_rate_a == pytest.approx(result.wins_a / result.total_games)
        assert result.per_team_a_results
        assert result.per_team_b_results
        assert sum(stats["games"] for stats in result.per_team_a_results.values()) == 1
        assert sum(stats["games"] for stats in result.per_team_b_results.values()) == 1

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_live_evaluation_matchup_serializes_per_team_outcomes(
        self, showdown_server
    ) -> None:
        harness = EvaluationHarness(episodes_per_matchup=2, seed=17)
        result = await harness.run_matchup(
            name_a="random-a",
            policy_a=None,
            name_b="random-b",
            policy_b=None,
            team_category="fallback",
            team_source=default_test_corpus(),
            server_configuration=ServerConfig(showdown_server.websocket_url),
        )

        assert result.total_games == 2
        assert result.wins_a + result.wins_b + result.ties == result.total_games

        # Validate accounting consistency across overall per_team, player A per-team, and player B per-team maps
        aggregates = (
            (result.per_team_results, result.wins_a),
            (result.per_team_a_results, result.wins_a),
            (result.per_team_b_results, result.wins_b),
        )
        for stats_by_team, expected_wins in aggregates:
            assert stats_by_team
            assert all(
                set(stats) == {"wins", "games", "win_rate"} for stats in stats_by_team.values()
            )
            # The sum of games across all team keys must equal the total matchup episode count
            assert sum(stats["games"] for stats in stats_by_team.values()) == result.total_games
            # The sum of recorded wins across teams must equal the corresponding player's total wins
            assert sum(stats["wins"] for stats in stats_by_team.values()) == expected_wins
            assert all(
                0 <= stats["wins"] <= stats["games"]
                and stats["win_rate"] == pytest.approx(stats["wins"] / stats["games"])
                for stats in stats_by_team.values()
            )

    @pytest.mark.integration
    @pytest.mark.asyncio
    @pytest.mark.parametrize("opponent_type", ("max_power", "simple_heuristics"))
    async def test_live_evaluation_runs_against_heuristic_opponents(
        self,
        showdown_server,
        model_policy,
        opponent_type: str,
    ) -> None:
        """Play the checkpoint against each Pikapro heuristic."""
        harness = EvaluationHarness(episodes_per_matchup=1, seed=42)
        result = await harness.run_matchup(
            name_a="ModelPlayer",
            policy_a=model_policy,
            name_b=f"Opponent_{opponent_type}",
            policy_b=opponent_type,
            team_category="test_heuristics",
            team_source=default_test_corpus(),
            server_configuration=ServerConfig(showdown_server.websocket_url),
        )

        assert result.policy_a == "ModelPlayer"
        assert result.policy_b == f"Opponent_{opponent_type}"
        assert result.total_games >= 1
        assert result.wins_a + result.wins_b + result.ties == result.total_games
        assert 0.0 <= result.win_rate_a <= 1.0

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_default_choice_invalidates_evaluation(self, showdown_server, monkeypatch):
        """Pikapro can finish a game after substituting a default for a failed policy."""
        choose = SessionHandler.choose

        async def fail_once(self, rooms):
            monkeypatch.setattr(SessionHandler, "choose", choose)
            return ["default"]

        monkeypatch.setattr(SessionHandler, "choose", fail_once)
        with pytest.raises(RuntimeError, match="Showdown handler failed"):
            await EvaluationHarness(episodes_per_matchup=1).run_matchup(
                "a",
                "random",
                "b",
                "random",
                team_source=default_test_corpus(),
                server_configuration=ServerConfig(showdown_server.websocket_url),
            )

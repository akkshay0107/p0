"""Compare public evidence to the same game's private orders and frozen p0 inputs."""

import json
from collections import Counter

import pytest

from p0.format_config import FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import NUM_IDX_LEGALITY_UNKNOWN
from p0.replays.compile import compile_payloads
from p0.replays.schema import LabelKind
from tests.integration.test_random_replay_reconstruction import _assert_expected_observation_fields
from tests.migration.conftest import PLAYERS, Decision, Game, replay_showdown
from tests.migration.test_mechanics import REGRESSIONS, play_seeded

pytestmark = pytest.mark.migration


def _compare_public(lines: list[str], orders: list[list[Decision]]) -> Counter[LabelKind]:
    assert sum(line.startswith("|showteam|") for line in lines) == 2
    assert not any(line.startswith(("|request|", "|error|", "|split|")) for line in lines)
    payload = dict(
        id="paired", formatid=FORMAT.bo3_format, players=list(PLAYERS), log=lines, uploadtime=1
    )
    result = compile_payloads([payload])
    assert result.metrics.counters["accepted_games"] == 1, result.rejection_counters
    game = result.accepted_series[0].games[0]
    builder = ObservationBuilder(default_runtime_resources())
    labels = Counter()
    for seat, perspective in enumerate(game.perspectives):
        for live, snapshot, decision in zip(
            orders[seat], perspective.snapshots, perspective.decisions, strict=True
        ):
            view = snapshot.view
            evidence = decision.evidence
            labels[evidence.label_kind] += 1
            if evidence.label_kind == LabelKind.UNKNOWN:
                assert not evidence.candidates and evidence.tags
            else:
                assert live.actions in evidence.candidates, (seat, decision, live.order)
                assert (len(evidence.candidates) == 1) == (evidence.label_kind == LabelKind.EXACT)
            replay = builder.build(view, {})
            _assert_expected_observation_fields(live.observation, replay, compare_event_values=True)
            assert view.teampreview == live.request.get("teamPreview", False)
            if view.teampreview:
                assert all(mon.selected_in_teampreview is None for mon in view.team.values())
            else:
                for slot, mon in enumerate(view.active_pokemon):
                    if mon is not None:
                        assert replay.numerical[slot, NUM_IDX_LEGALITY_UNKNOWN] == 1
                        assert live.observation.numerical[slot, NUM_IDX_LEGALITY_UNKNOWN] == 0
    return labels


def test_public_decisions_match_frozen_orders(game: Game):
    # test_battle drives the native path from these same private decisions.
    orders = [[row for row in game.decisions if row.side == seat] for seat in (0, 1)]
    labels = _compare_public(game.spectator, orders)
    assert labels[LabelKind.EXACT] and labels[LabelKind.PARTIAL]


def test_rejected_switch_does_not_create_a_public_decision():
    case = REGRESSIONS["games"]["trapped-switch"]
    teams = [REGRESSIONS["teams"][i] for i in case["matchup"]]
    trace = play_seeded(teams, case["seed"], retries=True)
    record = dict(
        seed="sodium," + trace.seed.hex(),
        orders=trace.orders,
        turns=trace.native.engine.turn,
        retry=True,
        spectator=True,
    )
    (streams,) = replay_showdown(dict(teams=teams, games=[record]))
    *private, public = streams
    assert sum(map(len, trace.errors)) == 1
    accepted = []
    for lines, decisions in zip(private, trace.decisions, strict=True):
        rows = []
        attempts = iter(decisions)
        for line in lines:
            if line.startswith("|request|") and not json.loads(line[9:]).get("wait"):
                rows.append(next(attempts))
            elif line.startswith("|error|"):
                assert "trapped" in line and "switch" in rows.pop().order
        assert next(attempts, None) is None
        accepted.append(rows)
    assert sum(map(len, accepted)) == len(trace.orders) - 1
    _compare_public(public, accepted)


def test_transformed_protean_type_matches_the_public_log():
    # Both seats share tracking code. The replay path checks them against Showdown.
    game = REGRESSIONS["games"]["transformed-protean"]
    teams = [REGRESSIONS["teams"][i] for i in game["matchup"]]
    trace = play_seeded(teams, game["seed"])
    record = dict(
        seed="sodium," + trace.seed.hex(),
        orders=trace.orders,
        turns=trace.battle.engine.turn,
        spectator=True,
    )
    ((_, _, public),) = replay_showdown(dict(teams=teams, games=[record]))
    assert any("typechange" in line and ": Ditto|" in line for line in public)
    _compare_public(public, trace.decisions)

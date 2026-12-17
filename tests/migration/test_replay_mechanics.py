"""Scripted Showdown games with private orders withheld from reconstruction."""

import gzip
import json
from itertools import product

import numpy as np
import pytest
import torch

from p0.battle.legality import action_mask, legal_actions, second_action_mask
from p0.format_config import FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.pikapro.native import NativeBattle
from p0.replays.compile import compile_payloads, write_tensor_shards
from p0.replays.dataset import LazyReplayDataset
from p0.replays.reconstruction.projection import ProjectedSnapshot, ReplayPokemonView
from p0.replays.schema import DecisionType, LabelKind, MaskProvenance
from p0.runtime import poke_env_patches
from tests.integration.test_random_replay_reconstruction import _assert_expected_observation_fields
from tests.migration.conftest import PLAYERS, ROOT, _capture, replay_showdown
from tests.unit.replay_fixtures import decision_payload

pytestmark = pytest.mark.migration
CASES = json.loads((ROOT / "fixtures/public-games.json").read_text())


@pytest.fixture(scope="module")
def channels(showdown_assets):
    streams = replay_showdown({"games": list(CASES.values())})
    return dict(zip(CASES, streams, strict=True))


def _public(lines, name):
    assert not any(line.startswith(("|request|", "|error|", "|split|")) for line in lines)
    assert sum(line.startswith("|showteam|") for line in lines) == 2
    return dict(id=name, formatid=FORMAT.bo3_format, players=list(PLAYERS), log=lines, uploadtime=1)


def _game(channels, name, **options):
    result = compile_payloads([_public(channels[name][2], name)], **options)
    assert result.metrics.counters["accepted_games"] == 1, result.rejection_counters
    return result.accepted_series[0].games[0]


@pytest.mark.parametrize("limit", [64, 256])
def test_all_public_decision_boundaries_and_evidence_match_frozen_p0(
    channels, showdown_streams, limit
):
    # Membership alone would let a compiler return every move or mark hard rows UNKNOWN.
    reference = json.loads(
        gzip.decompress((ROOT / "fixtures/public-decisions.json.gz").read_bytes())
    )
    games = {str(i): streams for i, streams in enumerate(showdown_streams)}
    games.update(channels)
    assert games.keys() == reference.keys()
    for name in games:
        game = _game(games, name, max_candidates=limit)
        for perspective, expected in zip(game.perspectives, reference[name], strict=True):
            for decision, row in zip(perspective.decisions, expected, strict=True):
                evidence = row["evidence"]
                if limit == 64 and len(evidence["candidates"]) > limit:
                    assert evidence["label_kind"] == LabelKind.PARTIAL
                    evidence.update(
                        label_kind=LabelKind.UNKNOWN,
                        candidates=[],
                        confidence=0.0,
                        tags=[*evidence["tags"], "candidate_cap_or_illegal"],
                    )
                assert decision.to_dict() == row, (
                    name,
                    perspective.player,
                    decision.decision_index,
                )


@pytest.mark.parametrize("name", CASES)
def test_each_public_label_against_accepted_private_order(channels, name):
    record = CASES[name]
    p1, p2, public = channels[name]
    game = _game(channels, name)
    poke_env_patches.install()
    builder = ObservationBuilder(default_runtime_resources())
    seats = []
    for side, lines in enumerate((p1, p2)):
        orders = [order[3:] for order in record["orders"] if order.startswith(f"p{side + 1} ")]
        accepted = _capture(side, record["teams"][side], lines, orders)
        seats.append(iter(accepted))
        perspective = game.perspectives[side]
        for live, snapshot, decision in zip(
            accepted, perspective.snapshots, perspective.decisions, strict=True
        ):
            evidence = decision.evidence
            assert evidence.mask_provenance == MaskProvenance.CONSERVATIVE_RECONSTRUCTED
            if evidence.label_kind == LabelKind.UNKNOWN:
                assert evidence.tags and evidence.confidence == 0 and not evidence.candidates
            else:
                assert live.actions in evidence.candidates, (side, live.order, decision)
            _assert_expected_observation_fields(
                live.observation, builder.build(snapshot.view, {}), compare_event_values=True
            )

    seed = bytes.fromhex(record["seed"].removeprefix("sodium,")).ljust(32, b"\0")
    native = NativeBattle(record["teams"], seed, players=PLAYERS)
    for order in record["orders"]:
        side = int(order[1]) - 1
        live = next(seats[side])
        seat = native.view(side)
        assert seat.request == live.request
        np.testing.assert_array_equal(action_mask(seat.decision), live.mask)
        np.testing.assert_array_equal(
            second_action_mask(seat.decision, live.actions[0]), live.second_mask
        )
        for actual, expected in zip(
            builder.build(seat).tensors(), live.observation.tensors(), strict=True
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert str(native.submit(side, live.actions)) == live.order
    assert native.engine.over and native.engine.winner == game.document.outcome.winner
    assert game.document.outcome.winner in (0, 1)
    assert public[-1] == f"|win|{PLAYERS[game.document.outcome.winner]}"


def _lead(snapshot: ProjectedSnapshot, *, opposing: bool = False) -> ReplayPokemonView:
    view = snapshot.view
    lead = (view.opponent_active_pokemon if opposing else view.active_pokemon)[0]
    assert lead is not None, snapshot.pre_line_index
    return lead


def test_illusion_disclosure_changes_label_but_not_prior_opponent_input(channels):
    disguised, real = (_game(channels, name) for name in ("illusion", "real"))
    first, second = (channels[name][2] for name in ("illusion", "real"))
    assert first[: first.index("|turn|1") + 1] == second[: second.index("|turn|1") + 1]
    assert "|-end|p1a: Zoroark|Illusion" in first
    assert "|-end|p1a: Zoroark|Illusion" not in second[: second.index("|turn|2")]
    builder = ObservationBuilder(default_runtime_resources())
    for index in (0, 1):
        a, b = (game.perspectives[1].snapshots[index].view for game in (disguised, real))
        for left, right in zip(builder.build(a).tensors(), builder.build(b).tensors(), strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
    for game, species, leads in ((disguised, "Zoroark", 1), (real, "Regidrago", 19)):
        actor, observer = game.perspectives
        assert {pair[0] for pair in actor.decisions[0].evidence.candidates} == {leads}
        assert _lead(actor.snapshots[1]).species == species
        assert _lead(observer.snapshots[1], opposing=True).species == "Regidrago"
        assert _lead(observer.snapshots[2], opposing=True).species == species
    # Fake Out hides the choice in the first slot. Only Garchomp's Protect is certain.
    evidence = disguised.perspectives[0].decisions[1].evidence
    assert "no_observed_order" in evidence.tags
    assert evidence.label_kind == LabelKind.PARTIAL and evidence.confidence == 0.5
    # Four possible reserves, four single-target moves, forced action or pass.
    assert set(evidence.candidates) == {
        (a, 19) for a in (3, 4, 5, 6, 7, 10, 11, 12, 15, 16, 17, 20, 21, 22, 25, 26, 48, 0)
    }


def test_disguised_pivot_has_a_separate_replacement_and_retains_pp(channels):
    owner, foe = _game(channels, "pivot").perspectives
    assert "|move|p1a: Regidrago|U-turn|p2a: Milotic" in channels["pivot"][2]
    assert owner.decisions[1].evidence.candidates == ((7, 19), (10, 19), (11, 19))
    assert owner.decisions[2].decision_type == DecisionType.PIVOT_SWITCH
    assert owner.decisions[2].evidence.exact_action == (3, 0)
    assert [row.view.turn for row in owner.snapshots[:5]] == [0, 1, 1, 2, 3]
    assert [row.view.turn for row in foe.snapshots[:4]] == [0, 1, 2, 3]
    assert [_lead(row, opposing=True).species for row in foe.snapshots[1:4]] == [
        "Regidrago",
        "Heatran",
        "Zoroark",
    ]
    assert [_lead(owner.snapshots[i]).moves["uturn"].current_pp for i in (1, 2, 4)] == [20, 19, 19]


def test_transform_uses_copied_slots_until_ditto_leaves(channels):
    owner, foe = _game(channels, "transform").perspectives
    assert (
        "|-transform|p1a: Ditto|p2b: Farigiraf|[from] ability: Imposter" in channels["transform"][2]
    )
    assert owner.decisions[1].evidence.exact_action == (14, 19)
    assert owner.decisions[2].evidence.exact_action == (3, 19)
    for perspective in (owner, foe):
        for index, pp in ((1, 5), (2, 4)):
            copied = _lead(perspective.snapshots[index], opposing=perspective is foe)
            assert copied.is_transformed and copied.species == "Farigiraf"
            assert copied.base_stats["hp"] == 48
            assert tuple(copied.moves) == ("helpinghand", "protect", "psychic", "trickroom")
            assert tuple((m.current_pp, m.max_pp) for m in copied.moves.values()) == (
                (5, 5),
                (pp, 5),
                (5, 5),
                (5, 5),
            )
        view = perspective.snapshots[3].view
        roster = view.team if perspective is owner else view.opponent_team
        ditto = next(m for m in roster.values() if m.species == "Ditto")
        assert not ditto.is_transformed and tuple(ditto.moves) == ("transform",)


def test_commander_before_ko_replacement_and_release(channels):
    owner, foe = _game(channels, "commander").perspectives
    assert [s.view.turn for s in owner.snapshots[:5]] == [0, 1, 2, 2, 3]
    assert [s.view.turn for s in foe.snapshots[:4]] == [0, 1, 2, 3]
    for index in (1, 2):
        view = owner.snapshots[index].view
        assert view.decision.slots[0].trapped
        assert legal_actions(view.decision, 1) == (0,)
    rows = channels["commander"][2]
    assert rows.index("|turn|2") < rows.index("|faint|p1a: Dondozo") < rows.index("|turn|3")
    assert (
        "|move|p1b: Tatsugiri|Protect|p1b: Tatsugiri"
        in rows[rows.index("|turn|3") : rows.index("|turn|4")]
    )
    assert owner.decisions[1].evidence.exact_action == (9, 0)
    # Dondozo was KO'd before its second Rain Dance. No move was observed.
    missing = owner.decisions[2].evidence
    assert missing.label_kind == LabelKind.UNKNOWN and missing.tags == ("unsupported",)
    assert missing.candidates == () and missing.confidence == 0
    assert owner.decisions[3].decision_type == DecisionType.FORCED_SWITCH
    assert owner.decisions[3].evidence.exact_action == (3, 0)
    assert 9 in legal_actions(owner.snapshots[4].view.decision, 1)
    assert owner.decisions[4].evidence.exact_action == (24, 9)


@pytest.mark.parametrize("limit", [8, 9, 256])
def test_target_ambiguity_and_candidate_limit_reach_bc_intact(channels, limit, tmp_path):
    # Leaf Storm and Wood Hammer each have three possible submitted targets.
    # Seeing both hit Dondozo doesn't prove which target was selected for either move.
    rows = channels["commander"][2]
    assert "|move|p2a: Serperior|Leaf Storm|p1a: Dondozo" in rows
    assert "|move|p2b: Rillaboom|Wood Hammer|p1a: Dondozo" in rows
    result = compile_payloads([_public(rows, "commander")], max_candidates=limit)
    evidence = result.accepted_series[0].games[0].perspectives[1].decisions[1].evidence
    expected = tuple(product((7, 10, 11), (23, 25, 26))) if limit >= 9 else ()
    kind = LabelKind.PARTIAL if expected else LabelKind.UNKNOWN
    assert evidence.candidates == expected and evidence.label_kind == kind
    assert evidence.tags == (
        ("execution_target",) if expected else ("execution_target", "candidate_cap_or_illegal")
    )
    built = write_tensor_shards(
        result, tmp_path, max_candidates=limit, created_at="2026-12-14T00:00:00Z"
    )
    owner, foe = LazyReplayDataset(built.manifest_path)
    for chunk, index, label, candidates, confidence in [
        (owner, 1, LabelKind.EXACT, ((9, 0),), 1.0),
        (owner, 2, LabelKind.UNKNOWN, (), 0.0),
        (owner, 3, LabelKind.EXACT, ((3, 0),), 1.0),
        (foe, 1, kind, expected, 0.5 if expected else 0.0),
    ]:
        start, end = chunk.candidate_offsets[index : index + 2].tolist()
        assert chunk.label_kind[index] == label
        assert chunk.label_confidence[index] == confidence
        assert chunk.loss_mask[index] == float(bool(candidates))
        assert chunk.candidate_values[start:end].tolist() == [list(pair) for pair in candidates]
        if not candidates:
            assert chunk.exact_action[index].tolist() == [-1, -1]


def test_missing_targets_exceed_the_default_joint_limit():
    """A deliberately incomplete log must not produce a truncated list of candidate pairs."""
    payload = decision_payload()
    lines = payload["log"].splitlines()
    sheet = next(i for i, line in enumerate(lines) if line.startswith("|showteam|p1|"))
    entries = json.loads(lines[sheet].split("|", 3)[3])
    entries[0]["moves"] = ["Thunderbolt", "Quick Attack", "Brick Break", "Fake Out"]
    entries[1]["moves"] = ["Tackle", "Quick Attack", "Bite", "Body Slam"]
    lines[sheet] = "|showteam|p1|" + json.dumps(entries)
    for i, line in enumerate(lines):
        if line.startswith("|move|p1a:"):
            lines[i] = "|move|p1a: Pikachu|Thunderbolt"
        if line.startswith("|move|p1b:"):
            lines[i] = "|move|p1b: Eevee|Tackle"
    payload["log"] = "\n".join(lines)

    # Each slot has four possible switches, four moves with three targets,
    # a forced move and a pass. Exclude shared switch destinations and double pass.
    first = (3, 4, 5, 6, 7, 10, 11, 12, 15, 16, 17, 20, 21, 22, 25, 26, 48, 0)
    second = (3, 4, 5, 6, 8, 10, 11, 13, 15, 16, 18, 20, 21, 23, 25, 26, 48, 0)
    allowed = tuple((a, b) for a, b in product(first, second) if a != b or a not in (0, 3, 4, 5, 6))
    assert len(allowed) == 319
    complete = compile_payloads([payload], max_candidates=319)
    full = complete.accepted_series[0].games[0].perspectives[0].decisions[1].evidence
    assert full.label_kind == LabelKind.PARTIAL and full.candidates == allowed
    assert full.tags == ("move_slot_or_target_unknown",)
    for result in (compile_payloads([payload]), compile_payloads([payload], max_candidates=318)):
        missing = result.accepted_series[0].games[0].perspectives[0].decisions[1].evidence
        assert missing.label_kind == LabelKind.UNKNOWN
        assert missing.candidates == () and missing.confidence == 0
        assert missing.tags == ("move_slot_or_target_unknown", "candidate_cap_or_illegal")

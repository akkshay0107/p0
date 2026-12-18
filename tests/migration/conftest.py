"""Rebuild checkpoint inputs from each player's Showdown stream."""

import json
import logging
import subprocess
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pytest
from poke_env.battle import DoubleBattle
from poke_env.teambuilder import Teambuilder

from p0.battle.actions import (
    FORCED_ACTION,
    MEGA_FORCED_ACTION,
    PASS_ACTION,
    SWITCH_START,
    ActionKind,
    SlotAction,
    encode_action,
)
from p0.battle.legality import action_mask, second_action_mask
from p0.format_config import FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import StructuredObservation
from p0.pikapro.native import NativeBattle
from p0.runtime import poke_env_patches
from p0.runtime.live_event_capture import consume_events
from p0.runtime.poke_env_battle_adapter import battle_view
from tests.integration.helpers import canonical_team_actions
from tests.migration.reference_battle import PikaproBattle

ROOT = Path(__file__).parent
PLAYERS = ("Alice", "Bob")


class Decision(NamedTuple):
    side: int
    request: dict[str, Any]
    order: str
    actions: tuple[int, int]
    observation: StructuredObservation
    mask: npt.NDArray[np.bool_]
    second_mask: npt.NDArray[np.bool_]


class Game(NamedTuple):
    teams: list[str]
    seed: bytes
    decisions: list[Decision]
    winner: int
    turns: int
    spectator: list[str]
    channels: tuple[list[str], list[str]]


def _slot_action(battle: DoubleBattle, position: int, choice: str) -> int:
    # Showdown logs switches by current party position. p0 uses original roster order.
    match choice.split():
        case ["pass"]:
            return PASS_ACTION
        case ["switch", slot]:
            member = battle.last_request["side"]["pokemon"][int(slot) - 1]
            return SWITCH_START + tuple(battle.team).index(member["ident"])
        case ["move", move, *options]:
            active = battle.active_pokemon[position]
            assert active is not None
            moves = battle.last_request["active"][position]["moves"]
            if move.isdigit():
                move = moves[int(move) - 1]["id"]
            # A locked turn can offer a placeholder absent from the moveset.
            if len(moves) == 1 and ("target" not in moves[0] or moves[0]["id"] == "struggle"):
                assert move == moves[0]["id"] and options in ([], ["mega"])
                return MEGA_FORCED_ACTION if options else FORCED_ACTION
            target = next((int(value) for value in options if value != "mega"), 0)
            return encode_action(
                SlotAction(
                    ActionKind.MOVE,
                    move_slot=tuple(active.moves).index(move),
                    target=target,
                    mega="mega" in options,
                )
            )
        case _:
            raise ValueError(choice)


def _capture(side: int, team: str, lines: list[str], orders: list[str]) -> list[Decision]:
    battle = DoubleBattle("reference", PLAYERS[side], logging.getLogger("reference"), gen=9)
    builder = ObservationBuilder(default_runtime_resources())
    decisions = []
    for line in lines:
        parts = line.split("|")
        tag = parts[1]
        if tag == "showteam":
            if parts[2] != battle.player_role:
                sheet = Teambuilder.parse_packed_team("|".join(parts[3:]))
                battle.apply_teambuilder_team(parts[2], sheet, battle.teampreview_opponent_team)
        elif tag == "request":
            request = json.loads(parts[2])
            assert request["side"]["id"] == f"p{side + 1}"
            if request.get("teamPreview"):
                battle.apply_teambuilder_team(
                    request["side"]["id"],
                    Teambuilder.parse_packed_team(team),
                    battle.teampreview_team,
                )
            battle.parse_request(request)
            if request.get("wait"):
                continue
            order = orders[len(decisions)]
            if battle.teampreview:
                selection = order.removeprefix("team ").replace(", ", "")
                actions = canonical_team_actions(tuple(int(i) - 1 for i in selection))
            else:
                first, second = order.split(", ")
                actions = _slot_action(battle, 0, first), _slot_action(battle, 1, second)
            view = battle_view(battle)
            decisions.append(
                Decision(
                    side,
                    request,
                    order,
                    actions,
                    builder.build(view),
                    action_mask(view.decision),
                    second_action_mask(view.decision, actions[0]),
                )
            )
            consume_events(battle)
        elif tag != "win":
            battle.parse_message(parts)
    assert len(decisions) == len(orders)
    return decisions


def replay_showdown(fixture: dict[str, Any]) -> list[list[list[str]]]:
    result = subprocess.run(
        ["node", str(ROOT / "showdown.cjs"), FORMAT.bo3_format],
        input=json.dumps(fixture).encode(),
        check=True,
        stdout=subprocess.PIPE,
        timeout=15,
    )
    return json.loads(result.stdout)


@pytest.fixture(scope="session")
def showdown_streams(showdown_assets):
    fixture = json.loads((ROOT / "fixtures/showdown.json").read_text())
    for record in fixture["games"]:
        record["spectator"] = True
    return replay_showdown(fixture)


@pytest.fixture(
    params=range(7),
    ids=[
        "flip-turn",
        "double-switch",
        "encore",
        "checkpoint-0",
        "checkpoint-1",
        "checkpoint-2",
        "checkpoint-3",
    ],
)
def game(request, showdown_streams) -> Game:
    result = capture_game(request.param, showdown_streams[request.param])
    with np.load(ROOT / "fixtures/decisions.npz") as frozen:
        for field, rows in decision_arrays(result).items():
            expected = frozen[f"{request.param}_{field}"]
            assert len(expected) == len(rows)
            for i, (actual, reference) in enumerate(zip(rows, expected, strict=True)):
                np.testing.assert_array_equal(
                    actual,
                    reference,
                    strict=True,
                    err_msg=f"order {i} seat {result.decisions[i].side} {field}",
                )
    return result


def decision_arrays(game: Game) -> dict[str, npt.NDArray]:
    rows = game.decisions
    return {
        **{
            name: np.stack([getattr(d.observation, name).numpy() for d in rows])
            for name in ("categorical", "numerical", "spatial_cat", "spatial_num")
        },
        "actions": np.array([d.actions for d in rows]),
        "mask": np.stack([d.mask for d in rows]),
        "second_mask": np.stack([d.second_mask for d in rows]),
        "requests": np.array(
            [json.dumps(d.request, sort_keys=True, separators=(",", ":")) for d in rows]
        ),
    }


def capture_game(index: int, streams: list[list[str]]) -> Game:
    poke_env_patches.install()
    fixture = json.loads((ROOT / "fixtures/showdown.json").read_text())
    record = fixture["games"][index]
    teams = record.get("teams", fixture["teams"])
    winner = int(record["winner"][1]) - 1
    seats = []
    p1, p2, spectator = streams
    for side, lines in enumerate((p1, p2)):
        assert f"|win|{PLAYERS[winner]}" in lines
        orders = [line[3:] for line in record["orders"] if line.startswith(f"p{side + 1} ")]
        seats.append(iter(_capture(side, teams[side], lines, orders)))
    decisions = [next(seats[int(line[1]) - 1]) for line in record["orders"]]
    seed = bytes.fromhex(record["seed"].removeprefix("sodium,").ljust(64, "0"))
    return Game(teams, seed, decisions, winner, record["turns"], spectator, (p1, p2))


@pytest.fixture(params=[PikaproBattle, NativeBattle], ids=["poke-env", "native"])
def battle_type(request):
    """Run the same protocol assertions against both player-state implementations."""
    return request.param


@pytest.fixture
def env_tracker(monkeypatch, battle_type):
    """Exercise the same collector behavior with both seat trackers."""
    monkeypatch.setattr("p0.pikapro.env.NativeBattle", battle_type)

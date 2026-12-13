"""Compare interrupted Showdown streams before any later reveal can affect a decision."""

import json

import numpy as np
import pytest

from p0.battle.legality import action_mask
from p0.pikapro.actions import RetryChoice
from tests.migration.conftest import PLAYERS, ROOT, replay_showdown
from tests.migration.helpers import GOTHITELLE

pytestmark = pytest.mark.migration

ZOROARK = (
    "Zoroark||Leftovers|Illusion|protect,darkpulse,taunt,flamethrower|Bold|32,,17,,17,|F|||50|"
)
COMMANDER = (
    "Dondozo||Leftovers|Unaware|protect,wavecrash,earthquake,orderup|Bold|32,,17,,17,|M|||50|]"
    "Tatsugiri||ChoiceScarf|Commander|muddywater,dracometeor,icywind,protect|Bold|32,,17,,17,|M|||50|"
)


def opening(battle_type, lead: str, *, retry: bool = False):
    teams = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"]
    teams[1] = lead + "]" + teams[1].split("]", lead.count("]") + 1)[-1]
    orders = ["p1 team 1234", "p2 team 1234"]
    if retry:
        orders.append("p1 move 3, switch 3")
    record = dict(seed="sodium," + "00" * 16, orders=orders, turns=1, partial=True, retry=retry)
    (streams,) = replay_showdown(dict(teams=teams, games=[record]))
    battle = battle_type(teams, bytes(32), players=PLAYERS)
    for side in range(2):
        battle.submit(side, (1, 15))
    for side, lines in enumerate(streams):
        requests = [json.loads(line[9:]) for line in lines if line.startswith("|request|")]
        assert json.loads(battle.engine.request_json(side)) == requests[1]
        # Compare visible mechanics, including HP precision, up to this request.
        tags = ("|switch|", "|-activate|", "|-boost|", "|turn|")
        assert [line for line in battle.engine.log(side) if line.startswith(tags)] == [
            line for line in lines if line.startswith(tags)
        ]
    return battle, streams


def test_commander_requires_a_pass(battle_type):
    battle, _ = opening(battle_type, COMMANDER)
    request = json.loads(battle.engine.request_json(1))
    assert request["side"]["pokemon"][1]["commanding"]
    assert len(request["active"][1]["moves"]) == 4
    assert all(not move["disabled"] for move in request["active"][1]["moves"])
    assert np.flatnonzero(action_mask(battle.view(1).decision)[1]).tolist() == [0]
    assert str(battle.submit(1, (9, 0))) == "move 1, pass"


def test_illusion_keeps_true_identity_private(battle_type):
    battle, _ = opening(battle_type, ZOROARK)
    assert battle.view(0).opponent_active_pokemon[0].species == "regidrago"
    assert battle.view(1).active_pokemon[0].species == "zoroark"


def test_shadow_tag_revises_only_the_rejected_seat(battle_type):
    battle, streams = opening(battle_type, GOTHITELLE, retry=True)
    assert action_mask(battle.view(0).decision)[1, 3]
    events = battle.view(0).spatial_events
    assert events
    other = battle.view(1).decision
    battle.submit(1, (9, 20))
    with pytest.raises(RetryChoice) as error:
        battle.submit(0, (19, 3))
    assert f"|error|{error.value}" in streams[0]
    assert battle.acting_sides() == (0,)
    assert battle.view(0).spatial_events == events
    assert battle.observation_view(1).decision == other
    with pytest.raises(ValueError, match="no pending choice"):
        battle.submit(1, (9, 20))
    requests = [json.loads(line[9:]) for line in streams[0] if line.startswith("|request|")]
    assert json.loads(battle.engine.request_json(0)) == requests[2]
    assert not action_mask(battle.view(0).decision)[1, 3]
    battle.submit(0, (19, 24))
    assert battle.engine.turn == 2


def test_locked_move_uses_first_request_slot(battle_type):
    teams = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"]
    teams[0] = teams[0].replace("DragonClaw", "Fly")
    record = dict(
        seed="sodium," + "00" * 16,
        orders=[
            "p1 team 6234",
            "p2 team 1234",
            "p1 move 2 1, move 4",
            "p2 move 1 2, move 2",
            "p1 move 1, move 4",
        ],
        turns=2,
        partial=True,
    )
    (streams,) = replay_showdown(dict(teams=teams, games=[record]))
    battle = battle_type(teams, bytes(32), players=PLAYERS)
    battle.submit(0, (31, 15))
    battle.submit(1, (1, 15))
    battle.submit(0, (15, 24))
    battle.submit(1, (11, 14))
    requests = [json.loads(line[9:]) for line in streams[0] if line.startswith("|request|")]
    assert json.loads(battle.engine.request_json(0)) == requests[-1]
    assert battle.view(0).decision.slots[0].forced_move
    assert str(battle.submit(0, (48, 24))) == "move 1, move 4"

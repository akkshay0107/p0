"""Verify the live adapter using each player's independent Showdown channel."""

import numpy as np
import pytest
from pikapro.showdown import BattleRoom, SeriesRoom, to_id

from p0.battle.legality import GAME_END_DECISION, action_mask, second_action_mask
from p0.format_config import FORMAT
from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import effect_cat_slice
from p0.pikapro.actions import to_choice
from p0.pikapro.native import NativeBattle
from p0.rl_player import RLPlayer
from tests.migration.conftest import PLAYERS, Game
from tests.migration.helpers import GOTHITELLE
from tests.migration.test_requests import opening
from tests.migration.test_seat import assert_observation

pytestmark = pytest.mark.migration


@pytest.fixture
def player():
    return RLPlayer(build_policy(ModelConfig(32, 2, 1, 64), default_runtime_resources()).eval())


def _room(player, side, team):
    room = BattleRoom(f"battle-{FORMAT.bo3_format}-2", PLAYERS[side])
    room.series = SeriesRoom(f"game-bestof3-{FORMAT.bo3_format}-1", room.username)
    room.team = team
    player.open(room)
    return room


def _feed(player, room, line):
    room.observe(line, to_id(room.username))
    return player.feed(room, [line])


def test_live_decisions_match_frozen_showdown(player, game: Game):
    reference = NativeBattle(game.teams, game.seed, players=PLAYERS)
    rooms = [_room(player, s, game.teams[s]) for s in range(2)]
    streams = [iter(lines) for lines in game.channels]
    builder = player.observation_builder
    for index, expected in enumerate(game.decisions):
        side = expected.side
        room = rooms[side]
        for line in streams[side]:
            ready = _feed(player, room, line)
            if line.startswith("|request|"):
                assert room.request is not None
                assert ready == (not room.request.get("wait", False))
                if ready:
                    break
        else:
            pytest.fail("Missing live request")
        context = f"order {index} seat {side} {expected.order}"
        seat = room.state.seat
        assert seat.request == expected.request, context
        assert_observation(builder.build(seat), expected.observation, context)
        np.testing.assert_array_equal(action_mask(seat.decision), expected.mask, strict=True)
        np.testing.assert_array_equal(
            second_action_mask(seat.decision, expected.actions[0]),
            expected.second_mask,
            strict=True,
        )
        order = reference.engine.parse_choice(side, expected.order)
        assert str(to_choice(seat, seat.request, expected.actions)) == str(order), context
        reference.submit(side, expected.actions)
        seat.consume()
    for side, room in enumerate(rooms):
        for line in streams[side]:
            _feed(player, room, line)
        assert room.ended and room.winner == PLAYERS[game.winner]
        assert room.state.seat.decision == GAME_END_DECISION
        assert_observation(
            builder.build(room.state.seat),
            builder.build(reference.view(side)),
            f"terminal seat {side}",
        )


def test_live_shadow_tag_retry(player):
    _, streams = opening(NativeBattle, GOTHITELLE, retry=True)
    room = _room(player, 0, None)
    assert sum(line.startswith("|error|[Unavailable choice]") for line in streams[0]) == 1
    requests = 0
    events = ()
    for line in streams[0]:
        ready = _feed(player, room, line)
        if line.startswith("|error|"):
            assert line.startswith("|error|[Unavailable choice]")
            assert requests == 2
        if not line.startswith("|request|"):
            continue
        assert ready
        requests += 1
        seat = room.state.seat
        if requests == 2:
            events = seat.spatial_events
            assert events and action_mask(seat.decision)[1, 3]
        if requests == 3:
            assert seat.spatial_events == events and seat.retry
            assert not action_mask(seat.decision)[1, 3]
        player.choose_move(room)
    assert requests == 3
    assert player.memory_inputs(room).history_mask.sum() == 2


def test_slow_start_is_an_announced_effect_on_both_channels(player):
    regigigas = (
        "Regigigas|||SlowStart|protect,knockoff,rockslide,earthquake|Adamant|32,32,,,,2|N|||50|"
    )
    battle, streams = opening(NativeBattle, regigigas)
    for side, lines in enumerate(streams):
        room = _room(player, side, None)
        assert "|-start|p2a: Regigigas|ability: Slow Start" in lines
        for line in lines:
            _feed(player, room, line)
        for seat in (room.state.seat, battle.view(side)):
            encoded = player.observation_builder.build(seat)
            row = encoded.categorical[6 if side == 0 else 0]
            assert row[1] == 171
            assert row[effect_cat_slice(0)][0] == 173

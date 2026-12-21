"""Track the same Pikapro game independently from each seat's visible inputs."""

import json

import numpy as np
import pytest
import torch

from p0.battle.legality import GAME_END_DECISION, legal_actions, second_action_mask
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import StructuredObservation
from p0.pikapro.actions import to_choice
from p0.pikapro.seat import Seat
from tests.migration.conftest import PLAYERS, Game
from tests.migration.reference_battle import ChannelBattle

pytestmark = pytest.mark.migration


def assert_observation(
    actual: StructuredObservation, reference: StructuredObservation, context: str
):
    for name in ("categorical", "numerical", "spatial_cat", "spatial_num"):
        torch.testing.assert_close(
            getattr(actual, name),
            getattr(reference, name),
            rtol=0,
            atol=0,
            msg=lambda message: f"{context} {name}: {message}",
        )


def test_observations_at_recorded_orders(game: Game):
    reference = ChannelBattle(game.teams, game.seed, players=PLAYERS)
    engine = reference.engine
    sheets = engine.open_team_sheets()
    seats = [
        Seat(engine.view(s), json.loads(engine.request_json(s)), sheets[1 - s]) for s in range(2)
    ]
    builder = ObservationBuilder(default_runtime_resources())
    cursor = 0
    for index, expected in enumerate(game.decisions):
        side = expected.side
        context = f"order {index} seat {side} turn {engine.turn} {expected.order}"
        assert side in reference.acting_sides(), context
        assert seats[side].decision == reference.view(side).decision, context
        assert_observation(builder.build(seats[side]), expected.observation, context)
        # Recover the IDs by enumerating the offered joint actions. A second
        # pair mapping to this order would also break the round trip.
        seat = seats[side]
        assert seat.request == expected.request, context
        order = str(engine.parse_choice(side, expected.order))
        matches = [
            (first, int(second))
            for first in legal_actions(seat.decision, 0)
            for second in np.flatnonzero(second_action_mask(seat.decision, first))
            if str(to_choice(seat, expected.request, (first, int(second)))) == order
        ]
        assert matches == [expected.actions], context
        reference.submit(side, expected.actions)
        seats[side].consume()
        if cursor == engine.event_count:
            continue
        for s, seat in enumerate(seats):
            request = None if engine.over else json.loads(engine.request_json(s))
            seat.refresh(engine.view(s), request, engine.log(s, start=cursor))
            other = reference.observation_view(s)
            assert seat.spatial_events == other.spatial_events, (context, s)
            assert seat.wait == other.wait, (context, s)
            # Frozen arrays cover acting seats. Also compare the views the fixed-width
            # collector encodes while waiting and before resetting a finished game.
            if engine.over or seat.wait:
                assert_observation(
                    builder.build(seat), builder.build(other), f"seat {s} after {context}"
                )
        cursor = engine.event_count
    assert engine.over and engine.winner == game.winner
    assert all(seat.decision == GAME_END_DECISION for seat in seats)

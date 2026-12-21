import asyncio

import pytest
import torch
from pikapro.showdown import SessionHandler

from p0.battle.events import NUM_EVENT_DETAILS, NUM_EVENT_KINDS, NUM_EVENT_POSITIONS
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import (
    CATEGORICAL_WIDTH,
    NUMERICAL_WIDTH,
    SEQUENCE_LENGTH,
    StructuredObservation,
)
from tests.integration.helpers import CapturePlayer, play_games


class _ObservationCapturePlayer(CapturePlayer):
    def __init__(self, builder, captured, errors):
        self.builder = builder
        self.captured = captured
        self.errors = errors

    def record(self, room, seat, pair, orders):
        try:
            self.captured.append((seat.teampreview, self.builder.build(seat)))
        except Exception as exc:
            self.errors.append(f"{room.id}: {exc}")


@pytest.mark.heavy
class TestObservation:
    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_observation_builder_live(
        self, showdown_server, battle_format, sample_team
    ) -> None:
        """
        Exercise observation construction against the real local Showdown protocol.

        Verifies that the ObservationBuilder succeeds on real wire state across both
        the initial Team Preview phase and mid-battle turn phases without raising exceptions,
        producing tensors that strictly adhere to the expected sequence and feature width dimensions.
        """
        captured_battles = []
        captured_errors = []
        builder = ObservationBuilder(default_runtime_resources())
        player = _ObservationCapturePlayer(builder, captured_battles, captured_errors)
        await asyncio.wait_for(
            play_games(
                showdown_server, player, SessionHandler("random"), (sample_team, sample_team)
            ),
            timeout=15.0,
        )

        # Ensure no builder exceptions occurred during any game turn
        assert not captured_errors
        assert captured_battles
        # Confirm both team-preview and active-battle states were observed
        assert any(is_teampreview for is_teampreview, _ in captured_battles)
        assert any(not is_teampreview for is_teampreview, _ in captured_battles)
        # Check fixed tensor shapes for Transformer embedding layers
        for _, obs in captured_battles:
            assert isinstance(obs, StructuredObservation)
            assert obs.categorical.shape == (SEQUENCE_LENGTH, CATEGORICAL_WIDTH)
            assert obs.numerical.shape == (SEQUENCE_LENGTH, NUMERICAL_WIDTH)

            obs.validate_overflow_contract()
            assert all(torch.isfinite(tensor).all() for tensor in obs.tensors())
            assert all(tensor.device.type == "cpu" for tensor in obs.tensors())
            vocab = builder.tokenizer.vocab
            sizes = {name: len(table) + 1 for name, table in vocab.items()}
            identity_limits = torch.tensor(
                [
                    sizes["species"],
                    sizes["abilities"],
                    sizes["items"],
                    *([sizes["types"]] * 2),
                    *([sizes["moves"]] * 4),
                    *([sizes["types"]] * 4),
                    *([sizes["categories"]] * 4),
                    sizes["status"],
                    25,
                    5,
                    4,
                    4,
                    5,
                    3,
                ]
            )
            assert torch.all(obs.categorical[:, :24] >= 0)
            assert torch.all(obs.categorical[:, :24] < identity_limits)
            effects = obs.categorical[:, 24:].reshape(SEQUENCE_LENGTH, -1, 3)
            assert torch.all((effects[..., 1:] >= 0) & (effects[..., 1:] < 5))
            namespace_limits = torch.tensor(
                [
                    1,
                    sizes["volatiles"],
                    sizes["side_conditions"],
                    sizes["fields"],
                    sizes["weathers"],
                ]
            )
            assert torch.all(effects[..., 0] >= 0)
            assert torch.all(effects[..., 0] < namespace_limits[effects[..., 2]])
            events = obs.spatial_cat
            assert torch.all(events >= 0)
            event_limits = torch.tensor(
                [
                    NUM_EVENT_KINDS,
                    NUM_EVENT_POSITIONS,
                    NUM_EVENT_POSITIONS,
                    sizes["moves"],
                    NUM_EVENT_DETAILS,
                    sizes["items"],
                    sizes["abilities"],
                    5,
                ]
            )
            assert torch.all(events[:, :8] < event_limits)
            assert torch.all(events[:, 8] < namespace_limits[events[:, 7]])

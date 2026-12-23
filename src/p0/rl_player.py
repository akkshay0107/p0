"""Checkpoint policy and memory for live Showdown best-of-three rooms."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from pikapro.showdown import BattleHandler, BattleRoom, SeriesRoom, to_id

from p0.battle.legality import action_mask
from p0.format_config import FORMAT
from p0.model.architecture_contract import HISTORY_WINDOW
from p0.model.cls_reducer import pack_history_tokens
from p0.model.config import ModelConfig
from p0.model.factory import build_policy, compile_policy
from p0.model.observation_builder import ObservationBuilder
from p0.model.policy import MemoryInputs, PolicyNet
from p0.model.resources import default_runtime_resources
from p0.model.token_store import SeriesTokenStore
from p0.pikapro.actions import to_choice
from p0.pikapro.live import LiveBattle
from p0.training.checkpoint import DEFAULT_CHECKPOINT_STORE, CheckpointStore
from p0.training.utils import default_device

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class _LiveSeriesState:
    """Track games and score for one Best-of-3 series."""

    key: str
    games_played: int = 0
    wins: int = 0
    losses: int = 0

    @property
    def complete(self) -> bool:
        return self.wins >= 2 or self.losses >= 2 or self.games_played >= 3


class RLPlayer(BattleHandler):
    """A separate history per child room and one summary store per player."""

    def __init__(self, policy: PolicyNet, *, top_p: float = 0.9):
        self.policy = policy
        self.observation_builder = ObservationBuilder(policy.resources)
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}.")

        self.top_p = top_p
        self._battle_histories: dict[BattleRoom, list[torch.Tensor]] = {}
        self.invalidate_memory_for_model_reload()

    def supports(self, format: str) -> bool:
        return format == FORMAT.bo3_format

    def open(self, room: BattleRoom) -> None:
        if room.series is None or room.series.format != FORMAT.bo3_format:
            raise ValueError("Expected a child of the configured Bo3 format")
        if room.series.state is None:
            # Room ids can change when a player changes battle privacy.
            room.series.state = _LiveSeriesState(room.series.id)
        room.state = LiveBattle(room)

    def feed(self, room: BattleRoom, lines: list[str]) -> bool:
        return room.state.feed(room, lines)

    def series_end(self, series: SeriesRoom) -> None:
        if series.state is not None:
            self._series_store.drop(series.state.key)
            series.state = None

    def invalidate_memory_for_model_reload(self) -> None:
        """Drop model-dependent tokens while preserving the current series score."""
        self._battle_histories.clear()
        self._series_store = SeriesTokenStore(self.policy.d_model)
        self._memory_model_id = id(self.policy)
        self._empty_history_tensor = torch.zeros(
            (1, 0, self.policy.d_model), device=self.policy.device
        )

    def _validate_memory_model(self) -> None:
        if (
            id(self.policy) != self._memory_model_id
            or self._empty_history_tensor.device != self.policy.device
            or self._empty_history_tensor.size(-1) != self.policy.d_model
        ):
            self.invalidate_memory_for_model_reload()

    def memory_inputs(self, room: BattleRoom) -> MemoryInputs:
        """Return the history and series memory that the battle's next decision reads."""
        self._validate_memory_model()
        history = self._battle_histories.get(room)
        values = (
            torch.stack(history[-HISTORY_WINDOW:]).unsqueeze(0)
            if history
            else self._empty_history_tensor
        )

        history_tokens, history_mask = pack_history_tokens(values)

        assert room.series is not None
        series_key = room.series.state.key
        series_tokens, series_mask = self._series_store.get_tokens(
            [series_key], device=self.policy.device
        )
        return MemoryInputs(
            series_tokens=series_tokens,
            series_mask=series_mask,
            history_tokens=history_tokens,
            history_mask=history_mask,
        )

    async def choose(self, rooms: list[BattleRoom]) -> list[str | None]:
        return [self.choose_move(room) for room in rooms]

    @torch.no_grad()
    def choose_move(self, room: BattleRoom) -> str:
        game: LiveBattle = room.state
        view = game.seat
        if view is None or view.wait or view.request is None or view.request is not room.request:
            raise ValueError("No active request for this seat")
        self._validate_memory_model()
        history = self._battle_histories.setdefault(room, [])
        if history and view.retry:
            history.pop()

        obs = self.observation_builder.build(view).unsqueeze(0).to(self.policy.device)
        mask = torch.from_numpy(action_mask(view.decision)).unsqueeze(0).to(self.policy.device)
        encoded = self.policy.encode(obs, mask)
        prepared = self.policy.prepare(encoded, self.memory_inputs(room))
        actions, _, _, history_token = self.policy.actor.sample_reduced(
            prepared.reduced, prepared.encoded, mask, top_p=self.top_p
        )
        first, second = actions[0].tolist()
        choice = to_choice(view, view.request, (first, second))
        history.append(history_token[0].float())
        view.consume()
        return str(choice)

    @torch.no_grad()
    def close(self, room: BattleRoom) -> None:
        self._validate_memory_model()
        history = self._battle_histories.pop(room, None)
        game: LiveBattle = room.state
        room.state = None
        if not room.ended or room.series is None or game is None:
            return

        state: _LiveSeriesState = room.series.state
        state.games_played += 1
        if room.winner:
            if to_id(room.winner) == to_id(room.username):
                state.wins += 1
            else:
                state.losses += 1
        if state.complete:
            self.series_end(room.series)
        elif history and game.seat is not None:
            # Keep the final exchange, which has no policy decision.
            view = game.seat
            mask = torch.from_numpy(action_mask(view.decision)).unsqueeze(0)
            encoded = self.policy.encode(
                self.observation_builder.build(view).unsqueeze(0).to(self.policy.device),
                mask.to(self.policy.device),
            )
            history.append(encoded.local_history_token[0].float())
            values = torch.stack(history).unsqueeze(0)
            values_mask = torch.ones(values.shape[:2], dtype=torch.bool, device=values.device)
            self._series_store.append(state.key, self.policy.series(values, values_mask)[0])


def load_player_policy(
    checkpoint_path: Path | None,
    allow_random_init: bool = False,
    policy_store: CheckpointStore = DEFAULT_CHECKPOINT_STORE,
) -> PolicyNet:
    """
    Load and prepare a policy network for live player inference.

    Arguments:
        checkpoint_path: Path to the model checkpoint, or None for random weights.
        allow_random_init: Whether to allow random initialization when no checkpoint is given.
        policy_store: CheckpointStore used to load checkpoint weights.

    Returns:
        Evaluated, compiled policy network ready for inference.
    """
    device = default_device()

    if checkpoint_path is None:
        if not allow_random_init:
            raise ValueError("A checkpoint is required unless random init is explicitly allowed.")

        LOGGER.warning("Starting bot with randomly initialized policy weights.")
        return build_policy(ModelConfig.baseline(), default_runtime_resources()).to(device).eval()

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    checkpoint = policy_store.read(checkpoint_path)
    policy = policy_store.load_policy(checkpoint, device)
    episode = policy_store.load_episode(checkpoint)
    LOGGER.info(
        "Loaded checkpoint from %s (episode %d)",
        checkpoint_path,
        episode,
    )
    LOGGER.info("Running inference on device: %s", device)
    policy = compile_policy(policy, enable=device.type == "cuda")
    policy.eval()
    return policy

"""Synchronous best-of-three self-play for the existing PPO collector."""

import random
import uuid
from typing import NamedTuple

import numpy as np

from p0.battle.legality import action_mask
from p0.format_config import DECISION_STEP_LIMIT
from p0.model.observation_builder import ObservationBuilder
from p0.model.structured_observation import StructuredObservation
from p0.pikapro.actions import RetryChoice
from p0.pikapro.native import NativeBattle
from p0.teams.corpus import TeamCorpus


class _Seat(NamedTuple):
    username: str


class PikaproEnv:
    agent1 = _Seat("p1")
    agent2 = _Seat("p2")

    def __init__(
        self,
        *,
        agent_team_source: TeamCorpus,
        opponent_team_source: TeamCorpus,
        observation_builder: ObservationBuilder,
        seed: int,
    ):
        self._builder = observation_builder
        self._agent_source = agent_team_source
        self._opponent_source = opponent_team_source
        self._agent_rng = random.Random(seed)
        self._opponent_rng = random.Random(seed + 1)
        # Keep battle randomness independent of team selection.
        self._battle_rng = random.Random(f"battle-{seed}")
        self._games = 0
        self._wins = [0, 0]
        self.series_id = ""
        self.retrying = (False, False)
        self.agent1_to_move = self.agent2_to_move = False

    @property
    def series_complete(self) -> bool:
        return max(self._wins) >= 2 or self._games >= 3

    def set_observation_targets(
        self, first: StructuredObservation, second: StructuredObservation
    ) -> None:
        self._builder.validate_output(first)
        self._builder.validate_output(second)
        self._targets = (first, second)

    def reset(self):
        if not self._games or self.series_complete:
            self.series_id = str(uuid.uuid4())
            self._games = 0
            self._wins = [0, 0]
            self._teams = (
                self._agent_source.sample(self._agent_rng),
                self._opponent_source.sample(self._opponent_rng),
            )
        self._games += 1
        self._steps = 0
        self.retrying = (False, False)
        seed = self._battle_rng.randbytes(16).ljust(32, b"\0")
        self.battle = NativeBattle(self._teams, seed)
        return self._observe(), {}

    def _observe(self):
        sides = self.battle.acting_sides()
        self.agent1_to_move = 0 in sides
        self.agent2_to_move = 1 in sides
        observations = {}
        for side, target in enumerate(self._targets):
            view = self.battle.observation_view(side)
            self._builder.build_into(view, target)
            observations[f"p{side + 1}"] = {
                "action_mask": action_mask(view.decision).astype(np.int64)
            }
        return observations

    def step(self, actions: dict[str, np.ndarray]):
        retry = [False, False]
        for side in self.battle.acting_sides():
            first, second = actions[f"p{side + 1}"]
            try:
                self.battle.submit(side, (int(first), int(second)))
            except RetryChoice:
                # The other seat can still submit. The collector replaces only
                # this seat's rejected history row on its next decision.
                retry[side] = True
        self.retrying = (retry[0], retry[1])
        self._steps += 1
        engine = self.battle.engine
        truncated = self._steps >= DECISION_STEP_LIMIT and not engine.over
        rewards = {"p1": 0.0, "p2": 0.0}
        if engine.over and engine.winner is not None:
            self._wins[engine.winner] += 1
            rewards["p1"] = 1.0 if engine.winner == 0 else -1.0
            rewards["p2"] = -rewards["p1"]
        return (
            self._observe(),
            rewards,
            dict.fromkeys(rewards, engine.over),
            dict.fromkeys(rewards, truncated),
            {},
        )

    def close(self) -> None:
        """Native games have no server or background client to stop."""

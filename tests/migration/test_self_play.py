"""Replay the collector's own checkpoint orders in the pinned simulator."""

import json
from pathlib import Path

import pytest
import torch

from p0.format_config import DECISION_STEP_LIMIT
from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.pikapro.actions import RetryChoice
from p0.pikapro.native import NativeBattle
from p0.training.checkpoint import CheckpointStore
from p0.training.config import PPOConfig
from p0.training.rollout import RolloutCollector
from p0.training.vector_env import ThreadVecEnv
from tests.migration.conftest import PLAYERS, Game, replay_showdown
from tests.migration.helpers import GOTHITELLE, environment
from tests.migration.reference_battle import ChannelBattle

pytestmark = pytest.mark.migration


def test_checkpoint_orders_finish_the_same_game_in_showdown(
    game: Game, tmp_path: Path, monkeypatch, battle_type
):
    torch.manual_seed(0)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    store = CheckpointStore()
    path = tmp_path / "policy.pt"
    store.save_policy(path, policy)
    loaded = store.load_policy(path, policy.device).eval()
    orders: list[str] = []
    accepted: list[list[tuple[int, int]]] = [[], []]
    battles: list[ChannelBattle | NativeBattle] = []

    class RecordedBattle(battle_type):
        def __init__(self, teams, seed):
            super().__init__(teams, game.seed)
            battles.append(self)

        def submit(self, side, actions):
            choice = super().submit(side, actions)
            if self is battles[0]:
                orders.append(f"p{side + 1} {choice}")
                accepted[side].append(actions)
            return choice

    monkeypatch.setattr("p0.pikapro.env.NativeBattle", RecordedBattle)
    vec = ThreadVecEnv([environment(game.teams)])
    try:
        vec.reset()
        collector = RolloutCollector(vec, loaded, PPOConfig(n_envs=1, rollout_steps=1))
        for _ in range(2 * DECISION_STEP_LIMIT):
            collector.collect()
            if len(collector.completed_trajectories) == 4:
                break
        first, second, next_first, next_second = collector.completed_trajectories
        for side, (before, after) in enumerate(((first, next_first), (second, next_second))):
            assert before.actions.tolist() == [list(pair) for pair in accepted[side]]
            assert before.bootstrap_value == 0 and before.dones[-1]
            assert not before.series_history
            assert len(after.series_history) == 1
            assert len(after.series_history[0]) == before.length + 1
    finally:
        vec.shutdown()

    engine = battles[0].engine
    assert engine.over
    assert orders[0].startswith("p1 team ") and orders[1].startswith("p2 team ")
    record = dict(seed="sodium," + game.seed[:16].hex(), orders=orders, turns=engine.turn)
    (streams,) = replay_showdown({"teams": game.teams, "games": [record]})
    outcome = "|tie" if engine.winner is None else f"|win|{PLAYERS[engine.winner]}"
    for side, lines in enumerate(streams):
        assert outcome in lines
        requests = [json.loads(line[9:]) for line in lines if line.startswith("|request|")]
        assert sum(not r.get("wait") for r in requests) == len(accepted[side])
    assert any(
        '"forceSwitch"' in line
        for lines in streams
        for line in lines
        if line.startswith("|request|")
    )


@pytest.mark.usefixtures("env_tracker")
@pytest.mark.parametrize("game", [0], indirect=True)
@pytest.mark.parametrize("cap", [2, 3])
def test_only_accepted_orders_survive_a_retry_at_the_cap(game: Game, monkeypatch, battle_type, cap):
    accepted: list[list[tuple[int, int]]] = [[], []]
    rejected = []
    submit = battle_type.submit

    def record(battle, side, pair):
        try:
            result = submit(battle, side, pair)
        except RetryChoice:
            rejected.append((side, pair))
            raise
        accepted[side].append(pair)
        return result

    monkeypatch.setattr(battle_type, "submit", record)
    trapped = [game.teams[0], GOTHITELLE + "]" + game.teams[1].split("]", 1)[1]]
    vec = ThreadVecEnv([environment(trapped)])
    torch.manual_seed(0)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources()).eval()
    # Cap on a blind switch rejection or after its correction. The second seat
    # has already chosen, so its dummy action must never reach the simulator.
    script = iter([[[1, 15], [1, 15]], [[19, 3], [9, 20]], [[19, 24], [0, 0]]])
    act = policy.act

    def scripted(prepared, masks):
        return act(prepared, masks)._replace(actions=torch.tensor(next(script)))

    monkeypatch.setattr(policy, "act", scripted)
    monkeypatch.setattr("p0.pikapro.env.DECISION_STEP_LIMIT", cap)
    try:
        vec.reset()
        collector = RolloutCollector(vec, policy, PPOConfig(n_envs=1, rollout_steps=cap))
        collector.collect()
        first, second = collector.completed_trajectories
        assert rejected == [(0, (19, 3))]
        for side, trajectory in enumerate((first, second)):
            assert trajectory.actions.tolist() == [list(pair) for pair in accepted[side]]
        if cap == 3:
            assert first.actions.tolist() == [[1, 15], [19, 24]]
            assert not first.action_masks[-1, 1, 3]
        else:
            assert first.actions.tolist() == [[1, 15]]
        assert second.actions.tolist() == [[1, 15], [9, 20]]
        for trajectory in (first, second):
            assert not trajectory.dones.any() and not trajectory.rewards.any()
            assert trajectory.bootstrap_value != 0
    finally:
        vec.shutdown()

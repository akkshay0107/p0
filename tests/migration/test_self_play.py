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
from p0.training.ppo import _replay_inputs
from p0.training.rollout import RolloutCollector
from p0.training.trainer import _rollout_metrics
from p0.training.trajectory import prepare_trajectory_batches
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
            collector.step([0])
            if len(collector.fragments) == 4:
                break
        first, second, next_first, next_second = collector.fragments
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
        for _ in range(cap):
            collector.step([0])
        first, second = collector.fragments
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
        assert first.bootstrap_value is not None and first.bootstrap_value != 0
        if cap == 3:
            assert second.bootstrap_value is not None and second.bootstrap_value != 0
        else:
            assert second.bootstrap_value is None
            with pytest.raises(RuntimeError, match="cap during a wait"):
                prepare_trajectory_batches(
                    [first, second], policy.device, gamma=0.99, gae_lambda=0.95
                )
    finally:
        vec.shutdown()


@pytest.mark.usefixtures("env_tracker")
@pytest.mark.parametrize("game", [0], indirect=True)
def test_windows_train_only_new_orders_and_reproduce_both_players(game, monkeypatch, battle_type):
    """Two workers cross different game boundaries under changing weights."""
    torch.manual_seed(1)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources()).eval()
    accepted = {}
    submit = battle_type.submit

    def record(battle, side, pair):
        result = submit(battle, side, pair)
        accepted.setdefault((battle, side), []).append(pair)
        return result

    monkeypatch.setattr(battle_type, "submit", record)
    envs = [environment(game.teams, seed) for seed in (1, 9)]
    vec = ThreadVecEnv(envs)
    collector = RolloutCollector(vec, policy, PPOConfig(n_envs=2, rollout_steps=3))
    try:
        vec.reset()
        started = [env.series_id for env in envs]
        prior_bootstraps = {}
        saw_context = saw_prior_game = False
        for cycle in range(6):
            accepted.clear()
            final = cycle == 5
            batch = collector.collect_window(finish_series=final)
            expected = sorted(tuple(orders) for orders in accepted.values())
            actual = sorted(tuple(map(tuple, f.actions.tolist())) for f in batch)
            assert actual == expected
            metrics = _rollout_metrics(batch, collector.game_lengths)
            assert metrics["acting_decisions"] == sum(map(len, expected))
            if cycle == 0:
                assert metrics["games_finished"] == 0
                assert "timeout_or_truncation_rate" not in metrics
            with torch.no_grad():
                prepared, masks = _replay_inputs(policy, batch)
                out = policy.evaluate(prepared, masks, torch.cat([f.actions for f in batch]))
                torch.testing.assert_close(out.log_probs, torch.cat([f.log_probs for f in batch]))
                torch.testing.assert_close(out.value, torch.cat([f.values for f in batch]))
                for f in collector.fragments:
                    saw_context |= f.action_masks.size(0) > f.length
                    saw_prior_game |= bool(f.series_history)
                    if f.window_cut:
                        assert not f.dones.any() and not f.rewards.any()
                    else:
                        assert f.dones[-1] and f.bootstrap_value == 0
                if cycle == 0:
                    # No parameter change yet. The next real decisions must have exactly
                    # the values used to bootstrap both seats on the first cut.
                    prior_bootstraps = {
                        i: f.bootstrap_value for i, f in enumerate(collector.fragments)
                    }
                elif cycle == 1:
                    assert len(prior_bootstraps) == 4
                    for i, f in enumerate(collector.fragments):
                        assert f.values[0].item() == pytest.approx(prior_bootstraps[i])
                if cycle >= 1:
                    for parameter in policy.local_mixer.parameters():
                        parameter.add_(torch.randn_like(parameter) * 0.01)
                    collector.refresh_memory()
        assert saw_context and saw_prior_game
        assert all(env.series_id != before for env, before in zip(envs, started, strict=True))
        assert not any(f.window_cut for f in collector.fragments)
    finally:
        vec.shutdown()

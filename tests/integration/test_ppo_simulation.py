from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest
import torch

from p0.battle.actions import PASS_ACTION
from p0.format_config import FORMAT
from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.runtime.env import SimEnv
from p0.teams.corpus import TeamCorpus
from p0.teams.corpus_build import write_corpus_manifest
from p0.training.checkpoint import CheckpointStore
from p0.training.config import PPOConfig
from p0.training.rollout import RolloutCollector
from p0.training.trajectory import CollectedTrajectory
from p0.training.vector_env import ThreadVecEnv
from tests.team_fixtures import default_test_corpus


@pytest.mark.heavy
class TestPpoSimulation:
    @pytest.mark.integration
    def test_two_simulated_bo3_series_run_concurrently(self, showdown_server, model_policy) -> None:
        """Run two real local PPO simulations concurrently through ThreadVecEnv."""
        server_port = urlparse(showdown_server.websocket_url).port
        if server_port is None:
            raise ValueError("The integration server configuration has no websocket port")

        agent_sources = [default_test_corpus() for _ in range(2)]
        opponent_sources = [default_test_corpus() for _ in range(2)]
        envs: list[SimEnv] = []
        vector_env: ThreadVecEnv | None = None
        completed_series: set[int] = set()
        completed_series_ids: set[str] = set()

        try:
            for index, (agent_source, opponent_source) in enumerate(
                zip(agent_sources, opponent_sources, strict=True)
            ):
                envs.append(
                    SimEnv(
                        agent_name=f"PPOAgent{index}",
                        opponent_name=f"PPOOpponent{index}",
                        server_port=server_port,
                        agent_team_source=agent_source,
                        opponent_team_source=opponent_source,
                        observation_builder=ObservationBuilder(model_policy.resources),
                        agent_seed=index * 2,
                        opponent_seed=index * 2 + 1,
                    )
                )

            vector_env = ThreadVecEnv(envs)
            vector_env.reset()
            collector = RolloutCollector(
                vector_env,
                model_policy,
                PPOConfig(n_envs=2, rollout_steps=1),
            )

            uneven_game = False
            previous_games: dict[int, tuple[str, tuple[CollectedTrajectory, ...]]] = {}
            final_entry_checks = 0
            for _ in range(1_200):
                completed_before = len(collector.completed_trajectories)
                collector.collect()
                infos = vector_env.last_infos
                finished_games = vector_env.last_finished
                if infos is None or finished_games is None:
                    raise AssertionError("ThreadVecEnv did not publish battle metadata")
                # Games finishing in one step are completed in environment order,
                # seat 1 then seat 2.
                new_trajectories = collector.completed_trajectories[completed_before:]
                finished = [
                    (index, game) for index, game in enumerate(finished_games) if game is not None
                ]
                for (index, game), seats in zip(
                    finished,
                    zip(new_trajectories[::2], new_trajectories[1::2], strict=True),
                    strict=True,
                ):
                    previous = previous_games.get(index)
                    if previous is not None and previous[0] == game.series_id:
                        for prior, current in zip(previous[1], seats, strict=True):
                            # A finished game adds its final board after the recorded
                            # decisions; a truncated game adds nothing.
                            final_entries = int(prior.dones[-1].item())
                            assert current.series_history[-1].size(0) == (
                                prior.length + final_entries
                            )
                            final_entry_checks += final_entries
                    previous_games[index] = (game.series_id, seats)
                    if game.series_complete:
                        # The reset started a new series, which the info describes.
                        assert infos[index]["series_id"] != game.series_id
                        completed_series.add(index)
                        completed_series_ids.add(game.series_id)
                # Each game appends seat 1 then seat 2. Opponent-only replacements give
                # the seats different decision counts, which game completion must accept;
                # keep playing until at least one such game has finished.
                trajectories = collector.completed_trajectories
                uneven_game = any(
                    first.length != second.length
                    for first, second in zip(trajectories[::2], trajectories[1::2], strict=True)
                )
                if completed_series == {0, 1} and uneven_game:
                    break

            assert completed_series == {0, 1}
            assert uneven_game
            assert final_entry_checks > 0
            trajectories = collector.completed_trajectories
            assert len(trajectories) >= 8
            for trajectory in trajectories:
                # A waiting seat's double-pass step is not a decision and is never recorded.
                pass_only = trajectory.action_masks[..., PASS_ACTION] & (
                    trajectory.action_masks.sum(-1) == 1
                )
                assert not pass_only.all(dim=-1).any()
                assert not trajectory.rewards[:-1].any()
        finally:
            if vector_env is not None:
                vector_env.shutdown()


@pytest.mark.integration
def test_showdown_retry_and_capped_game_preserve_both_seats(showdown_server, monkeypatch):
    """A hidden trap changes only the rejected seat. A cap must not score a forfeit."""
    port = urlparse(showdown_server.websocket_url).port
    assert port is not None
    first, second = json.loads(
        (Path(__file__).parents[1] / "migration/fixtures/showdown.json").read_text()
    )["teams"]
    gengar = (
        "Gengar||Gengarite|CursedBody|protect,shadowball,sludgebomb,taunt|Timid|32,,,32,,2|F|||50|"
    )
    second = gengar + "]" + second.split("]", 1)[1]
    env = SimEnv(
        agent_name="RetryAgent",
        opponent_name="RetryOpponent",
        server_port=port,
        agent_team_source=TeamCorpus(FORMAT.battle_format, ((first,),)),
        opponent_team_source=TeamCorpus(FORMAT.battle_format, ((second,),)),
        observation_builder=ObservationBuilder(default_runtime_resources()),
    )
    vector = ThreadVecEnv([env])
    try:
        _, _, (preview,) = vector.reset()
        assert preview["to_move"] == (True, True)
        assert env.agent1.room.ots_open and env.agent2.room.ots_open
        a, b = env.agent1.username, env.agent2.username
        masks, other, *_, infos, _ = vector.step([{a: np.array([1, 15]), b: np.array([1, 15])}])
        assert infos[0]["to_move"] == (True, True)
        assert masks[0, 1, 3]
        # All four protect while Gengar Mega Evolves and gains Shadow Tag.
        masks, other, *_, infos, _ = vector.step([{a: np.array([19, 24]), b: np.array([29, 14])}])
        assert env.agent1.room.turn == 2
        assert any(line.startswith("|-mega|") for line in env.agent1.room.lines)
        assert masks[0, 1, 3]
        events = env.agent1.seat.spatial_events
        assert events
        opponent = vector.obs2_buffers.clone()
        masks, held, *_, infos, _ = vector.step([{a: np.array([19, 3]), b: np.array([9, 14])}])
        assert env.agent1.room.unavailable == 1
        assert env.agent1.seat.spatial_events == events
        assert infos[0]["to_move"] == infos[0]["retry"] == (True, False)
        assert not masks[0, 1, 3]
        np.testing.assert_array_equal(held, other, strict=True)
        for actual, expected in zip(vector.obs2_buffers.tensors(), opponent.tensors(), strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        monkeypatch.setattr("p0.runtime.env.DECISION_STEP_LIMIT", 4)
        previous = env.agent1.room
        _, _, r1, r2, status, infos, (capped,) = vector.step([{a: np.array([19, 24])}])
        assert previous.turn == 3 and previous.ended
        assert r1[0] == r2[0] == 0 and status[0] == 2
        assert capped is not None and capped.done_status == 2
        assert capped.series_id == preview["series_id"] == infos[0]["series_id"]
        assert env.series_scores == [0, 0]
        assert env.agent1.room is not previous and env.agent1.seat.teampreview
        assert infos[0]["retry"] == (False, False)
        assert env.agent1.room.team == first and env.agent2.room.team == second
    finally:
        vector.shutdown()


@pytest.mark.integration
@pytest.mark.heavy
def test_default_cli_trains_and_resumes_with_managed_showdown(tmp_path: Path, showdown_assets):
    store = CheckpointStore()
    initial = tmp_path / "initial.pt"
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    store.save_policy(initial, policy, metadata={"gamma": 0.99})
    corpus = default_test_corpus()
    write_corpus_manifest(corpus, tmp_path / "all")
    reduced = json.loads(
        (Path(__file__).parents[1] / "migration/fixtures/showdown.json").read_text()
    )["teams"][0]
    assert reduced != corpus.teams[0][0]
    write_corpus_manifest(TeamCorpus(corpus.format_id, ((reduced,),)), tmp_path / "reduced")

    output = tmp_path / "run"
    config = tmp_path / "train.yaml"
    script = """
import sys
from dataclasses import replace
from pathlib import Path

sys.modules["poke_env"] = None
from p0 import paths
paths.DEFAULT_PATHS = replace(paths.DEFAULT_PATHS, teams_root=Path.cwd())
from p0.cli.train import main

assert main(sys.argv[1:]) == 0
assert "p0.runtime.env" in sys.modules
"""
    checkpoint = output / "ppo_checkpoint.pt"
    for count, source, options in (
        (10, f"initial_policy_checkpoint: {initial}", []),
        (11, f"resume_checkpoint: {checkpoint}", ["--reduced"]),
    ):
        config.write_text(f"""enable_optim: false
ppo:
  {source}
  output_dir: {output}
  num_episodes: {count}
  n_envs: 1
  rollout_steps: 64
""")
        subprocess.run(
            [sys.executable, "-c", script, "--config", str(config), *options],
            cwd=tmp_path,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            check=True,
        )
        trained = store.read(checkpoint)
        assert store.load_episode(trained) == count
        rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
        assert [row["step"] for row in rows] == list(range(1, count + 1))
        assert all(row["optimizer_updates"] > 0 for row in rows)
        states = trained.artifact["training_state"]["optimizer_state_dict"]["state"]
        assert max(int(state["step"]) for state in states.values()) == sum(
            row["optimizer_updates"] for row in rows
        )


@pytest.mark.integration
def test_showdown_scores_announced_results_once_per_game(forced_result_server, monkeypatch):
    port = urlparse(forced_result_server.websocket_url).port
    assert port is not None
    first, second = "TrainAgent_0", "BestAgent_0"
    env = SimEnv(
        agent_name=first,
        opponent_name=second,
        server_port=port,
        agent_team_source=default_test_corpus(),
        opponent_team_source=default_test_corpus(),
        observation_builder=ObservationBuilder(default_runtime_resources()),
    )
    vector = ThreadVecEnv([env])
    try:
        vector.reset()
        series = env.series_id
        for command, reward, score in (
            (f"/forcewin {first}", 1, [1, 0]),
            ("/forcetie", 0, [1, 0]),
            (f"/forcewin {second}", -1, [1, 1]),
        ):
            assert env.series_id == series
            env.step({name: np.array([1, 15]) for name in (first, second)})
            assert env.agent1.room.turn == 1

            def finish(_actions):
                env.agent1.client.send_room(env.agent1.room.id, command)
                env.agent1.release()

            with monkeypatch.context() as patch:
                patch.setattr(env.agent1, "submit", finish)
                patch.setattr(env.agent2, "submit", lambda _: env.agent2.release())
                _, rewards, done, capped, _ = env.step({})
            assert rewards == {first: reward, second: -reward}
            assert all(done.values()) and not any(capped.values())
            with pytest.raises(RuntimeError, match="Reset Showdown"):
                env.step({})
            assert env.series_scores == score
            assert env.series_complete == (score == [1, 1])
            env.reset()
        assert env.series_id != series and env.series_scores == [0, 0]
    finally:
        vector.shutdown()

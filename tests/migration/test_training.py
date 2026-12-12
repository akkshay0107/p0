"""Exercise native collection, optimization and resumption without a server."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.pikapro.battle import PikaproBattle
from p0.teams.corpus import TeamCorpus
from p0.teams.corpus_build import write_corpus_manifest
from p0.training.checkpoint import CheckpointStore
from p0.training.config import PPOConfig
from p0.training.ppo_runner import run_training
from tests.migration.conftest import ROOT
from tests.team_fixtures import default_test_corpus

pytestmark = pytest.mark.migration


def test_native_training_resumes_without_showdown(tmp_path: Path, monkeypatch):
    def unexpected_server(*args, **kwargs):
        pytest.fail("native training tried to start Showdown")

    monkeypatch.setattr("p0.training.ppo_runner.start_showdown_servers", unexpected_server)
    all_pool = default_test_corpus()
    opponent = all_pool.teams[0][0]
    reduced = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"][0]
    assert reduced != opponent
    write_corpus_manifest(all_pool, tmp_path / "all")
    write_corpus_manifest(TeamCorpus(all_pool.format_id, ((reduced,),)), tmp_path / "reduced")

    sampled = []

    def record_teams(teams, seed):
        sampled.append(tuple(teams))
        return PikaproBattle(teams, seed)

    monkeypatch.setattr("p0.pikapro.env.PikaproBattle", record_teams)
    store = CheckpointStore()
    initial = tmp_path / "initial.pt"
    torch.manual_seed(0)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    store.save_policy(initial, policy, metadata={"gamma": 0.99})
    config = PPOConfig(
        output_dir=tmp_path / "run",
        initial_policy_checkpoint=initial,
        n_envs=2,
        rollout_steps=24,
        num_episodes=3,
        ramp_up_phase=0.34,
        ppo_epochs=1,
        enable_optim=False,
    )
    metrics = config.output_dir / "metrics.jsonl"
    run_training(config, pikapro=True, teams_root=tmp_path, cancel_requested=metrics.exists)
    assert set(sampled) == {(opponent, opponent)}
    sampled.clear()
    first = store.read(config.checkpoint_path)
    assert store.load_episode(first) == 1
    resumed = replace(
        config, initial_policy_checkpoint=None, resume_checkpoint=config.checkpoint_path
    )
    run_training(resumed, pikapro=True, reduced=True, teams_root=tmp_path)
    assert set(sampled) == {(reduced, opponent)}
    final = store.read(config.checkpoint_path)
    assert store.load_episode(final) == 3
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3]
    for row in rows:
        assert row["trajectory_count"] >= 2 and row["optimizer_updates"] > 0
        assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
    assert any(
        not torch.equal(t, final.artifact["model_state_dict"][name])
        for name, t in first.artifact["model_state_dict"].items()
    )
    for checkpoint in (first, final):
        states = checkpoint.artifact["training_state"]["optimizer_state_dict"]["state"]
        assert max(int(s["step"]) for s in states.values()) == sum(
            r["optimizer_updates"] for r in rows[: store.load_episode(checkpoint)]
        )

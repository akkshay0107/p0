"""Exercise native collection, optimization and resumption without a server."""

import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.teams.corpus import TeamCorpus
from p0.teams.corpus_build import write_corpus_manifest
from p0.training.checkpoint import CheckpointStore
from p0.training.config import PPOConfig
from p0.training.ppo_runner import run_training
from tests.migration.conftest import ROOT
from tests.team_fixtures import default_test_corpus

pytestmark = pytest.mark.migration


@pytest.fixture
def initial(tmp_path: Path):
    store = CheckpointStore()
    initial = tmp_path / "initial.pt"
    torch.manual_seed(0)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    store.save_policy(initial, policy, metadata={"gamma": 0.99})
    return initial


def test_native_training_resumes_without_showdown(
    tmp_path: Path, monkeypatch, battle_type, initial
):
    def unexpected_server(*args, **kwargs):
        pytest.fail("native training tried to start Showdown")

    monkeypatch.setattr("p0.runtime.showdown.start_showdown_servers", unexpected_server)
    all_pool = default_test_corpus()
    opponent = all_pool.teams[0][0]
    reduced = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"][0]
    assert reduced != opponent
    write_corpus_manifest(all_pool, tmp_path / "all")
    write_corpus_manifest(TeamCorpus(all_pool.format_id, ((reduced,),)), tmp_path / "reduced")

    sampled = []

    def record_teams(teams, seed):
        sampled.append(tuple(teams))
        return battle_type(teams, seed)

    monkeypatch.setattr("p0.pikapro.env.NativeBattle", record_teams)
    store = CheckpointStore()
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


def test_pikapro_cli_trains_with_poke_env_blocked(tmp_path: Path, initial: Path):
    # The migration suite itself uses poke-env as a reference. Start a fresh
    # interpreter so those imports cannot conceal a training dependency.
    write_corpus_manifest(default_test_corpus(), tmp_path / "all")
    output = tmp_path / "run"
    config = tmp_path / "train.yaml"
    config.write_text(
        f"""enable_optim: false
ppo:
  initial_policy_checkpoint: {initial}
  output_dir: {output}
  num_episodes: 10
  n_envs: 1
  rollout_steps: 24
"""
    )
    script = """
import sys
from dataclasses import replace
from pathlib import Path

sys.modules["poke_env"] = None
from p0 import paths
paths.DEFAULT_PATHS = replace(paths.DEFAULT_PATHS, teams_root=Path.cwd())
from p0.cli.train import main
result = main(["--pikapro", "--config", sys.argv[1]])
assert result == 0
assert "p0.pikapro.native" in sys.modules
assert "p0.pikapro.battle" not in sys.modules
assert "tests.migration.reference_battle" not in sys.modules
assert "p0.runtime.showdown" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script, str(config)],
        cwd=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
    store = CheckpointStore()
    trained = store.read(output / "ppo_checkpoint.pt")
    assert store.load_episode(trained) == 10
    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == list(range(1, 11))
    assert all(row["optimizer_updates"] > 0 for row in rows)

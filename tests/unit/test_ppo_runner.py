"""A PPO resume must continue the experiment that wrote its checkpoint."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.teams.corpus_build import write_corpus_manifest
from p0.training.checkpoint import CheckpointStore
from p0.training.config import PPOConfig
from p0.training.ppo_runner import run_training
from tests.team_fixtures import default_test_corpus


@pytest.mark.parametrize(
    ("saved", "setting"),
    [
        ({"backend": "pikapro", "reduced_teams": False}, "backend"),
        ({"backend": "showdown", "reduced_teams": True}, "reduced_teams"),
        ({}, "backend"),
    ],
)
def test_resume_rejects_a_changed_or_unrecorded_experiment(tmp_path: Path, saved, setting):
    for pool in ("all", "reduced"):
        write_corpus_manifest(default_test_corpus(), tmp_path / pool)
    config = PPOConfig(output_dir=tmp_path / "run", num_episodes=20, enable_optim=False)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    CheckpointStore().save_training(
        config.checkpoint_path,
        20,
        policy,
        trainer_kind="ppo",
        optimizer=torch.optim.AdamW(policy.parameters()),
        scaler=torch.amp.GradScaler("cpu", enabled=False),
        metadata={"gamma": 0.99, **saved},
    )
    before = config.checkpoint_path.read_bytes()

    with pytest.raises(ValueError, match=rf"ppo\.{setting}="):
        run_training(config, resume=True, teams_root=tmp_path)
    if saved:
        # Restoring the recorded setting clears the check. The missing optimizer
        # groups of this stand-in checkpoint then stop the resume.
        with pytest.raises(ValueError, match="Invalid training state"):
            run_training(replace(config, **saved), resume=True, teams_root=tmp_path)

    assert config.checkpoint_path.read_bytes() == before
    assert not (config.output_dir / "metrics.jsonl").exists()

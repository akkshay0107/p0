"""The p0 command surface and the choices it passes to each workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from p0.cli.main import main


def write_config(tmp_path: Path) -> str:
    path = tmp_path / "config.yaml"
    path.write_text("ppo:\n  backend: pikapro\n  reduced_teams: true\nbc:\n  epochs: 3\n")
    return str(path)


@pytest.mark.parametrize("resume", [False, True])
def test_training_takes_the_experiment_from_the_config(tmp_path, monkeypatch, capsys, resume):
    calls = []

    def record(config, **options):
        calls.append((config, options["resume"]))
        return {}

    monkeypatch.setattr("p0.training.ppo_runner.run_training", record)
    monkeypatch.setattr("p0.training.bc_runner.train_bc", record)
    options = ["--config", write_config(tmp_path), *(["--resume"] if resume else [])]
    assert main(["train", "ppo", *options]) == main(["train", "bc", *options]) == 0
    (ppo, ppo_resume), (bc, bc_resume) = calls
    assert (ppo.backend, ppo.reduced_teams, bc.epochs) == ("pikapro", True, 3)
    assert ppo_resume is bc_resume is resume


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["train"],
        ["eval"],
        ["train", "ppo", "--pikapro"],
        ["teams", "build", "other"],
        ["play"],
        ["play", "policy.pt", "--team", "team.txt", "--pool", "all"],
    ],
)
def test_incomplete_or_unknown_commands_are_usage_errors(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        main(arguments)
    assert error.value.code == 2
    assert "usage: p0" in capsys.readouterr().err


def test_play_reports_a_missing_pool_without_connecting(tmp_path, monkeypatch, capsys):
    from dataclasses import replace

    from p0.cli import play

    monkeypatch.setattr(play, "DEFAULT_PATHS", replace(play.DEFAULT_PATHS, teams_root=tmp_path))
    monkeypatch.setattr(play, "run_bot", lambda *_, **__: pytest.fail("tried to connect"))
    config = write_config(tmp_path)
    assert main(["play", "policy.pt", "--pool", "reduced", "--config", config]) == 1
    assert "`p0 teams build reduced`" in capsys.readouterr().err

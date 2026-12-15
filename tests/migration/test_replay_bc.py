"""Compile linked Showdown spectator logs and consume the resulting splits through BC."""

import gzip
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from p0.cli import bc, replays
from p0.format_config import FORMAT
from p0.replays.compile import compile_payloads
from p0.replays.dataset import LazyReplayDataset, load_split_manifest
from p0.replays.scrape import ReplayFetcher, ScrapeConfig
from p0.teams.corpus_build import write_corpus_manifest
from p0.teams.spread_usage import SpreadTable
from p0.training.checkpoint import CheckpointStore
from tests.migration.conftest import ROOT
from tests.team_fixtures import default_test_corpus

pytestmark = pytest.mark.migration
SERIES = ROOT.parent / "fixtures/replays/series"


def test_unsupported_event_rejects_the_whole_linked_series():
    games = [json.loads(path.read_bytes()) for path in sorted(SERIES.glob("*-local-0-*.json"))]
    assert len(games) == 2
    games[1]["log"] = games[1]["log"].replace("|turn|2", "|-unknownmove|p2a: Zoroark\n|turn|2")
    result = compile_payloads(games)
    assert not result.accepted_series
    assert result.metrics.counters["rejected_games"] == 2
    assert list(result.rejection_counters.values()) == [
        {"rejected_reconstruction_UNSUPPORTED_EVENT": 1}
    ]


@pytest.fixture
def catalog(tmp_path: Path):
    cache = tmp_path / "cache"
    raw = cache / FORMAT.bo3_format / "raw"
    raw.mkdir(parents=True)
    for path in SERIES.glob("*.json"):
        (raw / (path.name + ".gz")).write_bytes(gzip.compress(path.read_bytes(), mtime=0))
    fetcher = ReplayFetcher(ScrapeConfig(format_id=FORMAT.bo3_format, cache_dir=cache))
    assert len(fetcher.acquire([])) == 8
    return cache


def test_shards_match_frozen_p0(tmp_path, catalog, capsys, monkeypatch):
    # Keep the same fallback spread input even on machines with usage exports.
    monkeypatch.setattr(
        "p0.replays.reconstruction.projection.load_spread_table_file",
        lambda: SpreadTable({}, FORMAT.battle_format),
    )
    replays.main(
        [
            "build-shards",
            "--cache-dir",
            str(catalog),
            "--output-dir",
            str(tmp_path / "datasets"),
            "--force-reconstruct",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["source_games"] == report["accepted_games"] == 8
    assert report["rejected_games"] == 0
    manifest = Path(report["manifest_path"])
    splits = load_split_manifest(manifest.with_name("splits.json"))
    dataset = LazyReplayDataset(manifest, split_manifest=splits)
    assert splits.dataset_id == report["dataset_id"]
    assert len(dataset.manifest.shards) == len(splits.assignments) == 3
    with np.load(ROOT / "fixtures/replay.npz") as reference:
        seen = set()
        for entry in dataset.manifest.shards:
            rows = torch.load(manifest.parent / entry.filename, weights_only=True)
            for field, values in rows["tensors"].items():
                key = f"{entry.replay_ids[0]}_{field}"
                np.testing.assert_array_equal(
                    values.numpy(), reference[key], strict=True, err_msg=key
                )
                seen.add(key)
        assert seen == set(reference.files)
    for i, (split, count) in enumerate([("test", 2), ("train", 3), ("validation", 3)]):
        chunks = list(dataset.for_split(split))
        assert len(chunks) == 2 * count
        assert {json.loads(row.series_id)[1] for row in chunks} == {f"local-{i}"}
        assert {(row.game_number, row.canonical_player, row.is_series_end) for row in chunks} == {
            (number, player, number == count) for number in range(1, count + 1) for player in (0, 1)
        }


def test_bc_cli_trains_and_loads_on_separate_series(tmp_path, catalog, capsys, monkeypatch):
    from p0.model.config import ModelConfig

    monkeypatch.setattr(ModelConfig, "baseline", staticmethod(lambda: ModelConfig(32, 4, 1, 64)))
    root = tmp_path / "datasets"
    replays.main(["build-shards", "--cache-dir", str(catalog), "--output-dir", str(root)])
    report = json.loads(capsys.readouterr().out)
    config = tmp_path / "bc.yaml"
    config.write_text(
        f"enable_optim: false\nbc:\n  dataset_dir: {root}\n  output_dir: {tmp_path / 'bc'}\n  batch_decisions: 32\n"
    )
    args = ["--config", str(config), "--device", "cpu"]
    bc.main(["train", *args])
    trained = json.loads(capsys.readouterr().out)
    assert trained["completed_epoch"] == 1 and trained["final_training"]["updates"] > 0
    best = trained["best_policy_checkpoint"]
    store = CheckpointStore()
    assert store.load_episode(Path(trained["latest_training_checkpoint"])) == 1
    assert store.load_metadata(Path(best))["dataset_id"] == report["dataset_id"]
    bc.main(["evaluate", *args, "--checkpoint", best, "--split", "test"])
    evaluated = json.loads(capsys.readouterr().out)
    assert evaluated["dataset_id"] == trained["dataset_id"] == report["dataset_id"]
    for metrics, counts in [
        (trained["initial_training"], (59, 16, 43)),
        (trained["final_validation"], (65, 13, 50)),
        (evaluated["metrics"], (31, 7, 24)),
    ]:
        assert (metrics["decisions"], metrics["exact_count"], metrics["partial_count"]) == counts
        assert metrics["non_finite_values"] == 0
        assert all(math.isfinite(v) for v in metrics.values())


def test_replay_to_native_ppo_without_poke_env(tmp_path, catalog):
    """A fresh interpreter must build, train, resume and transfer the BC policy."""
    write_corpus_manifest(default_test_corpus(), tmp_path / "all")
    config = tmp_path / "training.yaml"
    config.write_text(
        f"""enable_optim: false
bc:
  dataset_dir: {tmp_path / "datasets"}
  output_dir: {tmp_path / "bc"}
  batch_decisions: 32
ppo:
  initial_policy_checkpoint: {tmp_path / "bc/bc_best_policy.pt"}
  output_dir: {tmp_path / "ppo"}
  num_episodes: 10
  n_envs: 1
  rollout_steps: 24
"""
    )
    resume = tmp_path / "resume.yaml"
    resume.write_text(
        f"""enable_optim: false
bc:
  dataset_dir: {tmp_path / "datasets"}
  output_dir: {tmp_path / "bc"}
  batch_decisions: 32
  epochs: 2
  resume_checkpoint: {tmp_path / "bc/bc_latest_training.pt"}
"""
    )
    script = """
import sys
from dataclasses import replace
from pathlib import Path

sys.modules["poke_env"] = None
from p0 import paths
paths.DEFAULT_PATHS = replace(paths.DEFAULT_PATHS, teams_root=Path.cwd())
from p0.cli import bc, replays, train
from p0.model.config import ModelConfig
ModelConfig.baseline = staticmethod(lambda: ModelConfig(32, 4, 1, 64))

replays.main(["build-shards", "--force-reconstruct", "--cache-dir", sys.argv[1],
              "--output-dir", str(Path.cwd() / "datasets")])
assert "p0.pikapro.seat" in sys.modules
for config in sys.argv[2:]:
    bc.main(["train", "--config", config, "--device", "cpu"])
assert train.main(["--pikapro", "--config", sys.argv[2]]) == 0
assert "p0.pikapro.native" in sys.modules
assert "p0.runtime.showdown" not in sys.modules
assert "p0.runtime.poke_env_patches" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script, str(catalog), str(config), str(resume)],
        cwd=tmp_path,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
    store = CheckpointStore()
    latest = tmp_path / "bc/bc_latest_training.pt"
    best = tmp_path / "bc/bc_best_policy.pt"
    assert store.load_episode(latest) == 2
    for key in ("dataset_id", "split_id"):
        assert store.load_metadata(latest)[key] == store.load_metadata(best)[key]
    trained = store.read(tmp_path / "ppo/ppo_checkpoint.pt")
    assert store.load_episode(trained) == 10
    metrics = (tmp_path / "ppo/metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["step"] for row in metrics] == list(range(1, 11))
    assert all(json.loads(row)["optimizer_updates"] > 0 for row in metrics)

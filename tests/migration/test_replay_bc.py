"""Compile linked Showdown spectator logs and consume the resulting splits through BC."""

import gzip
import json
import math
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from p0.cli import replays
from p0.cli.main import main
from p0.format_config import FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import NUM_IDX_HP_FRACTION
from p0.replays.compile import compile_payloads
from p0.replays.dataset import LazyReplayDataset, load_split_manifest
from p0.replays.schema import LabelKind
from p0.replays.scrape import ReplayFetcher, ScrapeConfig
from p0.teams.corpus_build import write_corpus_manifest
from p0.teams.spread_usage import SpreadTable
from p0.training.bc_runner import evaluate_bc, train_bc
from p0.training.checkpoint import CheckpointStore
from p0.training.config import BCConfig
from tests.migration.conftest import ROOT
from tests.migration.helpers import correct_indeedee_history
from tests.team_fixtures import default_test_corpus

pytestmark = pytest.mark.migration
SERIES = ROOT.parent / "fixtures/replays/series"


def test_indeedee_seed_stays_consumed_after_second_illusion_reveal():
    games = [json.loads(path.read_bytes()) for path in sorted(SERIES.glob("*-local-1-*.json"))]
    lines = games[2]["log"].splitlines()
    consumed = lines.index("|-enditem|p1a: Indeedee|Psychic Seed")
    assert lines[consumed + 1] == "|-boost|p1a: Indeedee|spd|1|[from] item: Psychic Seed"
    first = lines.index("|replace|p1b: Zoroark|Zoroark, L50, F")
    second = lines.index(lines[first], first + 1)
    assert lines.index("|turn|2") < consumed < first < lines.index("|turn|3")
    assert lines.index("|turn|9") < second < lines.index("|turn|10")
    assert not any(line.startswith("|-item|p1") for line in lines[consumed:])

    game = compile_payloads(games).accepted_series[0].games[2]
    builder = ObservationBuilder(default_runtime_resources())
    assert len(game.perspectives) == 2
    for seat, perspective in enumerate(game.perspectives):
        assert {s.view.turn for s in perspective.snapshots} == set(range(11))
        for snapshot in perspective.snapshots:
            view = snapshot.view
            rows = builder.build(view, {}).categorical
            # Frozen species and item IDs. The active-first row changes on switches.
            items = rows[rows[:, 0] == 183, 2]
            assert items.tolist() == [129 if view.turn <= 2 else 0], (seat, view.turn)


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
    cache = tmp_path / "artifacts/replays"
    raw = cache / FORMAT.bo3_format / "raw"
    raw.mkdir(parents=True)
    for path in SERIES.glob("*.json"):
        (raw / (path.name + ".gz")).write_bytes(gzip.compress(path.read_bytes(), mtime=0))
    fetcher = ReplayFetcher(ScrapeConfig(format_id=FORMAT.bo3_format, cache_dir=cache))
    assert len(fetcher.acquire([])) == 8
    return cache


@pytest.fixture
def local_artifacts(tmp_path, catalog, monkeypatch):
    # Point the CLI's fixed folders at this test's catalog.
    find, build = replays.find_replays, replays.build_dataset
    monkeypatch.setattr(replays, "find_replays", partial(find, cache_dir=catalog))
    root = tmp_path / "artifacts/datasets"
    monkeypatch.setattr(
        replays, "build_dataset", partial(build, cache_dir=catalog, output_dir=root)
    )
    return root


@pytest.fixture(params=[64, 256])
def candidate_limit(request, monkeypatch):
    # Exercise the unmodified CLI default and the original frozen build separately.
    if request.param == 256:
        monkeypatch.setattr(
            replays, "compile_to_shards", partial(replays.compile_to_shards, max_candidates=256)
        )
    return request.param


def test_shards_match_frozen_p0(local_artifacts, capsys, monkeypatch, candidate_limit):
    # Keep the same fallback spread input even on machines with usage exports.
    monkeypatch.setattr(
        "p0.replays.reconstruction.projection.load_spread_table_file",
        lambda: SpreadTable({}, FORMAT.battle_format),
    )
    assert main(["replays", "build", "--rebuild"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source_games"] == report["accepted_games"] == 8
    assert report["rejected_games"] == 0
    manifest = Path(report["manifest_path"])
    splits = load_split_manifest(manifest.with_name("splits.json"))
    dataset = LazyReplayDataset(manifest, split_manifest=splits)
    assert splits.dataset_id == report["dataset_id"]
    assert dataset.manifest.build_config["max_candidates"] == candidate_limit
    assert len(dataset.manifest.shards) == len(splits.assignments) == 3
    with np.load(ROOT / "fixtures/replay.npz") as reference:
        seen = set()
        for entry in dataset.manifest.shards:
            rows = torch.load(manifest.parent / entry.filename, weights_only=True)
            prefix = entry.replay_ids[0]
            expected = {f: reference[f"{prefix}_{f}"] for f in rows["tensors"]}
            series = json.loads(entry.series_id)[1]
            if candidate_limit == 64:
                # The frozen archive has at most one oversized label per series.
                offsets = expected["candidate_offsets"]
                oversized = {"local-0": [16], "local-1": [23], "local-2": []}[series]
                assert np.flatnonzero(np.diff(offsets) > candidate_limit).tolist() == oversized
                for index in oversized:
                    start, end = offsets[index : index + 2]
                    expected["candidate_values"] = np.delete(
                        expected["candidate_values"], np.s_[start:end], axis=0
                    )
                    offsets[index + 1 :] -= end - start
                    expected["label_kind"][index] = LabelKind.UNKNOWN
                    expected["label_confidence"][index] = 0
                    expected["loss_mask"][index] = 0
                    expected["exact_action"][index] = (-1, -1)
            if series == "local-1":
                # Game 3, p2's turn 10 decision and terminal observation.
                for stage, index, row in (("", 58, 8), ("final_", 5, 7)):
                    correct_indeedee_history(
                        torch.from_numpy(expected[stage + "categorical"][index, row]),
                        torch.from_numpy(expected[stage + "numerical"][index, row]),
                    )
                # The archive zeroes Indeedee's HP once Zoroark's disguise breaks. The log
                # showed 69/100 before it left, and shows the same when it returns.
                benched = expected["numerical"][58, 8]
                assert benched[NUM_IDX_HP_FRACTION] == 0
                benched[NUM_IDX_HP_FRACTION] = 69 / 100
            for field, values in rows["tensors"].items():
                key = f"{prefix}_{field}"
                np.testing.assert_array_equal(
                    values.numpy(), expected[field], strict=True, err_msg=key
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


def test_bc_trains_and_loads_on_separate_series(
    tmp_path, local_artifacts, capsys, monkeypatch, candidate_limit
):
    from p0.model.config import ModelConfig

    monkeypatch.setattr(ModelConfig, "baseline", staticmethod(lambda: ModelConfig(32, 4, 1, 64)))
    assert main(["replays", "build"]) == 0
    report = json.loads(capsys.readouterr().out)
    config = BCConfig(
        dataset_dir=local_artifacts,
        output_dir=tmp_path / "bc",
        batch_decisions=32,
        enable_optim=False,
    )
    trained = train_bc(config, device="cpu", evaluate_initial=True)
    assert trained["completed_epoch"] == 1 and trained["final_training"]["updates"] > 0
    best = trained["best_policy_checkpoint"]
    store = CheckpointStore()
    assert store.load_episode(Path(trained["latest_training_checkpoint"])) == 1
    assert store.load_metadata(Path(best))["dataset_id"] == report["dataset_id"]
    evaluated = evaluate_bc(config, Path(best), split="test", device="cpu")
    assert evaluated["dataset_id"] == trained["dataset_id"] == report["dataset_id"]
    for metrics, counts in [
        (trained["initial_training"], (59, 16, 43 if candidate_limit == 256 else 42)),
        (trained["final_validation"], (65, 13, 50)),
        (evaluated["metrics"], (31, 7, 24 if candidate_limit == 256 else 23)),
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
  dataset_dir: {tmp_path / "artifacts/datasets"}
  output_dir: {tmp_path / "bc"}
  batch_decisions: 32
ppo:
  initial_policy_checkpoint: {tmp_path / "bc/bc_best_policy.pt"}
  output_dir: {tmp_path / "ppo"}
  backend: pikapro
  num_updates: 10
  n_envs: 1
  rollout_steps: 24
"""
    )
    resume = tmp_path / "resume.yaml"
    resume.write_text(
        f"""enable_optim: false
bc:
  dataset_dir: {tmp_path / "artifacts/datasets"}
  output_dir: {tmp_path / "bc"}
  batch_decisions: 32
  epochs: 2
"""
    )
    script = """
import sys
from dataclasses import replace
from pathlib import Path

sys.modules["poke_env"] = None
from p0 import paths
paths.DEFAULT_PATHS = replace(
    paths.DEFAULT_PATHS, teams_root=Path.cwd(), artifacts_root=Path.cwd() / "artifacts"
)
from p0.cli.main import main
from p0.model.config import ModelConfig
ModelConfig.baseline = staticmethod(lambda: ModelConfig(32, 4, 1, 64))

config, resume = sys.argv[1:]
assert main(["replays", "build", "--rebuild"]) == 0
assert "p0.pikapro.seat" in sys.modules
assert main(["train", "bc", "--config", config]) == 0
assert main(["train", "bc", "--resume", "--config", resume]) == 0
assert main(["train", "ppo", "--config", config]) == 0
assert "p0.pikapro.native" in sys.modules
assert "p0.runtime.showdown" not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script, str(config), str(resume)],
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

"""Integration tests for behavior-cloning runner and CLI orchestration."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.replays.compile import compile_payloads, write_tensor_shards
from p0.replays.dataset import (
    LazyReplayDataset,
    SeriesSplitManifest,
    write_split_manifest,
)
from p0.replays.schema import LabelKind
from p0.training.bc_runner import evaluate_bc, train_bc
from p0.training.checkpoint import CheckpointStore
from p0.training.config import BCConfig
from tests.unit.replay_fixtures import sample_replay_payload, write_dataset_replay_dataset


@pytest.mark.heavy
@pytest.mark.integration
class TestBCRunner:
    @pytest.mark.parametrize(
        ("split_assignment", "match_error"),
        [
            ("train", "validation split has no accepted series"),
            ("validation", "train split has no accepted series"),
        ],
    )
    def test_training_rejects_empty_splits(
        self,
        tmp_path: Path,
        split_assignment: str,
        match_error: str,
    ) -> None:
        result = compile_payloads((sample_replay_payload("empty-split", parent="only-series"),))
        built = write_tensor_shards(
            result,
            tmp_path / "shards",
            created_at="2026-01-01T00:00:00Z",
        )
        split_path = built.manifest_path.parent / "splits.json"
        only_series = next(iter(built.manifest.source_series))
        write_split_manifest(
            SeriesSplitManifest(
                0,
                {only_series: split_assignment},
                dataset_id=built.manifest.dataset_id,
                split_id="split-test",
            ),
            split_path,
        )
        config = BCConfig(
            batch_decisions=4,
            max_chunk_size=4,
            epochs=1,
            num_workers=0,
            enable_optim=False,
            dataset_dir=built.manifest_path.parent,
            output_dir=tmp_path / "output",
        )

        with pytest.raises(ValueError, match=match_error):
            train_bc(config, device="cpu")

        assert not list((tmp_path / "output").rglob("bc_best_policy.pt"))

    def test_runner_learns_on_toy_dataset(self, tmp_path: Path) -> None:
        compiled = compile_payloads(
            (
                sample_replay_payload("train-replay", parent="train-series"),
                sample_replay_payload(
                    "validation-replay",
                    parent="validation-series",
                ),
            )
        )
        exact_series = []
        for series in compiled.accepted_series:
            game = series.games[0]
            perspectives = tuple(
                perspective._replace(
                    decisions=tuple(
                        replace(
                            decision,
                            evidence=replace(
                                decision.evidence,
                                label_kind=LabelKind.EXACT,
                                candidates=(decision.evidence.candidates[0],),
                            ),
                        )
                        for decision in perspective.decisions
                    ),
                )
                for perspective in game.perspectives
            )
            exact_series.append(replace(series, games=(replace(game, perspectives=perspectives),)))
        exact_compiled = replace(compiled, accepted_series=tuple(exact_series))
        built = write_tensor_shards(
            exact_compiled,
            tmp_path / "shards",
            created_at="2026-01-01T00:00:00Z",
        )
        series_by_replay = {
            replay_ids[0]: series_id
            for series_id, replay_ids in built.manifest.source_series.items()
        }
        split_path = built.manifest_path.parent / "splits.json"
        write_split_manifest(
            SeriesSplitManifest(
                0,
                {
                    series_by_replay["train-replay"]: "train",
                    series_by_replay["validation-replay"]: "validation",
                },
                dataset_id=built.manifest.dataset_id,
                split_id="split-test",
            ),
            split_path,
        )
        config = BCConfig(
            batch_decisions=4,
            max_chunk_size=4,
            learning_rate=1e-3,
            epochs=20,
            num_workers=0,
            enable_optim=False,
            dataset_dir=built.manifest_path.parent,
            output_dir=tmp_path / "output",
        )

        result = train_bc(config, device="cpu", evaluate_initial=True)

        assert result["completed_epoch"] == config.epochs
        assert result["latest_training_checkpoint"] is not None
        assert result["best_policy_checkpoint"] is not None
        assert result["final_validation"] is not None
        assert result["final_training"]["overall_nll"] <= (
            result["initial_training"]["overall_nll"] * 0.5
        )

    def test_resume_continues_epochs_best_policy_and_metrics(
        self,
        tmp_path: Path,
    ) -> None:
        result = compile_payloads(
            (
                sample_replay_payload("resume-train", parent="train-series"),
                sample_replay_payload("resume-validation", parent="validation-series"),
            )
        )
        built = write_tensor_shards(
            result,
            tmp_path / "shards",
            created_at="2026-01-01T00:00:00Z",
        )
        split_path = built.manifest_path.parent / "splits.json"
        series_by_replay = {
            replay_ids[0]: series_id
            for series_id, replay_ids in built.manifest.source_series.items()
        }
        write_split_manifest(
            SeriesSplitManifest(
                0,
                {
                    series_by_replay["resume-train"]: "train",
                    series_by_replay["resume-validation"]: "validation",
                },
                dataset_id=built.manifest.dataset_id,
                split_id="split-test",
            ),
            split_path,
        )
        first_config = BCConfig(
            batch_decisions=4,
            max_chunk_size=4,
            epochs=1,
            num_workers=0,
            enable_optim=False,
            dataset_dir=built.manifest_path.parent,
            output_dir=tmp_path / "first-output",
        )
        first = train_bc(first_config, device="cpu")
        assert first["initial_training"] is None
        first_latest = Path(first["latest_training_checkpoint"])
        first_best = Path(first["best_policy_checkpoint"])
        with pytest.raises(ValueError, match="already contains an experiment"):
            train_bc(first_config, device="cpu")
        first_artifact = torch.load(first_latest, weights_only=True)
        first_best_bytes = first_best.read_bytes()

        # Resuming a finished run elsewhere trains nothing and leaves the source alone.
        finished = train_bc(
            replace(
                first_config,
                output_dir=tmp_path / "second-output",
                resume_checkpoint=first_latest,
            ),
            device="cpu",
        )
        assert finished["completed_epoch"] == 1
        assert finished["latest_training_checkpoint"] == str(first_latest)
        assert finished["best_policy_checkpoint"] is None
        assert first_best.read_bytes() == first_best_bytes

        continued = train_bc(
            replace(
                first_config,
                epochs=2,
                resume_checkpoint=first_latest,
                learning_rate=1e-5,
                weight_decay=0.01,
            ),
            device="cpu",
        )
        assert continued["completed_epoch"] == 2
        assert continued["final_training"]["learning_rate"] == 1e-5
        continued_artifact = torch.load(first_latest, weights_only=True)
        assert continued_artifact["training_state"]["episode"] == 2
        old_state = first_artifact["training_state"]["optimizer_state_dict"]["state"]
        restored = continued_artifact["training_state"]["optimizer_state_dict"]
        assert restored["param_groups"][0]["lr"] == 1e-5
        assert restored["param_groups"][0]["weight_decay"] == 0.01
        assert old_state
        for key, state in old_state.items():
            assert restored["state"][key]["step"] == state["step"] + 1
        assert any(
            not torch.equal(before, after)
            for before, after in zip(
                first_artifact["model_state_dict"].values(),
                continued_artifact["model_state_dict"].values(),
                strict=True,
            )
        )
        history = [
            json.loads(line) for line in Path(continued["metrics_path"]).read_text().splitlines()
        ]
        assert [record["step"] for record in history] == [1, 2]
        selection = continued_artifact["provenance"]["selection_state"]
        best = torch.load(first_best, weights_only=True)
        assert best["provenance"]["selected_epoch"] == selection["selected_epoch"]
        assert selection["best_validation_nll"] == min(
            record["validation"]["overall_nll"] for record in history
        )

        # A checkpoint moved away from its best policy starts a new selection.
        portable = tmp_path / "moved.pt"
        portable.write_bytes(first_latest.read_bytes())
        restored = train_bc(
            replace(
                first_config,
                epochs=3,
                output_dir=tmp_path / "third-output",
                resume_checkpoint=portable,
            ),
            device="cpu",
        )
        assert restored["completed_epoch"] == 3
        moved_best = torch.load(Path(restored["best_policy_checkpoint"]), weights_only=True)
        assert moved_best["provenance"]["selected_epoch"] == 3
        moved_history = [
            json.loads(line) for line in Path(restored["metrics_path"]).read_text().splitlines()
        ]
        assert [record["step"] for record in moved_history] == [3]

    @pytest.mark.parametrize(
        ("changed_identity", "selected_epoch"),
        ((None, 1), ("dataset_id", 2), ("split_id", 2)),
    )
    def test_resume_compares_best_policies_only_with_matching_validation_data(
        self, tmp_path: Path, changed_identity: str | None, selected_epoch: int
    ) -> None:
        compiled = compile_payloads(
            (
                sample_replay_payload("train", parent="train-series"),
                sample_replay_payload("validation", parent="validation-series"),
            )
        )
        built = write_tensor_shards(
            compiled, tmp_path / "shards", created_at="2026-01-01T00:00:00Z"
        )
        write_split_manifest(
            SeriesSplitManifest(
                0,
                dict(zip(built.manifest.source_series, ("train", "validation"), strict=True)),
                dataset_id=built.manifest.dataset_id,
                split_id="current-split",
            ),
            built.manifest_path.parent / "splits.json",
        )
        output = tmp_path / "output"
        latest_path = output / "bc_latest_training.pt"
        best_path = output / "bc_best_policy.pt"
        metadata = {
            "dataset_id": built.manifest.dataset_id,
            "split_id": "current-split",
            "split_history": {
                f"series/{key}": split
                for key, split in zip(
                    built.manifest.source_series, ("train", "validation"), strict=True
                )
            },
            "selection_state": {"best_validation_nll": 0.0, "selected_epoch": 1},
        }
        if changed_identity is not None:
            metadata[changed_identity] = "previous-data"
        policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
        store = CheckpointStore()
        store.save_policy(best_path, policy, metadata={**metadata, "selected_epoch": 1})
        previous_best = best_path.read_bytes()
        store.save_training(
            latest_path,
            1,
            policy,
            trainer_kind="bc",
            optimizer=torch.optim.AdamW(policy.parameters()),
            scaler=torch.amp.GradScaler("cpu", enabled=False),
            metadata=metadata,
        )
        config = BCConfig(
            dataset_dir=built.manifest_path.parent,
            output_dir=output,
            resume_checkpoint=latest_path,
            epochs=1,
            batch_decisions=8,
            max_chunk_size=8,
            num_workers=0,
            enable_optim=False,
        )

        without_validation = train_bc(config, device="cpu")
        assert without_validation["best_policy_checkpoint"] == (
            str(best_path) if changed_identity is None else None
        )
        assert best_path.read_bytes() == previous_best

        resumed = train_bc(replace(config, epochs=2), device="cpu")

        # A perfect prior score blocks replacement only when validation data matches.
        assert resumed["final_validation"]["overall_nll"] > 0.0
        selected = store.load_metadata(best_path)
        assert selected["dataset_id"] == built.manifest.dataset_id
        assert selected["split_id"] == "current-split"
        assert selected["selected_epoch"] == selected_epoch
        if changed_identity is None:
            assert best_path.read_bytes() == previous_best
            # The original policy lacks a top-level score and remains the winner on a second resume.
            again = train_bc(replace(config, epochs=2), device="cpu")
            assert again["best_policy_checkpoint"] == str(best_path)
            assert best_path.read_bytes() == previous_best

    def test_bc_evaluation_and_cli_parity(self, tmp_path: Path) -> None:
        result = compile_payloads(
            (
                sample_replay_payload("eval-train", parent="train-series"),
                sample_replay_payload("eval-validation", parent="validation-series"),
            )
        )
        built = write_tensor_shards(
            result,
            tmp_path / "shards",
            created_at="2026-01-01T00:00:00Z",
        )
        split_path = built.manifest_path.parent / "splits.json"
        series_by_replay = {
            replay_ids[0]: series_id
            for series_id, replay_ids in built.manifest.source_series.items()
        }
        write_split_manifest(
            SeriesSplitManifest(
                0,
                {
                    series_by_replay["eval-train"]: "train",
                    series_by_replay["eval-validation"]: "validation",
                },
                dataset_id=built.manifest.dataset_id,
                split_id="split-test",
            ),
            split_path,
        )
        config = BCConfig(
            batch_decisions=4,
            max_chunk_size=4,
            epochs=1,
            num_workers=0,
            enable_optim=False,
            dataset_dir=built.manifest_path.parent,
            output_dir=tmp_path / "output",
        )
        policy_checkpoint = tmp_path / "best_policy.pt"
        store = CheckpointStore()
        policy = build_policy(ModelConfig(64, 4, 1, 128), default_runtime_resources())
        store.save_policy(
            policy_checkpoint,
            policy,
            metadata={
                "gamma": 0.99,
                "trainer_kind": "bc",
                "selected_epoch": 1,
            },
        )

        evaluation = evaluate_bc(
            replace(config, gamma=0.95), policy_checkpoint, split="validation", device="cpu"
        )
        assert evaluation["gamma"] == 0.95
        cli_config = tmp_path / "bc-config.yaml"
        cli_config.write_text(
            json.dumps(
                {
                    "gamma": 0.95,
                    # The build output folder; latest.json names the dataset to read.
                    "bc": {"dataset_dir": str(built.manifest_path.parent.parent)},
                }
            ),
            encoding="utf-8",
        )
        cli = subprocess.run(
            (
                sys.executable,
                "-m",
                "p0.cli.bc",
                "evaluate",
                "--config",
                str(cli_config),
                "--checkpoint",
                str(policy_checkpoint),
                "--split",
                "validation",
                "--device",
                "cpu",
            ),
            check=True,
            capture_output=True,
            text=True,
        )
        cli_evaluation = json.loads(cli.stdout)
        assert cli_evaluation["split"] == "validation"
        # The top-level gamma reaches BC, and the newest dataset in the folder is used.
        assert cli_evaluation["gamma"] == 0.95
        assert cli_evaluation["checkpoint"] == str(policy_checkpoint)
        assert cli_evaluation["metrics"] == evaluation["metrics"]
        with pytest.raises(ValueError, match="test split has no accepted series"):
            evaluate_bc(config, policy_checkpoint, split="test", device="cpu")

    def test_training_cancellation_halts_cleanly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = compile_payloads(
            (
                sample_replay_payload("cancel-train", parent="train-series"),
                sample_replay_payload("cancel-validation", parent="validation-series"),
            )
        )
        built = write_tensor_shards(
            result,
            tmp_path / "shards",
            created_at="2026-01-01T00:00:00Z",
        )
        split_path = built.manifest_path.parent / "splits.json"
        series_by_replay = {
            replay_ids[0]: series_id
            for series_id, replay_ids in built.manifest.source_series.items()
        }
        write_split_manifest(
            SeriesSplitManifest(
                0,
                {
                    series_by_replay["cancel-train"]: "train",
                    series_by_replay["cancel-validation"]: "validation",
                },
                dataset_id=built.manifest.dataset_id,
                split_id="split-test",
            ),
            split_path,
        )
        config = BCConfig(
            batch_decisions=4,
            max_chunk_size=4,
            epochs=1,
            num_workers=0,
            enable_optim=False,
            dataset_dir=built.manifest_path.parent,
            output_dir=tmp_path / "cancelled-output",
        )

        def unexpected_read(*args):
            pytest.fail("A cancelled run must not read a replay shard")

        monkeypatch.setattr(LazyReplayDataset, "load_series", unexpected_read)
        cancelled = train_bc(
            config, device="cpu", cancel_requested=lambda: True, evaluate_initial=True
        )
        assert cancelled["completed_epoch"] == 0
        assert cancelled["cancelled"] is True
        assert cancelled["latest_training_checkpoint"] is None
        assert cancelled["best_policy_checkpoint"] is None
        assert cancelled["metrics_path"] is None
        assert not list((tmp_path / "cancelled-output").rglob("*.pt"))

    def test_recover_interrupted_policy_export_without_retraining(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            ModelConfig, "baseline", staticmethod(lambda: ModelConfig(32, 4, 1, 64))
        )
        built = write_dataset_replay_dataset(
            tmp_path / "data",
            tuple(sample_replay_payload(f"game-{i}", parent=f"series-{i}") for i in range(3)),
        )
        config = BCConfig(
            dataset_dir=built.manifest_path.parent, output_dir=tmp_path / "run", enable_optim=False
        )
        latest = config.output_dir / "bc_latest_training.pt"
        best = config.output_dir / "bc_best_policy.pt"
        metrics = config.output_dir / "metrics.jsonl"

        def interrupt(*args, **kwargs):
            raise OSError("interrupted export")

        with monkeypatch.context() as patch:
            patch.setattr(CheckpointStore, "save_policy", interrupt)
            with pytest.raises(OSError, match="interrupted export"):
                train_bc(config, device="cpu")
        assert latest.is_file() and not best.exists() and not metrics.exists()
        committed = torch.load(latest, weights_only=True)
        assert committed["training_state"]["episode"] == 1

        def unexpected_read(*args):
            pytest.fail("Already complete resume must not read a shard")

        monkeypatch.setattr(LazyReplayDataset, "load_series", unexpected_read)
        resume = replace(config, resume_checkpoint=latest)
        for _ in range(2):
            result = train_bc(resume, device="cpu", evaluate_initial=True)
            assert result["completed_epoch"] == 1
            assert result["initial_training"] is None
            assert result["best_policy_checkpoint"] == str(best)
            restored = torch.load(best, weights_only=True)
            torch.testing.assert_close(
                restored["model_state_dict"], committed["model_state_dict"], rtol=0, atol=0
            )
            assert restored["provenance"]["selected_epoch"] == 1
            (record,) = [json.loads(line) for line in metrics.read_text().splitlines()]
            assert record["step"] == 1
            assert (
                record["validation"]["overall_nll"] == restored["provenance"]["best_validation_nll"]
            )

    def test_split_history_survives_omission_and_regrouping(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            ModelConfig, "baseline", staticmethod(lambda: ModelConfig(32, 4, 1, 64))
        )

        def publish(name, entries):
            built = write_dataset_replay_dataset(
                tmp_path / name,
                tuple(
                    sample_replay_payload(replay, parent=parent) for replay, parent, _ in entries
                ),
            )
            by_replay = {replay: split for replay, _, split in entries}
            write_split_manifest(
                SeriesSplitManifest(
                    0,
                    {
                        entry.series_id: by_replay[entry.replay_ids[0]]
                        for entry in built.manifest.shards
                    },
                    built.manifest.dataset_id,
                    name,
                ),
                built.manifest_path.parent / "splits.json",
            )
            return built.manifest_path.parent

        original = publish(
            "first", [("a", "one", "train"), ("b", "two", "validation"), ("c", "three", "test")]
        )
        config = BCConfig(dataset_dir=original, output_dir=tmp_path / "run", enable_optim=False)
        result = train_bc(config, device="cpu")
        latest = Path(result["latest_training_checkpoint"])
        expanded = publish("next", [("d", "four", "train"), ("b", "two", "validation")])
        resume = replace(config, resume_checkpoint=latest, dataset_dir=expanded, epochs=2)
        assert train_bc(resume, device="cpu")["completed_epoch"] == 2
        before = latest.read_bytes()

        for name, rows, conflict in (
            ("regroup", [("d", "four", "train"), ("a", "new", "validation")], "replay/a"),
            ("series", [("d", "four", "train"), ("e", "one", "validation")], "series/"),
            ("test", [("c", "three", "train"), ("b", "two", "validation")], "from test to train"),
        ):
            moved = replace(resume, dataset_dir=publish(name, rows), epochs=3)
            with pytest.raises(ValueError, match=conflict):
                train_bc(moved, device="cpu")
            with pytest.raises(ValueError, match=conflict):
                evaluate_bc(moved, latest, device="cpu")
            assert latest.read_bytes() == before

        legacy = torch.load(latest, weights_only=True)
        del legacy["provenance"]["split_history"]
        torch.save(legacy, tmp_path / "legacy.pt")
        with pytest.raises(ValueError, match="without split history"):
            train_bc(
                replace(
                    config, output_dir=tmp_path / "other", resume_checkpoint=tmp_path / "legacy.pt"
                ),
                device="cpu",
            )

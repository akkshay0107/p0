"""Behavior cloning training and evaluation runner."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import orjson
import torch

from p0.model.config import ModelConfig
from p0.model.factory import build_policy, compile_policy
from p0.model.resources import default_runtime_resources
from p0.persistence import atomic_json_save
from p0.replays.dataset import LazyReplayDataset
from p0.training.bc import BCCancelled, BCEvaluationMetrics, BCTrainer
from p0.training.checkpoint import CheckpointStore
from p0.training.config import BCConfig
from p0.training.files import TrainingRun, training_run
from p0.training.utils import default_device, seed_everything

LOGGER = logging.getLogger(__name__)


def _validation_is_failed(metrics: BCEvaluationMetrics) -> bool:
    return (
        metrics.non_finite_values > 0
        or metrics.labeled_count == 0
        or not all(math.isfinite(value) for value in metrics.to_dict().values())
    )


_BC_TRAIN_BOARD_METRICS = ("overall_nll", "grad_norm", "learning_rate")


def _split_history(dataset: LazyReplayDataset, previous: Mapping[str, Any]) -> dict[str, str]:
    """Keep assignments even when a later publication omits a series or regroups its games."""
    split = dataset.split_manifest
    assert split is not None
    history = dict(previous.get("split_history", {}))
    if (
        previous
        and not history
        and (
            previous.get("dataset_id") != dataset.manifest.dataset_id
            or previous.get("split_id") != split.split_id
        )
    ):
        raise ValueError(
            "Cannot verify BC holdouts without split history. Resume on the original dataset and split."
        )

    for entry in dataset.manifest.shards:
        assigned = split.assignments[entry.series_id]
        keys = [f"series/{entry.series_id}", *(f"replay/{replay}" for replay in entry.replay_ids)]
        for key in keys:
            prior = history.setdefault(key, assigned)
            if prior != assigned:
                raise ValueError(
                    f"BC split changed for {key} from {prior} to {assigned}. Keep prior assignments or start a fresh run."
                )
    return history


def _recover_best(
    store: CheckpointStore,
    path: Path,
    trainer: BCTrainer,
    epoch: int,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """Repair an interrupted best-policy export from the committed epoch."""
    selection = dict(source.get("selection_state", {}))
    if not selection:
        return {}
    best = store.load_metadata(path) if path.is_file() else {}
    expected = {key: source[key] for key in ("dataset_id", "split_id")}
    expected["selected_epoch"] = selection["selected_epoch"]
    # A retained policy from before score export may outlive many newer checkpoints.
    if "best_validation_nll" in best:
        expected["best_validation_nll"] = selection["best_validation_nll"]
    if all(best.get(key) == value for key, value in expected.items()):
        return selection

    if selection["selected_epoch"] != epoch:
        raise ValueError("BC best policy does not match the committed selection")
    metadata = {k: v for k, v in source.items() if k not in ("last_epoch", "selection_state")}
    store.save_policy(path, trainer.policy, metadata={**metadata, **selection})
    return selection


def _record_epoch(files: TrainingRun, record: Mapping[str, Any]) -> None:
    files.record(
        record["epoch"],
        record,
        {
            "train": {name: record["training"][name] for name in _BC_TRAIN_BOARD_METRICS},
            "validation": record["validation"],
        },
    )


def _reported_path(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    return str(path.resolve())


def open_bc_dataset(dataset_dir: Path) -> LazyReplayDataset:
    """
    Open one published dataset together with the splits stored beside it.

    dataset_dir is either one dataset folder, or the build-shards output folder, in
    which case latest.json names the most recently published dataset.
    """
    if not (dataset_dir / "manifest.json").is_file():
        latest = dataset_dir / "latest.json"
        if not latest.is_file():
            raise ValueError(
                f"No dataset found in {dataset_dir}; build one with 'p0-replays build-shards'"
            )
        dataset_dir = dataset_dir / orjson.loads(latest.read_bytes())["dataset_id"]

    return LazyReplayDataset(
        dataset_dir / "manifest.json", split_manifest=dataset_dir / "splits.json"
    )


def train_bc(
    config: BCConfig,
    *,
    device: torch.device | str | None = None,
    cancel_requested: Callable[[], bool] = lambda: False,
    evaluate_initial: bool = False,
) -> dict[str, Any]:
    """
    Train one epoch at a time, validate, and checkpoint completed epochs.

    Arguments:
        config: Behavior-cloning dataset, optimizer, and output configuration.
        device: Device override; the runtime default is used when omitted.
        cancel_requested: Callback polled between training units.
        evaluate_initial: Run the optional pre-training diagnostic.

    Returns:
        The final training and validation metrics plus selected checkpoint state.
    """
    store = CheckpointStore()
    dataset = open_bc_dataset(config.dataset_dir)
    shard_manifest, split_manifest = dataset.manifest, dataset.split_manifest
    assert split_manifest is not None
    train_dataset = dataset.for_split("train")
    validation_dataset = dataset.for_split("validation")
    for selected in (train_dataset, validation_dataset):
        if not selected.shards:
            raise ValueError(f"BC {selected.split} split has no accepted series")
    dataset_output = config.output_dir
    latest_path = dataset_output / "bc_latest_training.pt"
    best_path = dataset_output / "bc_best_policy.pt"
    metadata: dict[str, Any] = {
        "dataset_id": shard_manifest.dataset_id,
        "split_id": split_manifest.split_id,
        "gamma": config.gamma,
    }
    with training_run(
        store,
        latest_path,
        dataset_output,
        trainer_kind="bc",
        source_path=config.resume_checkpoint,
        resume=config.resume_checkpoint is not None,
    ) as files:
        source_metadata = store.load_metadata(files.source) if files.source else {}
        metadata["split_history"] = _split_history(dataset, source_metadata)
        in_place = files.source is not None and files.source.path == latest_path.resolve()
        selected_device = default_device() if device is None else torch.device(device)
        seed_everything(config.seed)
        policy = (
            store.load_policy(files.source, selected_device, gamma=config.gamma)
            if files.source is not None
            else build_policy(ModelConfig.baseline(), default_runtime_resources())
        )
        trainer = BCTrainer(
            policy,
            train_dataset,
            config,
            device=selected_device,
            cancel_requested=cancel_requested,
        )
        completed_epoch = 0
        selection: dict[str, Any] = {}
        latest_artifact = files.source.path if files.source else None
        if files.source is not None:
            completed_epoch = store.load_training(
                files.source,
                trainer.policy,
                trainer_kind="bc",
                optimizer=trainer.optimizer,
                scaler=trainer.scaler,
            )

            # AdamW restores the old group settings along with its moments.
            for group in trainer.optimizer.param_groups:
                group.update(lr=config.learning_rate, weight_decay=config.weight_decay)

            if any(source_metadata.get(key) != metadata[key] for key in ("dataset_id", "split_id")):
                LOGGER.warning("BC dataset or split changed. Starting a new best-policy selection.")
            elif in_place:
                selection = _recover_best(
                    store, best_path, trainer, completed_epoch, source_metadata
                )

        last_recorded = files.start(completed_epoch)
        if in_place and last_recorded < completed_epoch and "last_epoch" in source_metadata:
            _record_epoch(files, source_metadata["last_epoch"])

        compile_policy(policy, enable=config.enable_optim and selected_device.type == "cuda")
        initial_training = None
        last_training_update: dict[str, float | int] = {}
        final_validation: BCEvaluationMetrics | None = None
        cancelled = False
        first_epoch = completed_epoch + 1
        for epoch in range(first_epoch, config.epochs + 1):
            if cancel_requested():
                cancelled = True
                break
            try:
                if evaluate_initial and epoch == first_epoch:
                    initial_training = trainer.evaluate(train_dataset)
                    if _validation_is_failed(initial_training):
                        raise RuntimeError("Initial BC training evaluation failed")
                training = trainer.train_epoch(epoch)
                if not training["policy_weight"]:
                    raise RuntimeError(f"BC training has no labeled decisions at epoch {epoch}")
                validation = trainer.evaluate(validation_dataset)
            except BCCancelled:
                cancelled = True
                break
            if _validation_is_failed(validation):
                raise RuntimeError(f"BC validation failed at epoch {epoch}")

            improved = validation.overall_nll < selection.get("best_validation_nll", float("inf"))
            if improved:
                selection = {"best_validation_nll": validation.overall_nll, "selected_epoch": epoch}
            record = {
                "epoch": epoch,
                "dataset_id": shard_manifest.dataset_id,
                "training": training,
                "validation": validation.to_dict(),
            }
            # Commit first. Both derived outputs can be recreated from this checkpoint.
            files.save(
                epoch,
                trainer.policy,
                optimizer=trainer.optimizer,
                scaler=trainer.scaler,
                metadata={**metadata, "selection_state": selection, "last_epoch": record},
            )
            if improved:
                store.save_policy(
                    best_path,
                    trainer.policy,
                    metadata={**metadata, "trainer_kind": "bc", **selection},
                )
            _record_epoch(files, record)
            latest_artifact = latest_path.resolve()
            completed_epoch = epoch
            last_training_update = training
            final_validation = validation
        result = {
            "dataset_id": shard_manifest.dataset_id,
            "completed_epoch": completed_epoch,
            "cancelled": cancelled,
            "initial_training": initial_training.to_dict() if initial_training else None,
            "final_training": last_training_update,
            "final_validation": (None if final_validation is None else final_validation.to_dict()),
            "latest_training_checkpoint": _reported_path(latest_artifact),
            "best_policy_checkpoint": _reported_path(best_path) if selection else None,
            "metrics_path": _reported_path(files.metrics_path),
        }
        atomic_json_save(dataset_output / "bc-result.json", result)
        return result


@torch.inference_mode()
def evaluate_bc(
    config: BCConfig,
    checkpoint: Path,
    *,
    split: str = "validation",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate a weights-only or BC training checkpoint on one bound split."""
    selected_device = default_device() if device is None else torch.device(device)
    store = CheckpointStore()
    source = store.read(checkpoint)
    dataset = open_bc_dataset(config.dataset_dir)
    metadata = store.load_metadata(source)
    if "dataset_id" in metadata or "split_history" in metadata:
        _split_history(dataset, metadata)
    policy = store.load_policy(source, selected_device, gamma=config.gamma)
    del source
    dataset = dataset.for_split(split)
    if not dataset.shards:
        raise ValueError(f"BC {split} split has no accepted series")
    trainer = BCTrainer(policy, dataset, config, device=selected_device)
    metrics = trainer.evaluate()
    if _validation_is_failed(metrics):
        raise RuntimeError("BC evaluation contains invalid predictions or non-finite values")
    return {
        "dataset_id": dataset.manifest.dataset_id,
        "split": split,
        "checkpoint": str(checkpoint.resolve()),
        "gamma": config.gamma,
        "metrics": metrics.to_dict(),
    }

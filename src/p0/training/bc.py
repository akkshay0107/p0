"""Behavior-cloning trainer."""

from __future__ import annotations

import logging
import random
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch import Tensor
from torch.amp import GradScaler
from torch.utils.data import DataLoader, Dataset

from p0.model.policy import MemoryInputs, PolicyNet, PreparedDecision
from p0.replays.dataset import LazyReplayDataset, ReplayGameChunk
from p0.runtime.process_context import PROCESS_CONTEXT
from p0.training._bc_batch import (
    BCDecisionBatch,
    BCGameWindow,
    bc_updates,
    collate_bc_batches,
)
from p0.training._bc_history import (
    ActiveGames,
    commit_history_updates,
    prepare_series_context,
    window_history_tokens,
)
from p0.training._bc_metrics import (
    BCEvaluationMetrics,
    _BCEvaluationAccumulator,
    _ragged_logsumexp,
    _swap_preview_pair,
    label_masks,
    slot_legality_unknown,
)
from p0.training.config import BCConfig
from p0.training.series_history import SeriesHistoryStore
from p0.training.utils import select_optimization_precision

LOGGER = logging.getLogger(__name__)


def _expand_team_preview_orbits(
    candidate_values: Tensor,
    candidate_offsets: Tensor,
    team_preview: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return each row's distinct candidates, adding preview pair orientations."""
    if candidate_values.numel() == 0:
        return candidate_values, candidate_offsets

    if candidate_values.device.type != "cpu" or candidate_offsets.device.type != "cpu":
        raise ValueError("BC candidate expansion expects CPU tensors")

    values = candidate_values.tolist()
    offsets = candidate_offsets.tolist()
    preview_rows = team_preview.to(device="cpu", dtype=torch.bool).tolist()
    expanded: list[tuple[int, int]] = []
    expanded_offsets = [0]

    for row, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        unique: dict[tuple[int, int], None] = {}
        for first, second in values[start:stop]:
            unique[(first, second)] = None
            if preview_rows[row]:
                first_swap = _swap_preview_pair(first)
                second_swap = _swap_preview_pair(second)
                unique[(first_swap, second)] = None
                unique[(first, second_swap)] = None
                unique[(first_swap, second_swap)] = None
        expanded.extend(unique)
        expanded_offsets.append(len(expanded))

    return (
        candidate_values.new_tensor(expanded).reshape(-1, 2),
        candidate_offsets.new_tensor(expanded_offsets),
    )


class BCCancelled(RuntimeError):
    """Raised between batches so callers keep the last completed epoch checkpoint."""


def _empty_training_totals() -> dict[str, Any]:
    return {
        "loss": 0.0,
        "loss_weight": 0.0,
        "decisions": 0,
        "updates": 0,
        "games": 0,
        "grad_norm_sum": 0.0,
    }


def _discounted_outcome_targets(
    outcome: Tensor,
    decision_index: Tensor,
    game_length: Tensor,
    gamma: Tensor,
) -> Tensor:
    """Discount terminal outcomes by the number of following recorded decisions."""
    exponent = (game_length - 1 - decision_index).to(outcome.dtype)
    return torch.pow(gamma, exponent) * outcome


def _prepare_value_targets(
    batch: BCDecisionBatch,
    device: torch.device,
    gamma: Tensor,
) -> tuple[Tensor, Tensor]:
    """Prepare discounted outcome targets and value validity mask on device."""
    value_targets = _discounted_outcome_targets(
        batch.outcome.to(device=device, dtype=torch.float32),
        batch.decision_index.to(device),
        batch.game_length.to(device),
        gamma,
    )
    return value_targets, batch.outcome_valid.to(device)


class _EpochSeries(Dataset[tuple[ReplayGameChunk, ...]]):
    """Index whole series so ordered prefetch cannot interleave games."""

    def __init__(self, dataset: LazyReplayDataset, seed: int) -> None:
        self.dataset = dataset
        self.entries = list(dataset.shards)
        random.Random(seed).shuffle(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[ReplayGameChunk, ...]:
        return self.dataset.load_series(self.entries[index])


class BCTrainer:
    """Train a policy on complete games with gathered immutable history."""

    def __init__(
        self,
        policy: PolicyNet,
        dataset: Iterable[ReplayGameChunk],
        config: BCConfig,
        *,
        device: torch.device | str = "cpu",
        optimizer: torch.optim.Optimizer | None = None,
        cancel_requested: Callable[[], bool] = lambda: False,
    ) -> None:
        self.policy = policy.to(device)
        self.dataset = dataset
        self.config = config
        self.device = torch.device(device)
        self._gamma = torch.tensor(config.gamma, device=self.device, dtype=torch.float32)
        self.optimizer = optimizer or torch.optim.AdamW(
            self.policy.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.precision = select_optimization_precision(config.enable_optim, self.device)
        self.scaler = GradScaler(device=self.device.type, enabled=self.precision.grad_scaler)
        self.batch_decisions = config.batch_decisions
        self._series_history = SeriesHistoryStore(policy.d_model)
        self.cancel_requested = cancel_requested

    def train(self) -> dict[str, float | int]:
        """Run configured epochs over the streaming dataset."""
        if self.config.epochs > 1 and iter(self.dataset) is self.dataset:
            raise ValueError("BC datasets must be re-iterable when epochs is greater than one")

        totals = _empty_training_totals()
        for epoch in range(1, self.config.epochs + 1):
            epoch_totals = self._train_epoch_totals(epoch)
            for key in totals:
                totals[key] += epoch_totals[key]
        return self._metrics(totals)

    def train_epoch(self, epoch: int = 1) -> dict[str, float | int]:
        """Use the absolute epoch number so resume preserves the series order."""
        return self._metrics(self._train_epoch_totals(epoch))

    def _epoch_games(self, epoch: int) -> Iterator[ReplayGameChunk]:
        dataset = self.dataset
        if not isinstance(dataset, LazyReplayDataset):
            if self.config.num_workers:
                raise ValueError(
                    "BC num_workers greater than zero requires a worker-sharded LazyReplayDataset"
                )
            yield from dataset
            return

        workers = self.config.num_workers
        series = DataLoader(
            _EpochSeries(dataset, self.config.seed + epoch),
            batch_size=None,
            num_workers=workers,
            prefetch_factor=self.config.prefetch_factor if workers else None,
            multiprocessing_context=PROCESS_CONTEXT if workers else None,
            generator=torch.Generator().manual_seed(self.config.seed),
        )
        for games in series:
            yield from games

    def _train_epoch_totals(self, epoch: int) -> dict[str, Any]:
        self.policy.train()
        self._series_history.clear()
        totals = _empty_training_totals()
        chunk_size = min(self.batch_decisions, self.config.max_chunk_size)
        self.optimizer.zero_grad(set_to_none=True)
        try:
            for update_batches in bc_updates(
                self._epoch_games(epoch), self.batch_decisions, chunk_size
            ):
                if self.cancel_requested():
                    raise BCCancelled("Behavior-cloning training was cancelled")
                self._train_update(update_batches, totals)
        finally:
            self._series_history.clear()
        return totals

    def _train_update(
        self,
        batches: tuple[BCDecisionBatch, ...],
        totals: dict[str, Any],
    ) -> None:
        """Backpropagate and step once for one complete-game update group."""
        active: ActiveGames = {}
        weights = [float(batch.loss_mask.sum()) for batch in batches]
        counts = [
            int(batch.outcome_valid.sum()) if self.config.value_coef else 0 for batch in batches
        ]
        policy_weight, value_count = sum(weights), sum(counts)
        update_loss = torch.zeros((), device=self.device)
        try:
            for batch, weight, count in zip(batches, weights, counts, strict=True):
                update_loss += self._backward_chunk(
                    batch, active, policy_weight if weight else 0.0, value_count if count else 0
                )
            if policy_weight or value_count:
                totals["grad_norm_sum"] += self._step_optimizer()
                totals["updates"] += 1
        finally:
            self.optimizer.zero_grad(set_to_none=True)

        totals["loss"] += update_loss
        totals["loss_weight"] += policy_weight
        totals["decisions"] += sum(batch.decisions for batch in batches)
        totals["games"] += sum(batch.completed_game_count for batch in batches)

    def _metrics(self, totals: dict[str, Any]) -> dict[str, float | int]:
        updates = int(totals["updates"])
        return {
            "overall_nll": (
                float(totals["loss"]) / float(totals["loss_weight"])
                if totals["loss_weight"]
                else 0.0
            ),
            "grad_norm": (float(totals["grad_norm_sum"]) / updates if updates else 0.0),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "updates": updates,
            "policy_weight": float(totals["loss_weight"]),
            "games": int(totals["games"]),
            "decisions": int(totals["decisions"]),
        }

    def _prepare_model_inputs(
        self, batch: BCDecisionBatch, active: ActiveGames
    ) -> tuple[PreparedDecision, Tensor, Tensor, Tensor, tuple[Tensor, ...]]:
        observations = batch.observations.to(self.device)
        context_action_mask = batch.context_action_mask.to(self.device)
        encoded = self.policy.encode(observations, context_action_mask)
        # Build a local summary for every decision from its current tokens only.
        # The target row is later reduced with its history; the local summary remains
        # the snapshot used to populate history windows for other rows.
        local_tokens = encoded.local_history_token
        target_indices = batch.target_indices.to(self.device)
        target_encoded = encoded[target_indices]
        target_local_tokens = target_encoded.local_history_token
        history_indices = batch.history_indices.to(self.device)
        history_mask = batch.history_mask.to(self.device)
        history_tokens = local_tokens[history_indices] * history_mask.unsqueeze(-1)
        candidate_values, candidate_offsets = _expand_team_preview_orbits(
            batch.candidate_values,
            batch.candidate_offsets,
            batch.observations.is_teampreview()[batch.target_indices],
        )
        window_tokens = window_history_tokens(batch.windows, target_local_tokens, local_tokens)
        series_tokens, series_mask = prepare_series_context(
            self._series_history,
            active,
            batch.windows,
            window_tokens,
            target_local_tokens,
            self.policy.series,
        )
        memory = MemoryInputs(
            series_tokens=series_tokens,
            series_mask=series_mask,
            history_tokens=history_tokens,
            history_mask=history_mask,
        )
        return (
            self.policy.prepare(target_encoded, memory),
            batch.action_mask.to(self.device),
            candidate_values.to(self.device),
            candidate_offsets.to(self.device),
            window_tokens,
        )

    def _step_optimizer(self) -> float:
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.policy.parameters(), self.config.max_grad_norm
        )
        previous_scale = self.scaler.get_scale()
        if not bool(torch.isfinite(grad_norm).item()):
            LOGGER.warning(
                "Non-finite BC gradient norm detected; discarding the accumulated update "
                f"(loss scale={previous_scale:.0f})"
            )
            self.scaler.update()
            raise FloatingPointError("BC update has non-finite gradients and was discarded")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() < previous_scale:
            raise FloatingPointError("BC update has non-finite gradients and was discarded")
        return float(grad_norm.item())

    def _backward_chunk(
        self,
        batch: BCDecisionBatch,
        active: ActiveGames,
        policy_weight: float,
        value_count: int,
    ) -> Tensor:
        """Use whole-update denominators, zero for heads with no targets in this chunk."""
        policy_sum = torch.zeros((), device=self.device)
        with self.precision.autocast_context(self.device):
            prepared, action_mask, candidates, offsets, window_tokens = self._prepare_model_inputs(
                batch, active
            )
            loss = policy_sum
            if policy_weight:
                log_probs = self.policy.score_candidates(
                    prepared, action_mask, candidates, offsets, validated=True
                )
                mask = batch.loss_mask.to(self.device)
                marginal = _ragged_logsumexp(log_probs.float(), offsets)
                # Unknown labels have no candidates and a log probability of -inf.
                policy_sum = -(marginal.masked_fill(mask == 0, 0.0) * mask).sum()
                loss = policy_sum / policy_weight
            if value_count:
                predictions = self.policy.critic(prepared.reduced.cls).float()
                targets, valid = _prepare_value_targets(batch, self.device, self._gamma)
                value_sum = (predictions[valid] - targets[valid]).square().sum()
                loss = loss + self.config.value_coef * value_sum / value_count

        if policy_weight or value_count:
            if not bool(torch.isfinite(loss).item()):
                raise FloatingPointError("BC update has a non-finite loss and was discarded")
            self.scaler.scale(loss).backward()

        commit_history_updates(self._series_history, active, batch.windows, window_tokens)
        return policy_sum.detach()

    @torch.inference_mode()
    def evaluate(
        self,
        dataset: Iterable[ReplayGameChunk] | None = None,
    ) -> BCEvaluationMetrics:
        """Evaluate exact and partial replay labels without changing parameters."""
        self.policy.eval()
        self._series_history.clear()
        source = self.dataset if dataset is None else dataset
        accumulator = _BCEvaluationAccumulator.create(self.device)
        chunk_size = min(self.batch_decisions, self.config.max_chunk_size)
        active: ActiveGames = {}

        try:
            for batch in collate_bc_batches(source, chunk_size):
                if self.cancel_requested():
                    raise BCCancelled("Behavior-cloning evaluation was cancelled")
                (
                    prepared,
                    action_mask,
                    candidate_values,
                    candidate_offsets,
                    window_tokens,
                ) = self._prepare_model_inputs(batch, active)
                candidate_log_probs = self.policy.score_candidates(
                    prepared,
                    action_mask,
                    candidate_values,
                    candidate_offsets,
                    validated=True,
                ).float()
                value_predictions = self.policy.critic(prepared.reduced.cls).float()
                # Skip the diagnostic forward when CPU source rows prove no legality.
                # Device-backed sources keep the existing path without a new GPU sync.
                numerical = batch.observations.numerical
                if (
                    numerical.device.type != "cpu"
                    or not slot_legality_unknown(numerical)[batch.target_indices].all()
                ):
                    accumulator.add_legality(
                        self.policy.unmasked_first_slot_logits(prepared),
                        action_mask,
                        prepared.encoded.numerical,
                    )
                value_targets, value_mask = _prepare_value_targets(batch, self.device, self._gamma)
                masks = tuple(mask.to(self.device) for mask in label_masks(batch.label_kind))
                marginal_nll = -_ragged_logsumexp(candidate_log_probs, candidate_offsets)
                actions, log_probs, _, _ = self.policy.actor.greedy_reduced(
                    prepared.reduced, prepared.encoded, action_mask
                )
                accumulator.add(
                    exact_actions=batch.exact_action.to(self.device),
                    masks=masks,  # pyright: ignore[reportArgumentType]
                    marginal_nll=marginal_nll,
                    predicted=actions,
                    best_scores=log_probs,
                    team_preview=prepared.encoded.phase,
                )
                accumulator.add_value(value_predictions, value_targets, value_mask)
                commit_history_updates(self._series_history, active, batch.windows, window_tokens)

            metrics = accumulator.finalize()
        finally:
            self._series_history.clear()

        if metrics.non_finite_values:
            raise FloatingPointError("BC evaluation contains non-finite predictions or values")
        return metrics


__all__ = [
    "BCCancelled",
    "BCDecisionBatch",
    "BCEvaluationMetrics",
    "BCGameWindow",
    "BCTrainer",
    "collate_bc_batches",
]

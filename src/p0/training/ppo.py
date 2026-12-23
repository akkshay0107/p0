"""PPO loss computation and update loop."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from copy import deepcopy

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.amp import GradScaler

from p0.model.architecture_contract import HISTORY_WINDOW
from p0.model.policy import MemoryInputs, PolicyNet, PreparedDecision
from p0.model.structured_observation import StructuredObservation
from p0.training.config import PPOConfig
from p0.training.magnet import Magnet
from p0.training.series_history import pack_series_context
from p0.training.trajectory import PreparedTrajectory
from p0.training.utils import OptimizationPrecision, select_optimization_precision

MAX_HALVINGS = 12
KL_METRIC_INDEX = 4
_SUMMARY_METRICS = (
    "policy_loss",
    "value_loss",
    "normalized_entropy",
    "magnet_kl",
    "kl_divergence",
    "clip_fraction",
)


def magnet_kl_per_step(live_logits: torch.Tensor, magnet_logits: torch.Tensor) -> torch.Tensor:
    """Return reverse KL between masked two-slot action distributions."""
    live_log_probs = F.log_softmax(live_logits.float(), dim=-1)
    magnet_log_probs = F.log_softmax(magnet_logits.float(), dim=-1)
    live_probs = live_log_probs.exp()

    safe_live_log_probs = torch.where(live_probs > 0, live_log_probs, 0.0)
    safe_magnet_log_probs = torch.where(live_probs > 0, magnet_log_probs, 0.0)

    terms = live_probs * (safe_live_log_probs - safe_magnet_log_probs)
    return terms.sum(dim=-1).sum(dim=-1)


def compute_ppo_objective(
    current_log_probs: torch.Tensor,
    current_values: torch.Tensor,
    normalized_entropy: torch.Tensor,
    magnet_kl: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    config: PPOConfig,
    *,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-step total/policy/value losses, ratios, and log-ratios."""
    log_ratio = current_log_probs - old_log_probs
    ratio = torch.exp(log_ratio)

    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - config.clip_range, 1.0 + config.clip_range) * advantages
    policy_loss = -torch.min(unclipped, clipped)

    value_loss = F.mse_loss(current_values, returns, reduction="none")
    total = policy_loss + config.value_coef * value_loss + alpha * magnet_kl
    total = total - config.entropy_coef * normalized_entropy

    return total, policy_loss, value_loss, ratio, log_ratio


def _replay_inputs(
    policy: PolicyNet, episodes: Sequence[PreparedTrajectory]
) -> tuple[PreparedDecision, Tensor]:
    """Encode each fragment with its context but score only the new decisions."""
    device = policy.device
    observations = StructuredObservation.cat([ep.observations for ep in episodes])
    masks = torch.cat([ep.action_masks for ep in episodes])
    encoded = policy.encode(observations, masks)
    lengths = torch.tensor([ep.length for ep in episodes], device=device)
    contexts = torch.tensor([ep.context_length for ep in episodes], device=device)
    # Map loss rows to the packed inputs, skipping each game's context prefix.
    rows = sum(ep.length for ep in episodes)
    targets = torch.arange(rows, device=device) + torch.repeat_interleave(
        contexts.cumsum(0), lengths, output_size=rows
    )
    sizes = lengths + contexts
    starts = torch.repeat_interleave(sizes.cumsum(0) - sizes, lengths, output_size=rows)
    indices = targets[:, None] + torch.arange(-HISTORY_WINDOW, 0, device=device)
    history_mask = indices >= starts[:, None]
    history_tokens = encoded.local_history_token[indices.clamp_min(0)].masked_fill(
        ~history_mask.unsqueeze(-1), 0
    )
    current = encoded[targets]
    # PPO trains the resampler, not the stored histories. One detached tensor per
    # stored game keeps a game shared by several episodes summarized once.
    detached = {
        id(history): history.detach() for episode in episodes for history in episode.series_history
    }
    series_tokens, series_mask = pack_series_context(
        [[detached[id(history)] for history in episode.series_history] for episode in episodes],
        lengths,
        policy.series,
        current.tokens,
    )
    memory = MemoryInputs(
        series_tokens=series_tokens,
        series_mask=series_mask,
        history_tokens=history_tokens,
        history_mask=history_mask,
    )
    return policy.prepare(current, memory), masks[targets]


def _compute_magnet_logits(
    episodes: Sequence[PreparedTrajectory],
    magnet: Magnet,
    device: torch.device,
    precision: OptimizationPrecision,
) -> torch.Tensor:
    """Compute frozen-policy logits without retaining intermediate tensors."""
    actions = torch.cat([episode.actions for episode in episodes])
    with torch.inference_mode(), precision.autocast_context(device):
        prepared, masks = _replay_inputs(magnet.policy, episodes)
        logits = magnet.policy.action_logits(prepared, masks, actions)
    return logits.detach()


def _run_batched_ppo(
    episodes: list[PreparedTrajectory],
    policy: PolicyNet,
    config: PPOConfig,
    precision: OptimizationPrecision,
    alpha: float,
    magnet_logits: Tensor,
    *,
    verify_offset: int | None,
) -> tuple[Tensor, Tensor, int]:
    """Compute summed losses for one chunk. Verify predictions on the initial pass."""
    actions = torch.cat([ep.actions for ep in episodes])
    old_log_probs = torch.cat([ep.log_probs for ep in episodes])
    advantages = torch.cat([ep.advantages for ep in episodes])
    returns = torch.cat([ep.returns for ep in episodes])

    with precision.autocast_context(policy.device):
        prepared, masks = _replay_inputs(policy, episodes)
        out = policy.evaluate(prepared, masks, actions)
        if verify_offset is not None:
            _check_predictions("log probabilities", out.log_probs, old_log_probs, verify_offset)
            _check_predictions(
                "values", out.value, torch.cat([ep.values for ep in episodes]), verify_offset
            )
        magnet_kl = magnet_kl_per_step(out.logits, magnet_logits)
        step_loss, step_policy_loss, step_value_loss, ratio, log_ratio = compute_ppo_objective(
            out.log_probs,
            out.value,
            out.norm_entropy,
            magnet_kl,
            old_log_probs,
            advantages,
            returns,
            config,
            alpha=alpha,
        )

    total_loss = step_loss.sum()
    total_steps = int(step_loss.numel())

    with torch.no_grad():
        metrics = torch.stack(
            (
                step_policy_loss.sum(),
                step_value_loss.sum(),
                out.norm_entropy.sum(),
                magnet_kl.sum(),
                (log_ratio.float().expm1() - log_ratio.float()).sum(),
                ((ratio < 1 - config.clip_range) | (ratio > 1 + config.clip_range)).float().sum(),
            )
        )

    return total_loss, metrics, total_steps


@torch.no_grad()
def _check_predictions(name: str, replayed: Tensor, saved: Tensor, offset: int) -> None:
    """An unchanged policy must reproduce each decision before its first update."""
    # Batched inference and replay can use different reduction orders.
    if not bool(torch.isfinite(replayed).all() & torch.isfinite(saved).all()):
        raise FloatingPointError(f"Non-finite {name} in PPO replay starting at decision {offset}")
    match = torch.isclose(replayed.float(), saved.float(), rtol=1e-5, atol=1e-5)
    if bool(match.all()):
        return
    error = (replayed.float() - saved.float()).abs()
    index = int(error.masked_fill(match, -1).argmax())
    raise RuntimeError(
        f"PPO replay mismatch in {name} at decision {offset + index}: "
        f"saved={float(saved[index])}, replayed={float(replayed[index])}"
    )


def _chunks(episodes: list[PreparedTrajectory], config: PPOConfig):
    """Start a new running KL check at each batch boundary."""
    for start in range(0, len(episodes), config.batch_size):
        batch = episodes[start : start + config.batch_size]
        for i in range(0, len(batch), config.minibatch_size):
            yield i == 0, batch[i : i + config.minibatch_size]


@torch.no_grad()
def _proposal_kl(
    policy: PolicyNet,
    episodes: list[PreparedTrajectory],
    config: PPOConfig,
    precision: OptimizationPrecision,
) -> float:
    """Maximum running mean across the same groups as the gradient pass."""
    peak = 0.0
    total = 0.0
    count = 0
    for first, chunk in _chunks(episodes, config):
        if first:
            total = 0.0
            count = 0
        with precision.autocast_context(policy.device):
            prepared, masks = _replay_inputs(policy, chunk)
            out = policy.evaluate(prepared, masks, torch.cat([ep.actions for ep in chunk]))
        delta = out.log_probs.float() - torch.cat([ep.log_probs for ep in chunk])
        total += float((delta.expm1() - delta).sum())
        count += delta.numel()
        if not math.isfinite(total):
            raise FloatingPointError("Non-finite PPO proposal KL")
        peak = max(peak, total / count)
        if peak > config.target_kl:
            break
    return peak


@torch.no_grad()
def _try_step(
    policy: PolicyNet,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    measure_kl: Callable[[], float],
    target: float,
    *,
    first_pass: bool,
) -> tuple[float, int] | None:
    """Take one optimizer step. Only its displacement changes during backtracking."""
    params = [p for p in policy.parameters() if p.grad is not None]
    original = [p.clone() for p in params]
    # Adam moments advance once per accepted step, never once per trial.
    state = deepcopy(optimizer.state_dict())
    scale = scaler.state_dict()
    accepted = False
    try:
        scaler.step(optimizer)
        scaler.update()
        previous = int(optimizer.param_groups[0].get("ppo_halvings", 0))
        start = max(0, previous - 1) if first_pass else previous
        if start:
            for param, old in zip(params, original, strict=True):
                param.lerp_(old, 1.0 - 2.0**-start)
        # After one successful pass, an oversized proposal ends this window.
        for halves in range(start, MAX_HALVINGS + 1 if first_pass else start + 1):
            kl = measure_kl()
            if kl <= target:
                if not any(
                    not torch.equal(p, old) for p, old in zip(params, original, strict=True)
                ):
                    raise RuntimeError("PPO optimizer step did not change the policy")
                optimizer.param_groups[0]["ppo_halvings"] = halves
                accepted = True
                return kl, halves
            for param, old in zip(params, original, strict=True):
                param.lerp_(old, 0.5)
        return None
    finally:
        if not accepted:
            for param, old in zip(params, original, strict=True):
                param.copy_(old)
            optimizer.load_state_dict(state)
            scaler.load_state_dict(scale)


def ppo_update(
    episodes: list[PreparedTrajectory],
    policy: PolicyNet,
    magnet: Magnet,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    config: PPOConfig,
    episode: int,
    alpha: float,
) -> dict[str, float | int]:
    """Give every fresh decision one loss per pass, with one step for the whole window."""
    if not episodes:
        raise ValueError("PPO update requires at least one prepared trajectory")
    policy.train()
    precision = select_optimization_precision(config.enable_optim, policy.device)
    decisions = sum(ep.length for ep in episodes)
    # The order is fixed across passes. Score the frozen reference once per chunk.
    chunks = [
        (first, rows, _compute_magnet_logits(rows, magnet, policy.device, precision))
        for first, rows in _chunks(episodes, config)
    ]
    totals = torch.zeros(6, device=policy.device)
    grad_sum = 0.0
    updates = 0
    peak_kl = 0.0
    halvings = 0

    def measure_kl() -> float:
        return _proposal_kl(policy, episodes, config, precision)

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(config.ppo_epochs):
        metrics = torch.zeros_like(totals)
        offset = 0
        running_kl = 0.0
        count = 0
        try:
            for first, chunk, reference in chunks:
                if first:
                    running_kl = 0.0
                    count = 0
                loss, summary, rows = _run_batched_ppo(
                    chunk,
                    policy,
                    config,
                    precision,
                    alpha,
                    reference,
                    verify_offset=offset if epoch == 0 else None,
                )
                if not bool(torch.isfinite(loss) & torch.isfinite(summary).all()):
                    raise FloatingPointError(f"Non-finite PPO loss or metrics at decision {offset}")
                count += rows
                running_kl += float(summary[KL_METRIC_INDEX])
                if running_kl / count > config.target_kl:
                    raise RuntimeError(
                        f"PPO replay exceeded KL limit before step at decision {offset}"
                    )
                scaler.scale(loss / decisions).backward()
                metrics += summary
                offset += rows
            if offset != decisions:
                raise RuntimeError(f"PPO scored {offset} of {decisions} decisions")
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), config.max_grad_norm, error_if_nonfinite=True
            )
            result = _try_step(
                policy, optimizer, scaler, measure_kl, config.target_kl, first_pass=epoch == 0
            )
            if result is None:
                break
            observed, halvings = result
            peak_kl = max(peak_kl, observed)
            updates += 1
            totals += metrics
            grad_sum += float(norm)
        finally:
            optimizer.zero_grad(set_to_none=True)

    if not updates:
        raise RuntimeError(
            f"PPO episode {episode} made no optimizer update within KL limit {config.target_kl}"
        )
    means = (totals / (updates * decisions)).tolist()
    return {
        **dict(zip(_SUMMARY_METRICS, means, strict=True)),
        "grad_norm": grad_sum / updates,
        "explained_variance": episodes[0].explained_variance,
        "optimizer_updates": updates,
        "post_step_peak_kl": peak_kl,
        "step_halvings": halvings,
    }

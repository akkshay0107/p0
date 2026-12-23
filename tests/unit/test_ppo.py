"""Tests for PPO objective updates and series-context gradients."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from p0.model.architecture_contract import HISTORY_WINDOW
from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.policy import MemoryInputs
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import StructuredObservation
from p0.training.config import PPOConfig
from p0.training.magnet import Magnet
from p0.training.ppo import (
    MAX_HALVINGS,
    _replay_inputs,
    _try_step,
    compute_ppo_objective,
    magnet_kl_per_step,
    ppo_update,
)
from p0.training.trajectory import (
    CollectedTrajectory,
    PreparedTrajectory,
    prepare_trajectory_batches,
)


class TestPPO:
    def test_stale_row_prevents_step_and_discards_earlier_gradients(self) -> None:
        torch.manual_seed(5)
        policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
        obs = StructuredObservation.empty_batch(1)
        mask = torch.ones((1, 2, 49), dtype=torch.bool)
        actions = torch.tensor([[1, 2]])
        with torch.no_grad():
            memory = MemoryInputs.empty(1, policy.d_model, policy.device, torch.float32)
            prepared = policy.prepare(policy.encode(obs, mask), memory)
            baseline = policy.evaluate(prepared, mask, actions)

        first = PreparedTrajectory(
            observations=obs,
            action_masks=mask,
            actions=actions,
            log_probs=baseline.log_probs,
            length=1,
            series_history=(),
            returns=baseline.value - 1,
            advantages=torch.zeros(1),
            explained_variance=0.0,
            truncated=False,
            values=baseline.value,
        )
        # The first chunk has zero KL.
        # The second has ratio 2, pushing the mean to (1 - log(2)) / 2.
        rejected = replace(first, log_probs=baseline.log_probs - math.log(2))
        accepted = replace(first, returns=baseline.value + 1)
        config = PPOConfig(seed=5, batch_size=2, minibatch_size=1, ppo_epochs=1, target_kl=0.01)
        bias = policy.critic.net[-1].bias
        assert isinstance(bias, torch.nn.Parameter)
        gradients: list[float] = []

        def record_gradient(parameter: torch.Tensor) -> None:
            assert parameter.grad is not None
            gradients.append(parameter.grad.item())

        before = bias.detach().clone()
        with (
            bias.register_post_accumulate_grad_hook(record_gradient),
            pytest.raises(RuntimeError, match="replay mismatch in log probabilities at decision 1"),
        ):
            ppo_update(
                [first, rejected, accepted],
                policy,
                Magnet(policy),
                torch.optim.SGD(policy.parameters(), lr=1e-3),
                torch.amp.GradScaler("cpu", enabled=False),
                config,
                episode=0,
                alpha=0.0,
            )

        # The first row contributed a third of the full-window loss. Reject
        # the entire window before the corrupt row can contribute a gradient.
        assert gradients == pytest.approx([1 / 3])
        torch.testing.assert_close(bias, before, atol=0, rtol=0)
        assert all(p.grad is None for p in policy.parameters())

    def test_chunking_preserves_full_window_update_and_input_order(self) -> None:
        torch.manual_seed(3)
        policy = build_policy(
            ModelConfig(d_model=32, nhead=4, reducer_layers=1, dim_feedforward=64),
            default_runtime_resources(),
        )
        collected = [
            CollectedTrajectory(
                observations=StructuredObservation.empty_batch(1),
                action_masks=torch.ones((1, 2, 49), dtype=torch.bool),
                actions=torch.tensor([[1, 2]], dtype=torch.long),
                log_probs=torch.zeros(1),
                values=torch.zeros(1),
                rewards=torch.tensor([float(index - 3)]),
                dones=torch.ones(1),
                length=1,
                bootstrap_value=0.0,
                series_history=(),
            )
            for index in range(7)
        ]
        prepared = prepare_trajectory_batches(
            collected, torch.device("cpu"), gamma=0.99, gae_lambda=0.95
        )
        with torch.no_grad():
            decision, masks = _replay_inputs(policy, prepared[:1])
            prediction = policy.evaluate(decision, masks, prepared[0].actions)
        prepared = [
            replace(ep, log_probs=prediction.log_probs, values=prediction.value) for ep in prepared
        ]
        reference = deepcopy(policy)
        original_order = tuple(id(trajectory) for trajectory in prepared)
        config = PPOConfig(
            num_episodes=20,
            n_envs=1,
            rollout_steps=1,
            batch_size=3,
            minibatch_size=2,
            ppo_epochs=1,
            target_kl=1.0e9,
            enable_optim=False,
        )

        stats = ppo_update(
            prepared,
            policy,
            Magnet(policy),
            torch.optim.SGD(policy.parameters(), lr=1e-3),
            torch.amp.GradScaler("cpu", enabled=False),
            config,
            episode=0,
            alpha=0.0,
        )

        whole = ppo_update(
            prepared,
            reference,
            Magnet(reference),
            torch.optim.SGD(reference.parameters(), lr=1e-3),
            torch.amp.GradScaler("cpu", enabled=False),
            replace(config, batch_size=7, minibatch_size=7),
            episode=0,
            alpha=0.0,
        )
        assert stats["optimizer_updates"] == whole["optimizer_updates"] == 1
        for actual, expected in zip(policy.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)
        assert tuple(id(trajectory) for trajectory in prepared) == original_order

    def test_ppo_recomputes_prior_game_series_context_with_live_gradients(self) -> None:
        """Verify PPO updates the live series resampler from detached prior-game histories."""
        torch.manual_seed(4)
        policy = build_policy(
            ModelConfig(d_model=32, nhead=4, reducer_layers=1, dim_feedforward=64),
            default_runtime_resources(),
        )
        history = torch.randn(3, policy.d_model, requires_grad=True)
        length = 2
        trajectory = CollectedTrajectory(
            observations=StructuredObservation.empty_batch(length),
            action_masks=torch.ones((length, 2, 49), dtype=torch.bool),
            actions=torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
            log_probs=torch.zeros(length),
            values=torch.zeros(length),
            rewards=torch.tensor([0.0, 1.0]),
            dones=torch.ones(length),
            length=length,
            bootstrap_value=0.0,
            series_history=(history,),
        )
        prepared = prepare_trajectory_batches(
            [trajectory], torch.device("cpu"), gamma=0.99, gae_lambda=0.95
        )
        with torch.no_grad():
            decision, masks = _replay_inputs(policy, prepared)
            prediction = policy.evaluate(decision, masks, trajectory.actions)
        prepared = [replace(prepared[0], log_probs=prediction.log_probs, values=prediction.value)]
        optimizer = torch.optim.SGD(policy.parameters(), lr=1e-3)
        magnet = Magnet(policy)
        config = PPOConfig(
            num_episodes=20,
            n_envs=1,
            rollout_steps=1,
            batch_size=1,
            minibatch_size=1,
            ppo_epochs=1,
            target_kl=1.0e9,
            enable_optim=False,
        )
        before = {
            name: parameter.detach().clone() for name, parameter in policy.series.named_parameters()
        }

        ppo_update(
            prepared,
            policy,
            magnet,
            optimizer,
            torch.amp.GradScaler("cpu", enabled=False),
            config,
            episode=0,
            alpha=0.0,
        )

        assert all(torch.isfinite(parameter).all() for parameter in policy.series.parameters())
        assert any(
            not torch.equal(before[name], parameter)
            for name, parameter in policy.series.named_parameters()
        )
        assert history.grad is None

    def test_ppo_objective_weights_each_row_independently(self) -> None:
        """Verify distinct rows keep their own clipping, value, entropy and Magnet terms."""
        config = PPOConfig(clip_range=0.2, value_coef=0.5, entropy_coef=0.1)
        total, policy, value, ratio, log_ratio = compute_ppo_objective(
            torch.log(torch.tensor([2.0, 0.5, 1.5])),
            torch.tensor([0.0, 3.0, 0.5]),
            torch.tensor([0.5, 0.25, 1.0]),
            torch.tensor([0.1, 0.2, 0.4]),
            torch.zeros(3),
            torch.tensor([1.0, 2.0, -2.0]),
            torch.tensor([1.0, 1.0, 2.0]),
            config,
            alpha=0.5,
        )

        assert ratio.tolist() == pytest.approx([2.0, 0.5, 1.5])
        assert log_ratio.tolist() == pytest.approx([math.log(2.0), math.log(0.5), math.log(1.5)])
        # Row 0 clips high (-1.2), row 1 keeps the unclipped lower bound (-1.0), and row 2 keeps
        # the unclipped pessimistic branch for a negative advantage (3.0).
        assert policy.tolist() == pytest.approx([-1.2, -1.0, 3.0])
        assert value.tolist() == pytest.approx([1.0, 4.0, 2.25])
        # policy + 0.5 * value + 0.5 * magnet_kl - 0.1 * entropy
        assert total.tolist() == pytest.approx([-0.7, 1.075, 4.225])

    def test_magnet_kl_is_exactly_zero_for_single_action_masks(self) -> None:
        """Verify -inf padding contributes no 0 * inf NaN and real divergence is still measured."""
        inf = float("inf")
        live = torch.tensor(
            [
                [[0.0, -inf, -inf], [2.0, -inf, -inf]],
                [[0.0, 0.0, -inf], [0.0, 0.0, -inf]],
            ]
        )
        magnet = torch.tensor(
            [
                [[5.0, -inf, -inf], [-1.0, -inf, -inf]],
                [[0.0, math.log(3.0), -inf], [0.0, math.log(3.0), -inf]],
            ]
        )

        kl = magnet_kl_per_step(live, magnet)

        assert kl[0].item() == 0.0
        # Each slot is 0.5 * log(0.5 / 0.25) + 0.5 * log(0.5 / 0.75) = 0.5 * log(4 / 3).
        assert kl[1].item() == pytest.approx(math.log(4.0 / 3.0))

    @pytest.mark.parametrize(
        ("ratio", "advantage", "expected_policy"),
        (
            (0.5, 2.0, -1.0),
            (0.8, 2.0, -1.6),
            (1.0, 2.0, -2.0),
            (1.2, 2.0, -2.4),
            (1.5, 2.0, -2.4),
            (0.5, -2.0, 1.6),
            (0.8, -2.0, 1.6),
            (1.0, -2.0, 2.0),
            (1.2, -2.0, 2.4),
            (1.5, -2.0, 3.0),
        ),
    )
    def test_ppo_clipping_respects_advantage_sign(
        self, ratio: float, advantage: float, expected_policy: float
    ) -> None:
        config = PPOConfig(clip_range=0.2, value_coef=0.0, entropy_coef=0.0)
        total, policy, value, actual_ratio, log_ratio = compute_ppo_objective(
            torch.tensor([math.log(ratio)]),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.tensor([advantage]),
            torch.zeros(1),
            config,
            alpha=0.0,
        )

        assert policy.item() == pytest.approx(expected_policy)
        assert total.item() == pytest.approx(expected_policy)
        assert value.item() == 0.0
        assert actual_ratio.item() == pytest.approx(ratio)
        assert log_ratio.item() == pytest.approx(math.log(ratio))

    @pytest.mark.parametrize(
        ("value_coef", "entropy_coef", "alpha", "expected_total"),
        (
            (0.0, 0.0, 0.0, -2.0),
            (0.5, 0.0, 0.0, 0.0),
            (0.0, 0.2, 0.0, -2.1),
            (0.0, 0.0, 0.3, -1.7),
            (0.5, 0.2, 0.3, 0.2),
        ),
    )
    def test_ppo_loss_terms_have_the_expected_sign_and_weight(
        self, value_coef: float, entropy_coef: float, alpha: float, expected_total: float
    ) -> None:
        config = PPOConfig(value_coef=value_coef, entropy_coef=entropy_coef)
        total, policy, value, _, _ = compute_ppo_objective(
            torch.zeros(1),
            torch.tensor([3.0]),
            torch.tensor([0.5]),
            torch.ones(1),
            torch.zeros(1),
            torch.tensor([2.0]),
            torch.ones(1),
            config,
            alpha=alpha,
        )

        assert policy.item() == -2.0
        assert value.item() == 4.0
        assert total.item() == pytest.approx(expected_total, abs=1e-6)


def test_packed_fragments_reproduce_per_decision_memory_and_gradients():
    torch.manual_seed(34)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    fragments = []
    for prefix, length in [(3, 2), (0, 1), (HISTORY_WINDOW, 2)]:
        obs = StructuredObservation.empty_batch(prefix + length)
        obs.numerical.normal_(std=0.1)
        obs.numerical.requires_grad_()
        fragments.append(
            CollectedTrajectory(
                observations=obs,
                action_masks=torch.ones((prefix + length, 2, 49), dtype=torch.bool),
                actions=torch.tensor([[1, 2]] * length),
                log_probs=torch.zeros(length),
                values=torch.zeros(length),
                rewards=torch.zeros(length),
                dones=torch.zeros(length),
                length=length,
                bootstrap_value=0.5,
                series_history=(),
            )
        )
    batch = prepare_trajectory_batches(fragments, policy.device, gamma=0.99, gae_lambda=0.95)
    packed, masks = _replay_inputs(policy, batch)
    out = policy.evaluate(packed, masks, torch.cat([f.actions for f in batch]))
    expected = []
    for f in batch:
        enc = policy.encode(f.observations, f.action_masks)
        for i, action in enumerate(f.actions):
            row = f.context_length + i
            prior = enc.local_history_token[max(0, row - HISTORY_WINDOW) : row]
            memory = MemoryInputs.empty(1, policy.d_model, policy.device, torch.float32)
            if len(prior):
                memory.history_tokens[0, -len(prior) :] = prior
                memory.history_mask[0, -len(prior) :] = True
            decision = policy.prepare(enc[row : row + 1], memory)
            expected.append(policy.evaluate(decision, f.action_masks[row : row + 1], action[None]))
    torch.testing.assert_close(out.log_probs, torch.cat([e.log_probs for e in expected]))
    values = torch.cat([e.value for e in expected])
    torch.testing.assert_close(out.value, values)
    inputs = [f.observations.numerical for f in batch]
    actual_grad = torch.autograd.grad(out.value.sum(), inputs)
    reference_grad = torch.autograd.grad(values.sum(), inputs)
    assert reference_grad[0][:3].abs().sum() > 0
    for actual, reference in zip(actual_grad, reference_grad, strict=True):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("reject", [False, True])
def test_backtracking_advances_adam_once_or_restores_everything(reject):
    torch.manual_seed(42)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    bias = policy.critic.net[-1].bias
    assert isinstance(bias, torch.nn.Parameter)
    optimizer = torch.optim.AdamW([bias], lr=0.01)
    scaler = torch.amp.GradScaler("cpu")
    # Start with non-empty moments and an active scaler.
    scaler.scale(bias.sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    original = bias.detach().clone()
    initial_state = deepcopy(optimizer.state_dict())
    initial_scale = scaler.state_dict()
    scaler.scale(-bias.sum()).backward()
    scaler.unscale_(optimizer)
    attempts = []

    def measure():
        attempts.append(bias.detach().clone())
        return 0.02 if reject or len(attempts) < 3 else 0.005

    result = _try_step(policy, optimizer, scaler, measure, 0.01, first_pass=True)
    assert not torch.equal(attempts[0], original)
    for proposal, previous in zip(attempts[1:], attempts[:-1], strict=True):
        torch.testing.assert_close(proposal, (previous + original) * 0.5)
    if reject:
        assert result is None
        assert len(attempts) == MAX_HALVINGS + 1
        torch.testing.assert_close(bias, original, rtol=0, atol=0)
        torch.testing.assert_close(optimizer.state_dict(), initial_state, rtol=0, atol=0)
        assert scaler.state_dict() == initial_scale
    else:
        assert result == (0.005, 2)
        torch.testing.assert_close(bias, original + 0.25 * (attempts[0] - original))
        assert optimizer.state[bias]["step"].item() == 2
        assert scaler.state_dict()["_growth_tracker"] == initial_scale["_growth_tracker"] + 1


@pytest.mark.parametrize("corruption", ["value", "probability", "proposal", "gradient"])
def test_unsafe_window_fails_without_changing_training_state(monkeypatch, corruption):
    torch.manual_seed(1)
    policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.001)
    obs = StructuredObservation.empty_batch(2)
    masks = torch.ones((2, 2, 49), dtype=torch.bool)
    with torch.no_grad():
        prepared = policy.prepare(
            policy.encode(obs, masks),
            MemoryInputs.empty(2, policy.d_model, policy.device, torch.float32),
        )
        out = policy.act(prepared, masks)
    # Two independent games with one decision each. A single stale row
    # can pass the mean KL check even though it is not reproducible.
    rows = [
        CollectedTrajectory(
            obs[i : i + 1],
            masks[i : i + 1],
            out.actions[i : i + 1],
            out.log_probs[i : i + 1],
            out.value[i : i + 1],
            torch.tensor([float(i)]),
            torch.ones(1),
            1,
            0.0,
            (),
        )
        for i in range(2)
    ]
    batch = prepare_trajectory_batches(rows, policy.device, gamma=0.99, gae_lambda=0.95)
    if corruption == "value":
        batch[1].values.add_(0.001)
        error = "replay mismatch in values at decision 1"
    elif corruption == "probability":
        batch[1].log_probs.add_(0.001)
        error = "replay mismatch in log probabilities at decision 1"
    elif corruption == "gradient":
        bias = policy.critic.net[-1].bias
        assert isinstance(bias, torch.nn.Parameter)
        bias.register_hook(lambda grad: grad.fill_(float("inf")))
        error = "non-finite"
    else:
        monkeypatch.setattr("p0.training.ppo._proposal_kl", lambda *args: 0.02)
        error = "no optimizer update"
    before = deepcopy(policy.state_dict())
    with pytest.raises(RuntimeError, match=error):
        ppo_update(
            batch,
            policy,
            Magnet(policy),
            optimizer,
            torch.amp.GradScaler("cpu", enabled=False),
            PPOConfig(minibatch_size=1),
            episode=1,
            alpha=0.0,
        )
    torch.testing.assert_close(policy.state_dict(), before, rtol=0, atol=0)
    assert not optimizer.state
    assert all(p.grad is None for p in policy.parameters())

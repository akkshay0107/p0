"""
Policy network: fixed memory reducer, fused token encoder, and the 49-action joint heads.

Defines ActorPolicy (stateless action sampling/scoring with sequential joint-action masks)
and PolicyNet (full actor+critic model). Shared by live play, rollouts, and behaviour-cloning
candidate scoring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical

from p0.battle.actions import (
    ACT_SIZE,
    FORCED_ACTION,
    MEGA_FORCED_ACTION,
    MEGA_MOVE_END,
    MEGA_MOVE_START,
    MOVE_END,
    MOVE_START,
    PASS_ACTION,
    SWITCH_START,
)
from p0.model.architecture_contract import (
    HISTORY_WINDOW,
    SELF_TARGET_SENTINEL,
    SERIES_SLOTS,
)
from p0.model.cls_reducer import MemoryReducer, ReducerOutput
from p0.model.config import ModelConfig
from p0.model.fused_token_encoder import FusedTokenEncoder
from p0.model.resources import RuntimeResources
from p0.model.series_context import DynamicSeriesResampler
from p0.model.structured_observation import (
    ALLY_POKE_TOKENS,
    NUM_IDX_ORIG_IDX_RATIO,
    TARGET_SEQ_INDICES,
    TEAM_SIZE,
    StructuredObservation,
    is_teampreview,
)
from p0.model.swiglu_encoder import (
    MODEL_INIT_STD,
    SwiGLUTransformerEncoder,
    initialize_module,
)

# Only these entities are ever pointed at: the 6 allies (switch/TP/ally targets)
# and the 2 opponent actives (move targets). Opponent bench rows get no keys.
N_KEY_ENTITIES = TEAM_SIZE + 2

TP_START = 0
TP_END = TEAM_SIZE**2


@dataclass(frozen=True, slots=True)
class EncodedObs:
    tokens: Tensor
    aux: Tensor
    numerical: Tensor
    phase: Tensor
    local_history_token: Tensor

    def __post_init__(self) -> None:
        batch_shape = self.tokens.shape[:-2]
        if self.phase.shape != batch_shape or self.phase.dtype != torch.bool:
            raise ValueError("phase must be a boolean tensor matching the encoded batch shape")
        if self.local_history_token.shape != (*batch_shape, self.tokens.size(-1)):
            raise ValueError("local_history_token must match the encoded batch and model width")

    def __getitem__(self, index) -> EncodedObs:
        return EncodedObs(
            tokens=self.tokens[index],
            aux=self.aux[index],
            numerical=self.numerical[index],
            phase=self.phase[index],
            local_history_token=self.local_history_token[index],
        )


@dataclass(frozen=True, slots=True)
class MemoryInputs:
    """Immutable series and battle-history inputs for one policy batch."""

    series_tokens: Tensor
    series_mask: Tensor
    history_tokens: Tensor
    history_mask: Tensor

    @classmethod
    def empty(
        cls,
        batch_size: int,
        d_model: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> MemoryInputs:
        if type(batch_size) is not int or batch_size < 0:
            raise ValueError("batch_size must be a non-negative integer")
        return cls(
            series_tokens=torch.zeros(
                (batch_size, SERIES_SLOTS, d_model), device=device, dtype=dtype
            ),
            series_mask=torch.zeros((batch_size, SERIES_SLOTS), device=device, dtype=torch.bool),
            history_tokens=torch.zeros(
                (batch_size, HISTORY_WINDOW, d_model), device=device, dtype=dtype
            ),
            history_mask=torch.zeros((batch_size, HISTORY_WINDOW), device=device, dtype=torch.bool),
        )


class PreparedDecision(NamedTuple):
    """Encoded observation and memory-aware readout for one policy decision."""

    encoded: EncodedObs
    reduced: ReducerOutput


class ActOutput(NamedTuple):
    """
    Outputs for one action decision.

    value is predicted from the reducer readout. history_token is the
    pre-memory summary saved for subsequent turns.
    """

    actions: Tensor
    log_probs: Tensor
    value: Tensor
    history_token: Tensor


class EvalOutput(NamedTuple):
    """Outputs for evaluating an existing action decision."""

    log_probs: Tensor
    entropy: Tensor
    norm_entropy: Tensor
    value: Tensor
    history_token: Tensor
    logits: Tensor


class SharedPointerKeys(NamedTuple):
    """Query-independent entity keys shared by both action slots."""

    ally_keys: Tensor
    orig_ids: Tensor
    tp_pair_keys: Tensor


class MovePointerKeys(NamedTuple):
    """Move-target keys for one action slot."""

    move_keys: Tensor
    mega_move_keys: Tensor


def _require_matching_batch(reduced: ReducerOutput, enc: EncodedObs) -> None:
    """Reject a reduced batch that was not produced from these observations."""
    if reduced.cls.size(0) != enc.tokens.size(0):
        raise ValueError(
            f"Reduced batch of {reduced.cls.size(0)} does not match "
            f"{enc.tokens.size(0)} encoded observations"
        )


def _distribution_statistics(logits: Tensor) -> tuple[Tensor, Tensor]:
    """Return masked log probabilities and finite entropy for one action slot."""
    logits_fp32 = logits.float()
    log_probs = F.log_softmax(logits_fp32, dim=-1)
    finite = torch.isfinite(log_probs)
    probabilities = torch.where(finite, log_probs.exp(), 0.0)
    entropy = -(probabilities * torch.where(finite, log_probs, 0.0)).sum(-1)
    return log_probs, entropy


class ValueHead(nn.Module):
    """Linear critic over the normalized Transformer readout."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.RMSNorm(d_model),
            nn.Linear(d_model, 1),
        )
        initialize_module(self)

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z).squeeze(-1)


class ActorPolicy(nn.Module):
    """Stateless actor policy path using the fixed memory reducer."""

    target_entity_indices: Tensor
    ally_poke_entities: Tensor
    ally_token_pos: Tensor
    all_a: Tensor

    def __init__(
        self,
        d_model: int,
        nhead: int,
        nlayer: int,
        act_size: int,
        dim_feedforward: int = 2048,
    ) -> None:
        super().__init__()
        self.act_size = act_size
        self.d_model = d_model
        self.d_k = d_model // 4

        self.reducer = MemoryReducer(
            d_model=d_model,
            nhead=nhead,
            nlayer=nlayer,
            dim_feedforward=dim_feedforward,
        )

        self.w_k_entity = nn.Linear(d_model, self.d_k)
        self.w_k_move = nn.Linear(d_model, self.d_k)
        self.entity_key_norm = nn.RMSNorm(self.d_k)

        # fused query projector for the 4 query types
        # switch, move, pass, and team preview, with mega reusing the move query
        self.q_proj1 = nn.Linear(d_model + self.d_k, 4 * self.d_k)
        self.q_proj2 = nn.Linear(d_model + 2 * self.d_k, 4 * self.d_k)

        self.move_target_proj = nn.Sequential(
            nn.Linear(2 * self.d_k, self.d_k),
            nn.RMSNorm(self.d_k),
        )
        self.tp_pair_proj = nn.Sequential(
            nn.Linear(self.d_k, self.d_k),
            nn.RMSNorm(self.d_k),
        )

        self.mega_emb = nn.Parameter(torch.empty(self.d_k))
        self.pass_key = nn.Parameter(torch.empty(self.d_k))
        self.struggle_key = nn.Parameter(torch.empty(self.d_k))
        self.target_self_key = nn.Parameter(torch.empty(self.d_k))
        self.tp_lead_role = nn.Parameter(torch.empty(self.d_k))
        self.tp_back_role = nn.Parameter(torch.empty(self.d_k))

        # Entity keys are emitted as the first twelve outputs of the reducer;
        # the learned self key is appended after the real target entities.
        target_entities = [
            N_KEY_ENTITIES if t == SELF_TARGET_SENTINEL else t for t in TARGET_SEQ_INDICES
        ]
        self.register_buffer(
            "target_entity_indices", torch.tensor(target_entities, dtype=torch.long)
        )
        self.register_buffer(
            "ally_poke_entities",
            torch.tensor(ALLY_POKE_TOKENS, dtype=torch.long),
        )
        self.register_buffer("ally_token_pos", torch.tensor(ALLY_POKE_TOKENS, dtype=torch.long))
        self.register_buffer("all_a", torch.arange(TP_END, dtype=torch.long))

        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        initialize_module(self)
        for key in (
            self.mega_emb,
            self.pass_key,
            self.struggle_key,
            self.target_self_key,
            self.tp_lead_role,
            self.tp_back_role,
        ):
            nn.init.normal_(key, std=MODEL_INIT_STD)

    def _compute_keys(self, tokens_ctx: Tensor) -> Tensor:
        k_entity = self.entity_key_norm(self.w_k_entity(tokens_ctx[:, :N_KEY_ENTITIES]))
        k_self = self.target_self_key.expand(tokens_ctx.size(0), 1, -1)
        return torch.cat([k_entity, k_self], dim=1)

    def _first_pointer(
        self,
        z: Tensor,
        shared: SharedPointerKeys,
        moves: MovePointerKeys,
        phase: Tensor,
    ) -> Tensor:
        """Build and score the first-slot phase-aware query."""
        decision_owner = torch.where(
            phase.unsqueeze(-1),
            self.tp_lead_role.unsqueeze(0),
            shared.ally_keys[:, 0],
        )
        query = self.q_proj1(torch.cat([z, decision_owner], dim=-1))
        return self._compute_pointer_logits(query, shared, moves, phase)

    def _compute_second_pointer_query(
        self,
        z: Tensor,
        ally_keys: Tensor,
        phase: Tensor,
        ctx_a1: Tensor,
    ) -> Tensor:
        """Build the second-slot query conditioned on the selected first action."""
        decision_owner = torch.where(
            phase.unsqueeze(-1),
            self.tp_back_role.unsqueeze(0),
            ally_keys[:, 1],
        )
        return self.q_proj2(torch.cat([z, decision_owner, ctx_a1], dim=-1))

    def _compute_shared_pointer_keys(
        self,
        k_entity_extended: Tensor,
        numerical: Tensor,
    ) -> SharedPointerKeys:
        """Build switch indices and preview keys once for an observation batch."""
        k_ally = k_entity_extended[:, self.ally_poke_entities, :]
        orig_ids = torch.round(
            numerical[:, self.ally_token_pos, NUM_IDX_ORIG_IDX_RATIO] * TEAM_SIZE
        ).long()
        orig_ids = torch.where(orig_ids > 0, orig_ids, self.act_size)
        tp_pair_keys_grid = (k_ally.unsqueeze(2) + k_ally.unsqueeze(1)) / math.sqrt(2.0)
        tp_pair_keys = self.tp_pair_proj(
            tp_pair_keys_grid.reshape(k_ally.size(0), TP_END, self.d_k)
        )
        return SharedPointerKeys(k_ally, orig_ids, tp_pair_keys)

    def _compute_move_pointer_keys(
        self,
        k_entity_extended: Tensor,
        aux_moves: Tensor,
    ) -> MovePointerKeys:
        """Project one slot's move-target keys before expanding BC candidates."""
        B = k_entity_extended.size(0)
        k_moves = self.w_k_move(aux_moves)
        k_targets = k_entity_extended[:, self.target_entity_indices, :]
        # Broadcast grids remain views until concatenation materializes
        # each combined move-target record once.
        k_moves_grid = k_moves.unsqueeze(2).expand(-1, -1, 5, -1)
        k_targets_grid = k_targets.unsqueeze(1).expand(-1, 4, -1, -1)

        move_action_keys = self.move_target_proj(
            torch.cat([k_moves_grid, k_targets_grid], dim=-1).reshape(B, 20, 2 * self.d_k)
        )
        k_mega_moves_grid = (k_moves + self.mega_emb).unsqueeze(2).expand(-1, -1, 5, -1)
        mega_action_keys = self.move_target_proj(
            torch.cat([k_mega_moves_grid, k_targets_grid], dim=-1).reshape(B, 20, 2 * self.d_k)
        )
        return MovePointerKeys(move_action_keys, mega_action_keys)

    def _compute_pointer_logits(
        self,
        q_all: Tensor,
        shared: SharedPointerKeys,
        moves: MovePointerKeys,
        phase: Tensor,
    ) -> Tensor:
        """Score a query against already-projected action keys."""
        pointer_scale = math.sqrt(self.d_k)
        q_switch, q_move, q_pass, q_tp = torch.split(q_all, self.d_k, dim=-1)

        # One scratch column past the action count absorbs switch scatter for empty
        # ally rows (orig ratio 0), which would otherwise land on the pass slot.
        logits = torch.zeros((q_all.size(0), self.act_size + 1), device=q_all.device)
        logits[:, PASS_ACTION] = ((q_pass * self.pass_key).sum(dim=-1) / pointer_scale).to(
            logits.dtype
        )
        switch_scores = torch.einsum("bd,bnd->bn", q_switch, shared.ally_keys) / pointer_scale
        logits.scatter_(1, shared.orig_ids, switch_scores.to(logits.dtype))

        move_scores = torch.einsum("bd,bnd->bn", q_move, moves.move_keys) / pointer_scale
        logits[:, MOVE_START:MOVE_END] = move_scores.to(logits.dtype)

        mega_scores = torch.einsum("bd,bnd->bn", q_move, moves.mega_move_keys) / pointer_scale

        logits[:, MEGA_MOVE_START:MEGA_MOVE_END] = mega_scores.to(logits.dtype)

        mega_struggle_key = self.struggle_key + self.mega_emb
        logits[:, MEGA_FORCED_ACTION] = (
            (q_move * mega_struggle_key).sum(dim=-1) / pointer_scale
        ).to(logits.dtype)

        logits[:, FORCED_ACTION] = ((q_move * self.struggle_key).sum(dim=-1) / pointer_scale).to(
            logits.dtype
        )

        tp_scores = torch.einsum("bd,bnd->bn", q_tp, shared.tp_pair_keys) / pointer_scale
        logits[:, TP_START:TP_END] = torch.where(
            phase.unsqueeze(-1), tp_scores, logits[:, TP_START:TP_END]
        ).to(logits.dtype)
        return logits[:, : self.act_size]

    def _select_action_keys(
        self,
        shared: SharedPointerKeys,
        moves: MovePointerKeys,
        actions: Tensor,
        phase: Tensor,
        batch_indices: Tensor,
    ) -> Tensor:
        """Select first-slot context keys without materializing an action table."""
        batch_size = actions.size(0)
        key = self.pass_key.unsqueeze(0).expand(batch_size, -1)

        # Switching uses roster IDs even though entity rows put active Pokemon first.
        switch_indices = (shared.orig_ids - SWITCH_START).clamp_max(TEAM_SIZE)
        switch_keys = shared.ally_keys.new_zeros(
            (shared.ally_keys.size(0), TEAM_SIZE + 1, self.d_k)
        ).scatter(1, switch_indices.unsqueeze(-1).expand_as(shared.ally_keys), shared.ally_keys)

        for start, end, keys in (
            (SWITCH_START, MOVE_START, switch_keys[:, :TEAM_SIZE]),
            (MOVE_START, MOVE_END, moves.move_keys),
            (MEGA_MOVE_START, MEGA_MOVE_END, moves.mega_move_keys),
        ):
            selected = (actions >= start) & (actions < end)
            index = (actions - start).clamp(0, end - start - 1)
            key = torch.where(selected[:, None], keys[batch_indices, index], key)

        tp = phase & (actions < TP_END)
        tp_index = actions.clamp(0, TP_END - 1)
        tp_key = shared.tp_pair_keys[batch_indices, tp_index]
        key = torch.where(tp[:, None], tp_key, key)

        mega_struggle = actions == MEGA_FORCED_ACTION
        key = torch.where(
            mega_struggle[:, None],
            (self.struggle_key + self.mega_emb).unsqueeze(0),
            key,
        )
        struggle = actions == FORCED_ACTION
        return torch.where(struggle[:, None], self.struggle_key.unsqueeze(0), key)

    @staticmethod
    def _apply_top_p(logits: Tensor, top_p: float) -> Tensor:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        remove = cumulative_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))

        return torch.empty_like(logits).scatter(-1, sorted_indices, sorted_logits)

    def sample_reduced(
        self,
        reduced: ReducerOutput,
        enc: EncodedObs,
        action_mask: Tensor,
        *,
        top_p: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample actions from an already-computed reducer output."""
        return self._choose_reduced(reduced, enc, action_mask, top_p=top_p, greedy=False)

    @torch.no_grad()
    def greedy_reduced(
        self,
        reduced: ReducerOutput,
        enc: EncodedObs,
        action_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Choose one legal joint action from an already-computed reducer output."""
        return self._choose_reduced(reduced, enc, action_mask, top_p=1.0, greedy=True)

    def _choose_reduced(
        self,
        reduced: ReducerOutput,
        enc: EncodedObs,
        action_mask: Tensor,
        *,
        top_p: float,
        greedy: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        _require_matching_batch(reduced, enc)
        z = reduced.cls
        keys = self._compute_keys(reduced.pokemon)
        shared = self._compute_shared_pointer_keys(keys, enc.numerical)
        first_moves = self._compute_move_pointer_keys(keys, enc.aux[:, 0])
        first = self._first_pointer(z, shared, first_moves, enc.phase)
        logits1 = first.masked_fill(action_mask[:, 0] == 0, float("-inf"))
        a1, log_prob1 = self._choose_action(logits1, top_p=top_p, greedy=greedy)
        context = self._select_action_keys(
            shared, first_moves, a1, enc.phase, torch.arange(a1.size(0), device=a1.device)
        )
        second = self._compute_pointer_logits(
            self._compute_second_pointer_query(z, shared.ally_keys, enc.phase, context),
            shared,
            self._compute_move_pointer_keys(keys, enc.aux[:, 1]),
            enc.phase,
        )
        logits = self._apply_sequential_masks(
            torch.stack([logits1, second], dim=1), a1, action_mask, enc.phase
        )
        a2, log_prob2 = self._choose_action(logits[:, 1], top_p=top_p, greedy=greedy)
        return torch.stack([a1, a2], dim=-1), log_prob1 + log_prob2, z, reduced.local_history_token

    @staticmethod
    def _choose_action(logits: Tensor, *, top_p: float, greedy: bool) -> tuple[Tensor, Tensor]:
        if greedy:
            action = logits.argmax(dim=-1)
            log_prob = F.log_softmax(logits, dim=-1).gather(1, action[:, None]).squeeze(1)
            return action, log_prob
        if top_p < 1.0:
            logits = ActorPolicy._apply_top_p(logits, top_p)
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        return action, distribution.log_prob(action)

    def logits(
        self,
        z: Tensor,
        pokemon: Tensor,
        aux: Tensor,
        numerical: Tensor,
        phase: Tensor,
        action_mask: Tensor,
        actions: Tensor,
    ) -> Tensor:
        """Build masked logits for a known joint action's sequential context."""
        k_entity_extended = self._compute_keys(pokemon)
        shared = self._compute_shared_pointer_keys(k_entity_extended, numerical)
        first_moves = self._compute_move_pointer_keys(k_entity_extended, aux[:, 0])
        first = self._first_pointer(z, shared, first_moves, phase)
        a1 = actions[:, 0]
        ctx_a1 = self._select_action_keys(
            shared, first_moves, a1, phase, torch.arange(a1.size(0), device=a1.device)
        )
        second = self._compute_pointer_logits(
            self._compute_second_pointer_query(z, shared.ally_keys, phase, ctx_a1),
            shared,
            self._compute_move_pointer_keys(k_entity_extended, aux[:, 1]),
            phase,
        )
        return self._apply_sequential_masks(
            torch.stack([first, second], dim=1), a1, action_mask, phase
        )

    def forward(
        self,
        z: Tensor,
        pokemon: Tensor,
        aux: Tensor,
        numerical: Tensor,
        phase: Tensor,
        action_mask: Tensor,
        actions: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate actions through a deterministic tensor-only PPO kernel."""
        logits = self.logits(z, pokemon, aux, numerical, phase, action_mask, actions)
        log_probs = (
            F.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
        )
        return logits, log_probs, z

    def _validated_offsets(
        self,
        enc: EncodedObs,
        action_mask: Tensor,
        candidate_values: Tensor,
        candidate_offsets: Tensor,
    ) -> Tensor:
        """Validate candidate action tensors and batch offsets."""
        batch_size = enc.tokens.size(0)
        if candidate_values.dim() != 2 or candidate_values.shape[1] != 2:
            raise ValueError("candidate_values must have shape (candidates, 2)")

        if candidate_values.dtype != torch.long:
            raise ValueError("candidate_values must use torch.long action ids")

        if candidate_offsets.dim() != 1 or candidate_offsets.numel() != batch_size + 1:
            raise ValueError("candidate_offsets must have one boundary per observation")

        if action_mask.shape != (batch_size, 2, self.act_size):
            raise ValueError("action_mask shape does not match encoded observations")

        if candidate_values.device != enc.tokens.device or action_mask.device != enc.tokens.device:
            raise ValueError("candidate tensors and action_mask must share the encoded device")

        # Inspect source offsets before transfer so CPU-produced BC batches do not
        # pay for device synchronization during scalar contract checks.
        if candidate_offsets[0].item() != 0 or candidate_offsets[
            -1
        ].item() != candidate_values.size(0):
            raise ValueError("candidate_offsets must start at zero and end at candidate count")

        if bool(torch.any(candidate_offsets[1:] < candidate_offsets[:-1]).item()):
            raise ValueError("candidate_offsets must be nondecreasing")

        return candidate_offsets.to(device=enc.tokens.device, dtype=torch.long)

    def score_reduced_candidates(
        self,
        reduced: ReducerOutput,
        enc: EncodedObs,
        action_mask: Tensor,
        candidate_values: Tensor,
        candidate_offsets: Tensor,
        *,
        validated: bool = False,
    ) -> Tensor:
        """
        Score ragged candidate actions against an already-reduced batch.

        validated=True skips candidate validation if the caller already checked the batch.
        """
        _require_matching_batch(reduced, enc)
        if not validated:
            candidate_offsets = self._validated_offsets(
                enc, action_mask, candidate_values, candidate_offsets
            )
            if torch.any((candidate_values < 0) | (candidate_values >= self.act_size)):
                raise ValueError("candidate action ids are outside the action contract")
        return self._score_reduced_unchecked(
            reduced, enc, action_mask, candidate_values, candidate_offsets
        )

    def _score_reduced_unchecked(
        self,
        reduced: ReducerOutput,
        enc: EncodedObs,
        action_mask: Tensor,
        candidate_values: Tensor,
        offsets: Tensor,
    ) -> Tensor:
        batch_size = enc.tokens.size(0)
        if candidate_values.numel() == 0:
            return candidate_values.new_empty((0,), dtype=enc.tokens.dtype)
        z = reduced.cls
        k_entity_extended = self._compute_keys(reduced.pokemon)
        shared = self._compute_shared_pointer_keys(k_entity_extended, enc.numerical)
        first_moves = self._compute_move_pointer_keys(k_entity_extended, enc.aux[:, 0])
        first = self._first_pointer(z, shared, first_moves, enc.phase)
        counts = offsets[1:] - offsets[:-1]
        candidate_batch = torch.repeat_interleave(counts, output_size=candidate_values.size(0))
        candidate_phase = enc.phase[candidate_batch]
        first_actions = candidate_values[:, 0]
        candidate_ctx = self._select_action_keys(
            shared,
            first_moves,
            first_actions,
            candidate_phase,
            candidate_batch,
        )
        # Sparse labels can have fewer candidates than observations. Project the
        # smaller batch without reading tensor values or synchronizing the device.
        if candidate_values.size(0) < batch_size:
            second_moves = self._compute_move_pointer_keys(
                k_entity_extended[candidate_batch], enc.aux[candidate_batch, 1]
            )
        else:
            second_moves = self._compute_move_pointer_keys(k_entity_extended, enc.aux[:, 1])
            second_moves = MovePointerKeys(
                second_moves.move_keys[candidate_batch],
                second_moves.mega_move_keys[candidate_batch],
            )
        candidate_shared = SharedPointerKeys(
            shared.ally_keys[candidate_batch],
            shared.orig_ids[candidate_batch],
            shared.tp_pair_keys[candidate_batch],
        )
        second = self._compute_pointer_logits(
            self._compute_second_pointer_query(
                z[candidate_batch],
                candidate_shared.ally_keys,
                candidate_phase,
                candidate_ctx,
            ),
            candidate_shared,
            second_moves,
            candidate_phase,
        )
        candidate_logits = torch.stack((first[candidate_batch], second), dim=1)
        candidate_logits = self._apply_sequential_masks(
            candidate_logits,
            first_actions,
            action_mask[candidate_batch],
            candidate_phase,
        )
        return (
            F.log_softmax(candidate_logits, dim=-1)
            .gather(-1, candidate_values.unsqueeze(-1))
            .squeeze(-1)
            .sum(dim=-1)
        )

    def unmasked_first_slot_logits(self, reduced: ReducerOutput, enc: EncodedObs) -> Tensor:
        """First-slot unmasked logits for diagnostics, reusing an already-reduced batch."""
        k_entity_extended = self._compute_keys(reduced.pokemon)
        shared = self._compute_shared_pointer_keys(k_entity_extended, enc.numerical)
        return self._first_pointer(
            reduced.cls,
            shared,
            self._compute_move_pointer_keys(k_entity_extended, enc.aux[:, 0]),
            enc.phase,
        )

    def _apply_sequential_masks(
        self,
        logits: Tensor,
        action1: Tensor,
        action_mask: Tensor,
        is_tp: Tensor,
    ) -> Tensor:
        legal = action_mask.bool()
        mask2 = legal[:, 1].clone()

        # Both active Pokémon cannot switch into the same team slot.
        switch_mask = (1 <= action1) & (action1 <= 6) & (~is_tp)
        mask2[switch_mask, action1[switch_mask]] = 0

        # A first-slot Mega action masks the full second-slot Mega range because
        # only one active Pokémon may Mega Evolve per turn.
        mega_mask = (action1 >= 27) & (action1 <= 47) & (~is_tp)
        mask2[mega_mask, 27:48] = False

        # A double pass is illegal unless the fallback below finds no other action, or
        # the second slot may decline a revival while the first has nothing to do.
        # Only then does a pass appear beside switches, and no moves, after a lone pass.
        may_decline = ~legal[:, 0, 1:].any(-1) & ~legal[:, 1, MOVE_START:].any(-1)
        pass_mask = (action1 == 0) & (~is_tp) & (~may_decline)
        mask2[pass_mask, 0] = False

        # Team preview requires four unique Pokémon across the lead and back pairs.
        # Phase-gated vectorization avoids synchronizing on the team-preview flag.
        p1_1 = action1 // TEAM_SIZE  # (B,) — meaningful only for tp rows
        p2_1 = action1 % TEAM_SIZE  # (B,)
        p1_2 = self.all_a // TEAM_SIZE  # team preview left positions
        p2_2 = self.all_a % TEAM_SIZE  # team preview right positions
        tp_overlap = (
            (p1_2[None] == p1_1[:, None])
            | (p1_2[None] == p2_1[:, None])
            | (p2_2[None] == p1_1[:, None])
            | (p2_2[None] == p2_1[:, None])
        )  # batch by team preview action count
        mask2[:, :TP_END] = mask2[:, :TP_END] & ~(is_tp[:, None] & tp_overlap)

        # Forced-action edge cases need PASS_ACTION as a total fallback.
        no_valid = mask2.sum(-1) == 0
        mask2[no_valid, PASS_ACTION] = True

        l1 = logits[:, 0].masked_fill(action_mask[:, 0] == 0, float("-inf"))
        l2 = logits[:, 1].masked_fill(~mask2, float("-inf"))
        return torch.stack([l1, l2], dim=1)


class PolicyNet(nn.Module):
    """Policy network with explicit immutable memory inputs."""

    def __init__(
        self,
        config: ModelConfig,
        resources: RuntimeResources,
    ):
        super().__init__()
        self.config = config
        self.resources = resources
        self.act_size = ACT_SIZE
        self.d_model = config.d_model

        self.encoder = FusedTokenEncoder(
            config.d_model,
            config.nhead,
            config.dim_feedforward,
            self.resources,
        )
        # One layer lets board, legality and event tokens read each other before the
        # local summary is archived. It reads no history or series memory, so the
        # archived summary stays independent of memory.
        self.local_mixer = SwiGLUTransformerEncoder(
            config.d_model,
            config.nhead,
            config.dim_feedforward,
            num_layers=1,
        )
        self.actor = ActorPolicy(
            config.d_model,
            config.nhead,
            config.reducer_layers,
            ACT_SIZE,
            dim_feedforward=config.dim_feedforward,
        )

        self.critic = ValueHead(config.d_model)

        self.series = DynamicSeriesResampler(
            config.d_model,
            config.nhead,
            config.dim_feedforward,
            num_layers=1,
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(
        self,
        obs: StructuredObservation,
        action_mask: Tensor,
    ) -> EncodedObs:
        if obs.categorical.dim() != 3:
            raise ValueError("PolicyNet.encode expects a batched StructuredObservation.")
        tokens, aux = self.encoder(obs, action_mask)
        tokens = self.local_mixer(
            tokens, torch.zeros(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
        )
        return EncodedObs(
            tokens=tokens,
            aux=aux,
            numerical=obs.numerical,
            phase=is_teampreview(obs.numerical),
            local_history_token=self.actor.reducer.local_summary(tokens),
        )

    def prepare(self, encoded: EncodedObs, memory: MemoryInputs) -> PreparedDecision:
        """Build the memory-aware readout from one encoded observation batch."""
        reduced = self.actor.reducer.reduce(
            encoded.local_history_token,
            encoded.tokens,
            memory.series_tokens,
            memory.series_mask,
            memory.history_tokens,
            memory.history_mask,
        )
        return PreparedDecision(encoded=encoded, reduced=reduced)

    def act(
        self,
        prepared: PreparedDecision,
        action_mask: Tensor,
        *,
        top_p: float = 1.0,
        deterministic: bool = False,
    ) -> ActOutput:
        """Select a joint action from an already-prepared decision."""
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}.")
        if deterministic:
            actions, log_probs, z, local_history = self.actor.greedy_reduced(
                prepared.reduced, prepared.encoded, action_mask
            )
        else:
            actions, log_probs, z, local_history = self.actor.sample_reduced(
                prepared.reduced, prepared.encoded, action_mask, top_p=top_p
            )
        return ActOutput(actions, log_probs, self.critic(z), local_history)

    def evaluate(
        self,
        prepared: PreparedDecision,
        action_mask: Tensor,
        actions: Tensor,
    ) -> EvalOutput:
        """Evaluate actions from an already-prepared decision."""
        logits = self.action_logits(prepared, action_mask, actions)
        value = self.critic(prepared.reduced.cls)

        log_probs_1, entropy_1 = _distribution_statistics(logits[:, 0])
        log_probs_2, entropy_2 = _distribution_statistics(logits[:, 1])
        entropy = entropy_1 + entropy_2

        v1 = torch.isfinite(logits[:, 0]).sum(-1).float().clamp_min(1.0)
        v2 = torch.isfinite(logits[:, 1]).sum(-1).float().clamp_min(1.0)
        max_entropy = torch.log(v1) + torch.log(v2)

        norm_entropy = torch.where(
            max_entropy > 0,
            entropy / max_entropy.clamp_min(1e-8),
            torch.zeros_like(entropy),
        )

        return EvalOutput(
            log_probs_1.gather(1, actions[:, 0].unsqueeze(1)).squeeze(1)
            + log_probs_2.gather(1, actions[:, 1].unsqueeze(1)).squeeze(1),
            entropy,
            norm_entropy,
            value,
            prepared.reduced.local_history_token,
            logits,
        )

    def action_logits(
        self,
        prepared: PreparedDecision,
        action_mask: Tensor,
        actions: Tensor,
    ) -> Tensor:
        """Return masked actor logits without critic or distribution work."""
        return self.actor.logits(
            prepared.reduced.cls,
            prepared.reduced.pokemon,
            prepared.encoded.aux,
            prepared.encoded.numerical,
            prepared.encoded.phase,
            action_mask,
            actions,
        )

    def score_candidates(
        self,
        prepared: PreparedDecision,
        action_mask: Tensor,
        candidate_values: Tensor,
        candidate_offsets: Tensor,
        *,
        validated: bool = False,
    ) -> Tensor:
        """
        Score ragged joint-action candidates from one prepared decision batch.

        Setting validated=True delegates directly to unchecked scoring and is
        safe only after the caller validates the complete source batch.
        """
        return self.actor.score_reduced_candidates(
            prepared.reduced,
            prepared.encoded,
            action_mask,
            candidate_values,
            candidate_offsets,
            validated=validated,
        )

    def unmasked_first_slot_logits(self, prepared: PreparedDecision) -> Tensor:
        """Return first-slot logits for legality diagnostics."""
        return self.actor.unmasked_first_slot_logits(prepared.reduced, prepared.encoded)

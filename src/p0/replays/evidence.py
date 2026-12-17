"""Conservative extraction of joint action evidence from visible protocol facts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from p0.battle.actions import ACT_SIZE, PASS_ACTION
from p0.battle.legality import (
    DecisionView,
    apply_joint_constraints,
    legal_actions,
    slot1_base_mask,
)
from p0.replays.schema import ActionEvidence, LabelKind, MaskProvenance

DEFAULT_MAX_CANDIDATES = 64

# Label confidence: a fully observed single action, several observed candidates, and
# any label that needed an unobserved slot filled from its legal actions.
EXACT_CONFIDENCE = 1.0
PARTIAL_CONFIDENCE = 0.75
UNCERTAIN_CONFIDENCE = 0.5


@dataclass(frozen=True, slots=True)
class ObservedAction:
    """An action observation with alternatives retained when the log is ambiguous."""

    action: int | None = None
    alternatives: tuple[int, ...] = ()
    exact: bool = True
    tag: str = ""

    def __post_init__(self) -> None:
        values = (
            self.alternatives
            if self.alternatives
            else (() if self.action is None else (self.action,))
        )
        if any(type(value) is not int or not 0 <= value < ACT_SIZE for value in values):
            raise ValueError("Observed action ids must be within the closed action contract")
        if self.action is not None and self.action not in values:
            raise ValueError("ObservedAction.action must be one of its alternatives")

    @property
    def candidates(self) -> tuple[int, ...]:
        if self.alternatives:
            # remove duplicates as a safety net
            return tuple(dict.fromkeys(self.alternatives))
        return () if self.action is None else (self.action,)


@dataclass(frozen=True, slots=True)
class EvidenceRequest:
    """Inputs to the candidate enumerator for one perspective decision."""

    view: DecisionView
    slots: tuple[ObservedAction | None, ObservedAction | None]
    tags: tuple[str, ...] = ()
    max_candidates: int = DEFAULT_MAX_CANDIDATES
    unknown: bool = False


def enumerate_joint_candidates(
    view: DecisionView,
    first: Iterable[int],
    second: Iterable[int],
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> tuple[tuple[int, int], ...]:
    """Apply scalar legality and sequential joint constraints in stable order."""
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")

    candidates: list[tuple[int, int]] = []
    first_actions = tuple(dict.fromkeys(first))
    second_actions = tuple(dict.fromkeys(second))
    if not first_actions or not second_actions:
        return ()

    legal0 = frozenset(legal_actions(view, 0))
    base_slot1 = slot1_base_mask(view)

    for first_action in first_actions:
        if first_action not in legal0:
            continue

        slot1 = base_slot1.copy()
        apply_joint_constraints(slot1, view, first_action)

        for second_action in second_actions:
            if slot1[second_action]:
                candidates.append((first_action, second_action))
                if len(candidates) > max_candidates:
                    return ()

    return tuple(candidates)


def _unknown(tags: Iterable[str]) -> ActionEvidence:
    return ActionEvidence(
        label_kind=LabelKind.UNKNOWN,
        candidates=(),
        confidence=0.0,
        mask_provenance=MaskProvenance.CONSERVATIVE_RECONSTRUCTED,
        tags=tuple(dict.fromkeys(tags)),
    )


def extract_action_evidence(request: EvidenceRequest) -> ActionEvidence:
    """Return exact, partial, or unknown evidence without inventing hidden orders."""
    if request.max_candidates < 1:
        raise ValueError("EvidenceRequest.max_candidates must be positive")

    tags = list(request.tags)
    if request.unknown:
        tags.append("unsupported")
        return _unknown(tags)

    scalar: list[tuple[int, ...]] = []
    uncertain = False
    for slot in request.slots:
        if slot is None or not slot.candidates:
            legal = legal_actions(request.view, len(scalar))
            scalar.append(legal)
            if slot is None and legal == (PASS_ACTION,):
                tags.append("implicit_pass")
            else:
                uncertain = True
            continue

        scalar.append(slot.candidates)
        uncertain |= not slot.exact or len(slot.candidates) != 1
        if slot.tag:
            tags.append(slot.tag)

    candidates = enumerate_joint_candidates(
        request.view, scalar[0], scalar[1], max_candidates=request.max_candidates
    )
    if not candidates:
        if any(scalar):
            tags.append("candidate_cap_or_illegal")
        return _unknown(tags)

    exact = len(candidates) == 1
    if uncertain:
        confidence = UNCERTAIN_CONFIDENCE
    else:
        confidence = EXACT_CONFIDENCE if exact else PARTIAL_CONFIDENCE
    return ActionEvidence(
        LabelKind.EXACT if exact else LabelKind.PARTIAL,
        candidates,
        confidence,
        MaskProvenance.CONSERVATIVE_RECONSTRUCTED,
        tuple(dict.fromkeys(tags)),
    )


__all__ = [
    "DEFAULT_MAX_CANDIDATES",
    "EvidenceRequest",
    "ObservedAction",
    "enumerate_joint_candidates",
    "extract_action_evidence",
]

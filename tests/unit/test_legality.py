"""Tests for battle action legality constraints."""

from __future__ import annotations

import numpy as np
import pytest

from p0.battle.actions import (
    ACT_SIZE,
)
from p0.battle.legality import (
    DecisionView,
    SlotDecision,
    action_mask,
    apply_joint_constraints,
    legal_actions,
)


def _struggle_battle(can_mega: bool) -> DecisionView:
    return DecisionView(
        slots=(
            SlotDecision(
                forced_move=True,
                can_mega=can_mega,
            ),
            SlotDecision(),
        )
    )


class TestLegality:
    def test_apply_joint_constraints_fallback_and_error_resilience(self) -> None:
        """Verify joint constraint filtering eliminates duplicate switch targets across both slots."""
        preview = DecisionView(slots=(SlotDecision(), SlotDecision()), team_preview=True)
        mask = np.ones(ACT_SIZE, dtype=np.bool_)
        apply_joint_constraints(mask, preview, first=-1)
        assert not mask.any()

        view = DecisionView(
            slots=(
                SlotDecision(switch_slots=(2,)),
                SlotDecision(switch_slots=(2,)),
            )
        )
        slot1_mask = np.zeros(ACT_SIZE, dtype=np.bool_)
        slot1_mask[3] = True
        # If slot 0 took switch to slot 2 (action 3), slot 1 cannot take switch 3 and falls back to pass (0)
        apply_joint_constraints(slot1_mask, view, first=3)
        assert slot1_mask[0]
        assert not slot1_mask[3]

    def test_forced_move_actions_cover_standard_and_mega_variants(self) -> None:
        """Verify forced moves map to action 48 (standard forced move) or 47 (mega-forced move)."""
        view = _struggle_battle(can_mega=False)
        assert list(legal_actions(view, 0)) == [48]

        mega_view = _struggle_battle(can_mega=True)
        mask = list(legal_actions(mega_view, 0))
        assert 48 in mask and 47 in mask

    @pytest.mark.parametrize(
        ("can_mega", "known_actions", "unknown_actions"),
        (
            (False, [3, 4, 7, 10, 11], [0, 3, 4, 7, 10, 11, 48]),
            (True, [3, 4, 7, 10, 11, 27, 30, 31], [0, 3, 4, 7, 10, 11, 27, 30, 31, 47, 48]),
        ),
    )
    def test_unknown_legality_preserves_proven_actions_and_allows_hidden_forced_moves(
        self, can_mega: bool, known_actions: list[int], unknown_actions: list[int]
    ) -> None:
        known_decision = SlotDecision(
            switch_slots=(2, 3),
            move_targets=((-2, 1, 2), (), (), ()),
            can_mega=can_mega,
            legality_known=True,
        )
        unknown_decision = SlotDecision(
            switch_slots=(2, 3),
            move_targets=((-2, 1, 2), (), (), ()),
            can_mega=can_mega,
            legality_known=False,
        )
        view_known = DecisionView(slots=(known_decision, SlotDecision()))
        view_unknown = DecisionView(slots=(unknown_decision, SlotDecision()))

        mask_known = action_mask(view_known)[0]
        mask_unknown = action_mask(view_unknown)[0]

        assert np.flatnonzero(mask_known).tolist() == known_actions
        assert np.flatnonzero(mask_unknown).tolist() == unknown_actions

    def test_trapped_and_inactive_slot_legality(self) -> None:
        """Verify that trapped slots cannot switch and inactive slots only switch or pass."""
        trapped_view = DecisionView(
            slots=(
                SlotDecision(switch_slots=(2, 3), trapped=True, active=True, move_targets=((-2,),)),
                SlotDecision(switch_slots=(2, 3), active=False),
            )
        )
        # Slot 0 is trapped: switch actions (1..6) must not be in legal actions
        slot0_actions = legal_actions(trapped_view, 0)
        assert all(not (1 <= a < 7) for a in slot0_actions)
        assert 7 in slot0_actions  # Move is still legal

        # Slot 1 is inactive: only switches (or pass) are legal
        slot1_actions = legal_actions(trapped_view, 1)
        assert all(1 <= a < 7 for a in slot1_actions)

"""Live event intervals across turn markers and choice retries."""

from __future__ import annotations

from p0.battle.events import EventKind, SpatialEventRecorder
from p0.model.tokenizer import tokenizer


class TestLiveEventCapture:
    def test_events_survive_turn_markers_until_the_player_decides(self) -> None:
        battle = SpatialEventRecorder()
        battle.apply_line(
            ("", "move", "p1a: Pikachu", "Thunderbolt", "p2a: Charizard"), tokenizer, lambda _: None
        )
        battle.apply_line(("", "turn", "2"), tokenizer, lambda _: None)

        before_decision = battle.pending()
        battle.consume()
        battle.apply_line(("", ""), tokenizer, lambda _: None)
        after_next_line = battle.pending()

        assert [record.kind for record in before_decision] == [EventKind.MOVE]
        assert after_next_line == ()

    def test_decision_without_a_new_battle_line_is_a_retry(self) -> None:
        battle = SpatialEventRecorder()
        battle.apply_line(
            ("", "move", "p1a: Pikachu", "Protect", "p1a: Pikachu"), tokenizer, lambda _: None
        )

        before_first_decision = battle.consumed
        battle.consume()
        after_rejected_choice = battle.consumed
        retried_events = battle.pending()
        battle.apply_line(("", ""), tokenizer, lambda _: None)
        after_accepted_choice = battle.consumed

        assert before_first_decision is False
        assert after_rejected_choice is True
        assert [record.kind for record in retried_events] == [EventKind.MOVE]
        assert after_accepted_choice is False

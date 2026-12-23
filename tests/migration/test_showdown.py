import pytest

from tests.migration.conftest import Game

pytestmark = pytest.mark.migration


class TestShowdown:
    def test_accepted_choices_are_legal_for_the_acting_seat(self, game: Game):
        assert [d.side for d in game.decisions[:2]] == [0, 1]
        for decision in game.decisions:
            first, second = decision.actions
            assert decision.mask[0, first] and decision.second_mask[second], decision.order
            assert not decision.request.get("wait")
            assert bool(decision.observation.unsqueeze(0).is_teampreview()) == bool(
                decision.request.get("teamPreview")
            )
        assert any(d.request.get("forceSwitch") for d in game.decisions)

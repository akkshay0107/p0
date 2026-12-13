import json

import numpy as np
import pytest
import torch

from p0.battle.legality import GAME_END_DECISION, action_mask, second_action_mask
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from tests.migration.conftest import PLAYERS, ROOT, Game

pytestmark = pytest.mark.migration


class TestPikaproBattle:
    def test_matches_showdown_at_each_accepted_order(self, battle_type, game: Game):
        battle = battle_type(game.teams, game.seed, players=PLAYERS)
        builder = ObservationBuilder(default_runtime_resources())
        for index, expected in enumerate(game.decisions):
            side = expected.side
            context = f"order {index} seat {side} turn {battle.engine.turn}"
            assert side in battle.acting_sides(), context
            request = json.loads(battle.engine.request_json(side))
            assert request == expected.request, context
            view = battle.view(side)
            observed = builder.build(view)
            for actual, reference in zip(
                observed.tensors(), expected.observation.tensors(), strict=True
            ):
                torch.testing.assert_close(
                    actual, reference, rtol=0, atol=0, msg=lambda message: f"{context}: {message}"
                )
            np.testing.assert_array_equal(
                action_mask(view.decision), expected.mask, err_msg=context
            )
            np.testing.assert_array_equal(
                second_action_mask(view.decision, expected.actions[0]),
                expected.second_mask,
                err_msg=context,
            )
            choice = battle.engine.parse_choice(side, expected.order)
            actual_choice = battle.submit(side, expected.actions)
            assert str(actual_choice) == str(choice), context
        assert battle.engine.over and battle.engine.winner == game.winner
        assert battle.engine.turn == game.turns
        assert not battle.acting_sides()
        for side in (0, 1):
            assert battle.view(side).decision == GAME_END_DECISION

    def test_waiting_seat_cannot_choose_twice(self, battle_type):
        teams = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"]
        battle = battle_type(teams, seed=0)
        with pytest.raises(ValueError, match="Illegal"):
            battle.submit(0, (1, 1))
        assert battle.acting_sides() == (0, 1)
        battle.submit(0, (1, 15))
        assert battle.acting_sides() == (1,)
        with pytest.raises(ValueError, match="no pending choice"):
            battle.submit(0, (1, 15))

    def test_opponents_private_stat_points_do_not_change_preview(self, battle_type):
        teams = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"]
        changed = teams[1].replace("32,32,,,,2", "30,32,,,,4", 1)
        baseline = battle_type(teams, seed=0)
        alternate = battle_type([teams[0], changed], seed=0)
        assert baseline.engine.request_json(1) != alternate.engine.request_json(1)
        builder = ObservationBuilder(default_runtime_resources())
        original = baseline.view(0)
        modified = alternate.view(0)
        np.testing.assert_array_equal(
            action_mask(original.decision), action_mask(modified.decision)
        )
        for before, after in zip(
            builder.build(original).tensors(), builder.build(modified).tensors(), strict=True
        ):
            assert torch.equal(before, after)

    @pytest.mark.parametrize("game", [0], indirect=True, ids=["flip-turn"])
    def test_preserves_target_of_fainted_ally(self, battle_type, game: Game):
        # Both engines accept this alternative on turn 14, although Pikapro 0.3.0
        # omits it from legal_choices. The move then fails with no target.
        battle = battle_type(game.teams, game.seed)
        for decision in game.decisions[:36]:
            battle.submit(decision.side, decision.actions)
        assert battle.engine.turn == 14
        assert battle.view(0).active_pokemon[1] is None
        assert str(battle.submit(0, (17, 0))) == "move 3 -2, pass"
        battle.submit(1, game.decisions[37].actions)
        assert battle.engine.turn == 15
        assert "|move|p1a: Incineroar|Flare Blitz|p1: Indeedee|[notarget]" in battle.engine.log(0)

    def test_joint_conflicts_leave_the_request_pending(self, battle_type):
        teams = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"]
        # Lead Heatran and Salamence with their stones. Roster member 2
        # (Golisopod) is now in party position 3 and can replace either.
        teams[0] = teams[1].split("]")[2] + "]" + teams[0].split("]", 1)[1]
        battle = battle_type(teams, seed=bytes(32))
        battle.submit(0, (5, 8))
        battle.submit(1, (1, 15))
        request = battle.engine.request_json(0)
        decision = battle.view(0).decision
        assert all(slot.can_mega for slot in decision.slots)
        assert json.loads(request)["side"]["pokemon"][2]["ident"] == "p1: Golisopod"
        # Both switches, and both Mega attacks into foe 1, are legal individually.
        for action in (2, 30):
            assert action_mask(decision)[:, action].all()
            assert not second_action_mask(decision, action)[action]
            with pytest.raises(ValueError, match="Illegal p0 action pair"):
                battle.submit(0, (action, action))
            assert battle.engine.request_json(0) == request
            assert battle.acting_sides() == (0, 1)
        assert str(battle.submit(0, (30, 2))) == "move 1 1 mega, switch 3"

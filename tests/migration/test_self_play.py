import json
from pathlib import Path

import pytest
import torch

from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.pikapro.self_play import play_game
from p0.training.checkpoint import CheckpointStore
from tests.migration.conftest import PLAYERS, Game, replay_showdown

pytestmark = pytest.mark.migration


class TestSelfPlay:
    def test_checkpoint_orders_finish_the_same_game_in_showdown(self, game: Game, tmp_path: Path):
        torch.manual_seed(0)
        policy = build_policy(ModelConfig(32, 4, 1, 64), default_runtime_resources())
        store = CheckpointStore()
        path = tmp_path / "policy.pt"
        store.save_policy(path, policy)
        loaded = store.load_policy(path, policy.device).eval()
        result = play_game(loaded, game.teams, game.seed)
        assert result.orders[0].startswith("p1 team ")
        assert result.orders[1].startswith("p2 team ")
        assert result.replacements > 0
        record = {
            "seed": "sodium," + game.seed[:16].hex(),
            "orders": result.orders,
            "turns": result.turns,
        }
        (streams,) = replay_showdown({"teams": game.teams, "games": [record]})
        outcome = "|tie" if result.winner is None else f"|win|{PLAYERS[result.winner]}"
        for side, lines in enumerate(streams):
            assert outcome in lines
            requests = [
                json.loads(line.removeprefix("|request|"))
                for line in lines
                if line.startswith("|request|")
            ]
            assert sum(not request.get("wait") for request in requests) == sum(
                order.startswith(f"p{side + 1} ") for order in result.orders
            )

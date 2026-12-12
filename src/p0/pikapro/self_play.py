"""Play one native game with the same checkpoint controlling both seats."""

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import torch

from p0.battle.legality import action_mask
from p0.format_config import FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.policy import MemoryInputs, PolicyNet
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import StructuredObservation
from p0.paths import DEFAULT_PATHS
from p0.pikapro.battle import PikaproBattle
from p0.runtime.env import DECISION_STEP_LIMIT
from p0.teams.corpus import load_team_corpus
from p0.training.checkpoint import DEFAULT_CHECKPOINT_STORE
from p0.training.utils import default_device, seed_everything


class GameResult(NamedTuple):
    winner: int | None
    turns: int
    orders: list[str]
    replacements: int


@torch.inference_mode()
def play_game(policy: PolicyNet, teams: Sequence[str], seed: bytes) -> GameResult:
    """Sample a joint action for each acting seat and retain only accepted orders."""
    battle = PikaproBattle(teams, seed)
    builder = ObservationBuilder(default_runtime_resources())
    memory = MemoryInputs.empty(2, policy.d_model, policy.device, torch.float32)
    orders = []
    replacements = 0
    for _ in range(DECISION_STEP_LIMIT):
        sides = battle.acting_sides()
        if not sides:
            raise RuntimeError("Unfinished Pikapro battle has no active request")
        views = [battle.view(side) for side in sides]
        observations = StructuredObservation.stack([builder.build(view) for view in views])
        masks = torch.stack([torch.from_numpy(action_mask(view.decision)) for view in views])
        masks = masks.to(policy.device)
        # One-sided replacements must leave the waiting player's history untouched.
        rows = list(sides)
        inputs = MemoryInputs(
            memory.series_tokens[rows],
            memory.series_mask[rows],
            memory.history_tokens[rows],
            memory.history_mask[rows],
        )
        encoded = policy.encode(observations.to(policy.device), masks)
        output = policy.act(policy.prepare(encoded, inputs), masks)
        for side, (first, second) in zip(sides, output.actions.tolist(), strict=True):
            replacements += int(battle.engine.request_kind(side) == "force_switch")
            choice = battle.submit(side, (first, second))
            orders.append(f"p{side + 1} {choice}")
        memory.history_tokens[rows, :-1] = inputs.history_tokens[:, 1:]
        memory.history_tokens[rows, -1] = output.history_token
        memory.history_mask[rows, :-1] = inputs.history_mask[:, 1:]
        memory.history_mask[rows, -1] = True
        if battle.engine.over:
            return GameResult(battle.engine.winner, battle.engine.turn, orders, replacements)
    raise RuntimeError(f"Pikapro game exceeded {DECISION_STEP_LIMIT} decision steps")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--teams-path", type=Path, default=DEFAULT_PATHS.teams_root / "all")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    policy = DEFAULT_CHECKPOINT_STORE.load_policy(args.checkpoint, default_device()).eval()
    corpus = load_team_corpus(args.teams_path, FORMAT.battle_format)
    seed_everything(args.seed)
    rng = random.Random(args.seed)
    teams = [corpus.sample(rng), corpus.sample(rng)]
    # Showdown stores the first 16 bytes of its sodium seed and pads the rest with zeros.
    seed = rng.randbytes(16).ljust(32, b"\0")
    start = perf_counter()
    result = play_game(policy, teams, seed)
    elapsed = perf_counter() - start
    print(
        json.dumps(
            {
                "device": str(policy.device),
                "seed": args.seed,
                "winner": None if result.winner is None else f"p{result.winner + 1}",
                "turns": result.turns,
                "forced_replacements": result.replacements,
                "acting_seat_decisions": len(result.orders),
                "seconds": elapsed,
                "decisions_per_second": len(result.orders) / elapsed,
            }
        )
    )


if __name__ == "__main__":
    main()

"""Theorem: p0 offers exactly the choices pinned Showdown accepts.

For every decision, the pairs allowed by p0's masks correspond one-to-one with
the distinct choices open to a player who knows only their own channel. The
reference tries every order a client can spell, so omissions are visible too.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch
from pikapro.showdown import BattleRoom, to_id

from p0.battle.actions import ACT_SIZE
from p0.battle.legality import action_mask, second_action_mask
from p0.format_config import FORMAT
from p0.model.config import ModelConfig
from p0.model.factory import build_policy
from p0.model.resources import default_runtime_resources
from p0.pikapro.actions import to_choice
from p0.pikapro.live import LiveBattle
from p0.pikapro.seat import Seat
from p0.teams.team import TeamRecord
from tests.integration.helpers import integration_count
from tests.stress._helpers import stress_random_team_record
from tests.team_fixtures import RARE_TEAMS

# Rare-team games that reach each kind of revival, a move disabled in secret, and two
# faints with one replacement left.
RARE_SEEDS = (47, 93, 193)


class Decision(NamedTuple):
    context: str
    request: dict[str, Any]
    seat: Seat
    accepted: dict[str, int]
    refused: str


def pack(record: TeamRecord) -> str:
    return "]".join(
        f"{m.species}||{m.item}|{m.ability}|{','.join(m.moves)}|{m.nature}|"
        f"{','.join(str(points) for points in spread.as_dict().values())}||||50|"
        for m, spread in zip(record.team.members, record.spreads, strict=True)
    )


def follow(game: dict[str, Any], side: int, context: str) -> Iterator[Decision]:
    """Track one player's own channel and pause at each decision."""
    room = BattleRoom(f"battle-{FORMAT.bo3_format}-1", ("Alice", "Bob")[side])
    room.team = game["teams"][side]
    channel = LiveBattle(room)
    decisions = iter(game["decisions"][side])
    for line in game["streams"][side]:
        room.observe(line, to_id(room.username))
        if channel.feed(room, [line]) and line.startswith("|request|"):
            assert channel.seat is not None
            request = json.loads(line[9:])
            assert channel.seat.request == request
            decision = next(decisions)
            yield Decision(
                f"{context} seat {side} request {json.dumps(request)}",
                request,
                channel.seat,
                decision["accepted"],
                decision["refused"],
            )
            channel.seat.consume()
    assert next(decisions, None) is None, context


def play(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = subprocess.run(
        ["node", str(Path(__file__).with_name("choices.cjs"))],
        input=json.dumps({"format": FORMAT.bo3_format, "games": entries}).encode(),
        check=True,
        stdout=subprocess.PIPE,
        timeout=60 + 10 * len(entries),
    )
    return [
        entry | played for entry, played in zip(entries, json.loads(result.stdout), strict=True)
    ]


@pytest.fixture(scope="module")
def games(showdown_assets) -> list[dict[str, Any]]:
    """Half the games use the rare teams. The rest are random legal teams."""
    count = integration_count("P0_LEGALITY_GAMES", 24)
    rng = random.Random(0)
    entries = [
        {
            "seed": seed,
            "teams": RARE_TEAMS[:: 1 if seed % 4 == 1 else -1]
            if seed % 2
            else [pack(stress_random_team_record(rng)) for _ in range(2)],
        }
        for seed in sorted({*range(count), *RARE_SEEDS})
    ]
    # Each game costs about a second, so share them between a few processes.
    workers = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        played = pool.map(play, [entries[start::workers] for start in range(workers)])
        return [game for batch in played for game in batch]


def decisions(games: list[dict[str, Any]]) -> Iterator[Decision]:
    for game in games:
        for side in (0, 1):
            yield from follow(game, side, f"seed {game['seed']}")


def test_offered_pairs_are_exactly_the_choices_showdown_accepts(games):
    for context, request, seat, accepted, _ in decisions(games):
        first_mask = action_mask(seat.decision)[0]
        offered = np.array(
            [
                second_action_mask(seat.decision, first) & first_mask[first]
                for first in range(ACT_SIZE)
            ]
        )
        orders = [str(to_choice(seat, request, (int(a), int(b)))) for a, b in np.argwhere(offered)]
        extra = [order for order in orders if order not in accepted]
        assert not extra, f"p0 offers illegal {extra} at {context}"
        meanings = Counter(accepted[order] for order in orders)
        missing = [order for order, choice in accepted.items() if choice not in meanings]
        assert not missing, f"p0 omits {missing} at {context}"
        assert set(meanings.values()) == {1}, f"p0 repeats a choice at {context}"


def test_every_pair_that_is_not_offered_is_rejected(games):
    for decision in islice(decisions(games), 0, None, 20):
        view, request = decision.seat.decision, decision.request
        first_mask = action_mask(view)[0]
        for first in range(ACT_SIZE):
            offered = second_action_mask(view, first) & first_mask[first]
            for second in np.flatnonzero(~offered):
                with pytest.raises(ValueError, match="Illegal p0 action pair"):
                    to_choice(decision.seat, request, (first, int(second)))


def test_policy_masks_pairs_exactly_as_the_choices_allow(games):
    """Training samples through a tensor copy of the joint rules. It must be the same relation."""
    policy = build_policy(ModelConfig(32, 2, 1, 128), default_runtime_resources())
    views = {decision.seat.decision for decision in decisions(games)}
    # Every legal first action of every distinct decision, paired with all 49 second ones.
    masks, firsts, preview, expected = [], [], [], []
    for view in views:
        mask = action_mask(view)
        for first in np.flatnonzero(mask[0]):
            masks.append(mask)
            firsts.append(first)
            preview.append(view.team_preview)
            expected.append(second_action_mask(view, int(first)))
    logits = policy.actor._apply_sequential_masks(
        torch.zeros(len(masks), 2, ACT_SIZE),
        torch.tensor(np.array(firsts)),
        torch.from_numpy(np.stack(masks)),
        torch.tensor(preview),
    )
    np.testing.assert_array_equal(torch.isfinite(logits[:, 1]).numpy(), np.stack(expected))


def situations(decision: Decision) -> Iterator[str]:
    """Name what a raw request asks of the player, without using p0's reading of it."""
    request = decision.request
    party = request["side"]["pokemon"]
    if decision.refused:
        yield "hidden trap" if "trapped" in decision.refused else "hidden disabled move"
    if forced := request.get("forceSwitch"):
        healthy = sum(not mon["condition"].endswith(" fnt") for mon in party[2:])
        if any(mon.get("reviving") for mon in party):
            slot = "second" if forced[1] else "first"
            yield f"{'required' if healthy else 'optional'} revival, {slot} slot"
        elif sum(forced) == 1:
            yield "one forced switch"
        else:
            yield "two forced switches" if healthy > 1 else "two forced switches, one replacement"
    active = request.get("active", [])
    if active and sum(bool(slot.get("canMegaEvo")) for slot in active) == 2:
        yield "two megas"
    for slot, mon in zip(active, party):
        if mon["condition"].endswith(" fnt"):
            yield "fainted slot"
            continue
        if mon.get("commanding"):
            yield "commanding"
            continue
        moves = slot["moves"]
        if slot.get("canMegaEvo"):
            yield "mega"
        if slot.get("trapped"):
            yield "known trap"
        if moves[0]["id"] == "struggle":
            yield "struggle"
        elif len(moves) == 1 and "target" not in moves[0]:
            yield "locked move"
        for move in moves:
            yield "disabled move" if move.get("disabled") else f"target {move.get('target')}"


def test_sampled_decisions_cover_every_kind_of_choice(games):
    seen = Counter(kind for decision in decisions(games) for kind in situations(decision))
    required = {
        "commanding",
        "disabled move",
        "fainted slot",
        "hidden disabled move",
        "hidden trap",
        "known trap",
        "locked move",
        "mega",
        "one forced switch",
        "optional revival, first slot",
        "optional revival, second slot",
        "required revival, first slot",
        "required revival, second slot",
        "struggle",
        "target adjacentAlly",
        "target allAdjacent",
        "target allAdjacentFoes",
        "target normal",
        "target self",
        "two forced switches",
        "two forced switches, one replacement",
        "two megas",
    }
    print(seen)
    assert not required - seen.keys()

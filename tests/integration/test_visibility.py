"""Theorem: a player's inputs are a function of what that player has been sent.

Play two worlds that differ only in the opponent's secrets. For as long as the
player's own channel is identical, the policy must receive identical inputs.
The native battle holds the full engine, so it is the path that could leak.
"""

from __future__ import annotations

import random
from itertools import permutations

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from p0.battle.actions import encode_team_pair
from p0.battle.legality import action_mask, second_action_mask
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.pikapro.actions import RetryChoice
from p0.pikapro.native import NativeBattle
from tests.team_fixtures import RARE_TEAMS

ZOROARK = "Zoroark||MentalHerb|Illusion|uturn,darkpulse,taunt,flamethrower|Bold|32,,17,,17,||||50|"
TEAMS = (*RARE_TEAMS, "]".join([ZOROARK, *RARE_TEAMS[1].split("]")[1:]]))
PLAYER, OPPONENT = 0, 1
BUILDER = ObservationBuilder(default_runtime_resources())

Selection = tuple[int, int, int, int]


def respread(team: str, index: int, rng: random.Random) -> str:
    """Rearrange one member's stat points. Open team sheets do not show them."""
    members = [member.split("|") for member in team.split("]")]
    member = members[index]
    points = (member[6].split(",") + [""] * 6)[:6]
    member[6] = ",".join(rng.choice([p for p in permutations(points) if list(p) != points]))
    return "]".join("|".join(member) for member in members)


def displayed_leads(team: str, selection: Selection) -> tuple[int, ...]:
    """An Illusion lead is shown as the last member brought."""
    disguised = [index for index, m in enumerate(team.split("]")) if "|Illusion|" in m]
    return tuple(selection[3] if lead in disguised else lead for lead in selection[:2])


def channel(battle: NativeBattle):
    """Everything the player has been sent."""
    request = None if battle.engine.over else battle.engine.request_json(PLAYER)
    return battle.engine.log(PLAYER), request


def inputs(battle: NativeBattle):
    seat = battle.observation_view(PLAYER)
    return BUILDER.build(seat).tensors(), seat.decision


def assert_same_inputs(left, right) -> None:
    assert left[1] == right[1]
    for a, b in zip(left[0], right[0], strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def act(battle: NativeBattle, side: int, seed: int) -> None:
    """Give one legal order, trying again if a hidden restriction refuses it."""
    rng = random.Random(seed)
    while True:
        decision = battle.view(side).decision
        first = int(rng.choice(np.flatnonzero(action_mask(decision)[0])))
        second = int(rng.choice(np.flatnonzero(second_action_mask(decision, first))))
        try:
            battle.submit(side, (first, second))
        except RetryChoice:
            continue
        return


def play_twins(own: str, foe: str, secret: str, seed: int) -> tuple[int, bool]:
    """
    Check both theorems until the player can tell the worlds apart.

    Returns the matching decisions after preview, and whether the inputs
    differed once the channels did.
    """
    rng = random.Random(seed)
    orders = list(permutations(range(6), 4))
    selections = [rng.choice(orders)] * 2
    foes = [foe, foe]
    if secret == "stat points":
        foes[1] = respread(foe, rng.choice(selections[0]), rng)
    else:
        leads = displayed_leads(foe, selections[0])
        selections[1] = rng.choice(
            [o for o in orders if o != selections[0] and displayed_leads(foe, o) == leads]
        )
    worlds = [
        NativeBattle([own, team], seed.to_bytes(32), players=("Alice", "Bob")) for team in foes
    ]

    matched = 0
    while channel(worlds[0]) == channel(worlds[1]):
        assert_same_inputs(inputs(worlds[0]), inputs(worlds[1]))
        if worlds[0].engine.over:
            return matched, False
        if worlds[0].engine.turn > 0:
            secrets = [battle.engine.request_json(OPPONENT) for battle in worlds]
            matched += secrets[0] != secrets[1]
        step = rng.randrange(2**32)
        for battle, (a, b, c, d) in zip(worlds, selections, strict=True):
            acting = battle.acting_sides()
            if OPPONENT in acting:
                before = inputs(battle)
                if battle.engine.turn == 0:
                    battle.submit(OPPONENT, (encode_team_pair(a, b), encode_team_pair(c, d)))
                else:
                    act(battle, OPPONENT, step)
                if PLAYER in acting:
                    # The opponent has committed. The player must not notice.
                    assert_same_inputs(before, inputs(battle))
            if PLAYER in acting:
                act(battle, PLAYER, step + 1)
    left, right = (inputs(battle)[0] for battle in worlds)
    return matched, any(not torch.equal(a, b) for a, b in zip(left, right, strict=True))


SECRETS = ("stat points", "selection")


@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    own=st.sampled_from(TEAMS),
    foe=st.sampled_from(TEAMS),
    secret=st.sampled_from(SECRETS),
    seed=st.integers(0, 2**64 - 1),
)
def test_equal_channels_give_equal_inputs(own, foe, secret, seed):
    play_twins(own, foe, secret, seed)


@pytest.mark.parametrize("secret", SECRETS)
def test_secrets_stay_hidden_for_a_while_and_then_matter(secret):
    """The theorem is not vacuous: differing worlds agree for turns, then come apart."""
    outcomes = [play_twins(TEAMS[0], TEAMS[2], secret, seed) for seed in range(20)]
    print(outcomes)
    assert any(matched > 3 for matched, _ in outcomes)
    assert any(revealed for _, revealed in outcomes)

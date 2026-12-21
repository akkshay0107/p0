"""Stable player-visible roster identities and move histories."""

import json

import pytest
from pikapro.rl import ChannelSession

from p0.format_config import FORMAT
from p0.pikapro.seat import Move, Seat


@pytest.fixture
def seat() -> Seat:
    team = "]".join(
        (
            "Ditto||ChoiceScarf|Imposter|transform|Bold|||||50|",
            "Smeargle||ChoiceScarf|OwnTempo|transform|Jolly|||||50|",
            "Koraidon||RustedSword|OrichalcumPulse|collisioncourse|Adamant|||||50|",
            "Pikachu||LeppaBerry|Static|tackle|Timid|||||50|",
            "Eevee|||Adaptability|protect|Timid|||||50|",
            "Pawmot|||IronFist|revivalblessing|Jolly|||||50|",
        )
    )
    party = []
    for packed in team.split("]"):
        name, _, item, ability, moves, *_ = packed.split("|")
        party.append(
            {
                "ident": f"p1: {name}",
                "details": f"{name}, L50",
                "condition": "150/150",
                "active": False,
                "item": item,
                "baseAbility": ability,
                "ability": ability,
                "moves": moves.split(","),
                "stats": dict.fromkeys(("atk", "def", "spa", "spd", "spe"), 100),
            }
        )
    preview = {"teamPreview": True, "side": {"name": "Alice", "id": "p1", "pokemon": party}}
    session = ChannelSession(FORMAT.battle_format, username="Alice")
    session.feed_many(
        [
            "|player|p1|Alice|1",
            "|player|p2|Bob|1",
            "|gametype|doubles",
            "|teampreview",
            *(f"|poke|p2|{mon['details']}|" for mon in party),
            "|request|" + json.dumps(preview),
        ]
    )
    return Seat(session.view, preview, f"|showteam|p2|{team}")


def test_transform_preserves_roster_equality_and_hashing(seat):
    first, second, target, *_ = seat.team.values()
    identities = {first: 0, second: 1}
    first.transform(target)
    second.transform(target)
    one = seat.team["p1: Ditto"]
    two = tuple(seat.team.values())[0]
    other = seat.team["p1: Smeargle"]
    assert tuple(one.moves) == tuple(other.moves) == ("collisioncourse",)
    assert one == two and two == one
    assert one == first and first == one
    assert one != other
    assert hash(one) == hash(first) == hash(two)
    assert identities[one] == 0 and identities[other] == 1
    first.leave()
    assert identities[first] == 0 and tuple(first.moves) == ("transform",)


@pytest.mark.parametrize(
    ("name", "limit"),
    [("protect", 8), ("heatwave", 12), ("thunderbolt", 16), ("tackle", 20), ("revivalblessing", 1)],
)
def test_champions_move_limits(name, limit):
    move = Move.from_id(name)
    assert move.current_pp == move.max_pp == limit


def test_transform_preserves_one_pp_limit(seat):
    member = seat.team["p1: Ditto"]
    member.transform(seat.team["p1: Pawmot"])
    copied = member.moves["revivalblessing"]
    assert copied.current_pp == copied.max_pp == 1


@pytest.mark.parametrize(("ability", "expected"), [("ripen", 20), ("static", 10)])
def test_leppa_restores_spent_pp_up_to_the_limit(seat, ability, expected):
    member = seat.team["p1: Pikachu"]
    member.ability = ability
    move = member.moves["tackle"]
    for _ in range(20):
        member.apply("|move|p1a: Pikachu|Tackle|p2a: Eevee".split("|"), 0)
    assert move.current_pp == 0
    line = "|-activate|p1a: Pikachu|item: Leppa Berry|Tackle|[consumed]"
    member.apply(line.split("|"), 0)
    assert move.current_pp == expected
    member.apply(line.split("|"), 0)
    assert move.current_pp == move.max_pp
    with pytest.raises(KeyError, match="unknownmove"):
        member.apply(line.replace("Tackle", "Unknown Move").split("|"), 0)

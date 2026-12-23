"""Check the policy slots and wire orders for private Showdown requests."""

import json
from pathlib import Path
from typing import Any

import pytest
from pikapro.rl import ChannelSession

from p0.battle.actions import FORCED_ACTION
from p0.battle.legality import legal_actions
from p0.format_config import FORMAT
from p0.pikapro.actions import to_choice
from p0.pikapro.seat import Seat


def _seat(
    request: dict[str, Any],
    foes: tuple[str, str] = ("Blissey", "Snorlax"),
    *,
    events: tuple[str, ...] = (),
) -> Seat:
    side = request["side"]
    role = side["id"]
    foe = "p1" if role == "p2" else "p2"
    session = ChannelSession(FORMAT.battle_format, username=side["name"])
    preview = {
        "teamPreview": True,
        "side": {
            **side,
            "pokemon": [
                {**mon, "condition": "150/150", "active": False} for mon in side["pokemon"]
            ],
        },
    }
    session.feed_many(
        [
            f"|player|{role}|{side['name']}|1",
            f"|player|{foe}|Bob|1",
            "|gametype|doubles",
            "|teampreview",
            *(f"|poke|{foe}|{name}, L50|" for name in foes),
            "|request|" + json.dumps(preview),
        ]
    )
    sheet = "]".join(f"{name}|||noability|protect|Timid" for name in foes)
    seat = Seat(session.view, preview, f"|showteam|{foe}|{sheet}")
    lines = [
        "|start",
        *(f"|switch|{foe}{pos}: {name}|{name}, L50|100/100" for pos, name in zip("ab", foes)),
        *(
            f"|switch|{role}{pos}: {mon['ident'][4:]}|{mon['details']}|{mon['condition']}"
            for pos, mon in zip("ab", side["pokemon"])
        ),
    ]
    lines.extend(events)
    session.feed_many([*lines, "|request|" + json.dumps(request)])
    seat.refresh(session.view, request, lines)
    return seat


def test_called_dive_continuation_is_a_forced_move():
    request_path = Path(__file__).parents[1] / "fixtures" / "called_move_request.json"
    request = json.loads(request_path.read_text())
    seat = _seat(
        request,
        ("Blastoise", "Pikachu"),
        events=(
            "|faint|p2b: Scovillain",
            "|switch|p2b: Trevenant|Trevenant, L50|100/100",
            "|faint|p2b: Trevenant",
            "|switch|p2b: Milotic|Milotic, L50|100/100",
            "|faint|p2b: Milotic",
            "|-prepare|p2a: Espeon|Dive|p1a: Blastoise",
        ),
    )
    active = seat.active_pokemon[0]
    assert active is not None
    assert tuple(active.base_moves) == ("drainingkiss", "charm", "imprison", "copycat")
    assert seat.request is not None
    assert tuple(move["id"] for move in seat.request["active"][0]["moves"]) == ("dive",)
    assert tuple(active.moves) == ("dive",)
    assert legal_actions(seat.decision, 0) == (FORCED_ACTION,)
    assert legal_actions(seat.decision, 1) == (0,)
    assert str(to_choice(seat, request, (FORCED_ACTION, 0))) == "move 1, pass"


def _houndstone_request(second: dict[str, Any]) -> dict[str, Any]:
    return {
        "active": [{"moves": [_request_move("Rest", "self", disabled=False)]}, second],
        "side": {
            "name": "Alice",
            "id": "p1",
            "pokemon": [
                _request_pokemon("p1: Rotom", "Rotom-Wash, L50", "157/157", ["rest"]),
                _request_pokemon(
                    "p1: Houndstone", "Houndstone, L50, M", "179/179", ["facade", "uproar"]
                ),
            ],
        },
    }


def test_locked_own_move_is_a_forced_move():
    request = _houndstone_request({"moves": [{"move": "Uproar", "id": "uproar"}], "trapped": True})
    seat = _seat(request)
    assert legal_actions(seat.decision, 1) == (FORCED_ACTION,)
    assert str(to_choice(seat, request, (9, FORCED_ACTION))) == "move 1, move 1"


def test_sole_enabled_move_with_a_target_is_not_forced():
    request = _houndstone_request(
        {
            "moves": [
                _request_move("Facade", "normal", disabled=False),
                _request_move("Uproar", "randomNormal", disabled=True),
            ]
        }
    )
    assert legal_actions(_seat(request).decision, 1) == (8, 10, 11)


def _request_move(name: str, target: str, *, disabled: bool) -> dict[str, object]:
    return {
        "move": name,
        "id": name.replace(" ", "").lower(),
        "pp": 8,
        "maxpp": 8,
        "target": target,
        "disabled": disabled,
    }


def _request_pokemon(
    ident: str, details: str, condition: str, moves: list[str]
) -> dict[str, object]:
    return {
        "ident": ident,
        "details": details,
        "condition": condition,
        "active": True,
        "stats": {"atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100},
        "moves": moves,
        "baseAbility": "noability",
        "item": "",
        "pokeball": "pokeball",
        "ability": "noability",
        "commanding": False,
        "reviving": False,
    }


def test_revive_request_offers_only_fainted_members_to_the_user_slot():
    pawmot = _request_pokemon("p1: Pawmot", "Pawmot, L50, M", "120/150", ["revivalblessing"])
    pawmot["reviving"] = True
    raichu = _request_pokemon("p1: Raichu", "Raichu, L50, F", "130/130", ["thunderbolt"])
    vivillon = _request_pokemon("p1: Vivillon", "Vivillon, L50, F", "0 fnt", ["hurricane"])
    vivillon["active"] = False
    pikachu = _request_pokemon("p1: Pikachu", "Pikachu, L50, F", "110/110", ["thunderbolt"])
    pikachu["active"] = False
    # Showdown's request after Pawmot's Revival Blessing asks only Pawmot's slot.
    request = {
        "forceSwitch": [True, False],
        "side": {
            "name": "Alice",
            "id": "p1",
            "pokemon": [pawmot, raichu, vivillon, pikachu],
        },
    }

    seat = _seat(
        request,
        events=(
            "|switch|p1b: Vivillon|Vivillon, L50, F|100/100",
            "|faint|p1b: Vivillon",
            "|switch|p1b: Raichu|Raichu, L50, F|130/130",
            "|move|p1a: Pawmot|Revival Blessing|p1a: Pawmot",
        ),
    )
    # Vivillon is roster index 2, so its switch action is 1 + 2 = 3. Pikachu is
    # healthy on the bench and is not offered; Raichu's slot can only pass.
    assert legal_actions(seat.decision, 0) == (3,)
    assert legal_actions(seat.decision, 1) == (0,)
    assert str(to_choice(seat, request, (3, 0))) == "switch 3, pass"
    assert request["side"]["pokemon"][2]["ident"] == "p1: Vivillon"


@pytest.mark.parametrize(
    ("trapping", "can_switch"),
    (
        ({}, True),
        ({"maybeTrapped": True}, True),
        ({"trapped": True}, False),
        ({"maybeTrapped": True, "trapped": True}, False),
    ),
)
def test_only_confirmed_trapping_blocks_switches(
    trapping: dict[str, bool], can_switch: bool
) -> None:
    move = {"move": "Protect", "id": "protect", "pp": 8, "maxpp": 8, "target": "self"}
    pokemon = [
        {
            "ident": f"p1: {species}",
            "details": f"{species}, L50",
            "condition": "100/100",
            "active": index < 2,
            "moves": ["protect"],
            "baseAbility": ability,
            "item": "",
            "stats": dict.fromkeys(("atk", "def", "spa", "spd", "spe"), 100),
        }
        for index, (species, ability) in enumerate(
            (("Incineroar", "intimidate"), ("Raichu", "static"), ("Charizard", "blaze"))
        )
    ]
    request = {
        "active": [{"moves": [move]}, {"moves": [move], **trapping}],
        "side": {"name": "Alice", "id": "p1", "pokemon": pokemon},
    }

    # Charizard is roster slot 2: its switch action is 2 + 1 = 3.
    assert (3 in legal_actions(_seat(request).decision, 1)) is can_switch

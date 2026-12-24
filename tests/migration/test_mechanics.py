"""Differential M-D mechanics tests with independent, case-specific postconditions."""

import json
import random
from itertools import permutations
from typing import Any

import numpy as np
import pytest
import torch
from pikapro.showdown import BattleRoom, to_id

from p0.battle.legality import action_mask, second_action_mask
from p0.format_config import DECISION_STEP_LIMIT, FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import (
    CAT_EFFECT_START,
    CAT_IDX_STAT_PROVENANCE,
    EFFECT_CATEGORICAL_WIDTH,
    NUM_IDX_HP_FRACTION,
    NUM_IDX_LEVEL_STATS,
    NUM_IDX_MOVE_LAST,
    NUM_IDX_MOVE_PP,
    TOKEN_IDX_GLOBAL_FIELD,
    StatProvenance,
    effect_num_slice,
)
from p0.model.tokenizer import tokenizer
from p0.pikapro.actions import RetryChoice, to_choice
from p0.pikapro.live import LiveBattle
from p0.pikapro.native import NativeBattle
from p0.pikapro.seat import Name
from tests.migration.conftest import PLAYERS, ROOT, Decision, _capture, replay_showdown
from tests.migration.reference_battle import ChannelBattle
from tests.migration.test_requests import COMMANDER

pytestmark = pytest.mark.migration

# Keep leads in roster order so an explicit p0 action pair identifies a
# particular move and target independently of the engine's choice list.
GOLD = "Gholdengo||LeppaBerry|GoodasGold|makeitrain,nastyplot,protect,shadowball|Modest|32,,,32,,2|N|||50|"
CHOMP = "Garchomp|||RoughSkin|dragonclaw,earthquake,protect,rockslide|Adamant|32,32,,,,2|M|||50|"
BIRD = "Corviknight|||Pressure|bravebird,tailwind,protect,ironhead|Bold|32,,17,,17,|M|||50|"
KING = "Kingambit|||Pressure|kowtowcleave,ironhead,protect,suckerpunch|Bold|32,,17,,17,|M|||50|"
AERO = "Aerodactyl|||Pressure|wideguard,tailwind,protect,rockslide|Bold|32,,17,,17,|M|||50|"
TEA = "Sinistcha|||Hospitality|ragepowder,lifedew,protect,shadowball|Bold|32,,17,,17,|N|||50|"
MILO = "Milotic|||Competitive|scald,lifedew,protect,icywind|Bold|32,,17,,17,|F|||50|"
GRASS = "Rillaboom|||GrassySurge|fakeout,grassyglide,protect,woodhammer|Adamant|32,32,,,,2|M|||50|"
WIND = "Whimsicott|||Prankster|taunt,moonblast,protect,tailwind|Timid|32,,,2,,32|M|||50|"
SLOWBRO = "Slowbro|||regenerator|round,psychic,protect,substitute|Bold|32,,17,,17,|F|||50|"
PELIPPER = "Pelipper|||drizzle|hurricane,tailwind,protect,wideguard|Bold|32,,17,,17,|F|||50|"
DITTO = "Ditto|||imposter|transform|Bold|32,,17,,17,|N|||50|"

BASE = json.loads((ROOT / "fixtures/showdown.json").read_text())["teams"]
_, _, INCIN, INDEEDEE, _, _ = BASE[0].split("]")
FISH, GIRAFFE, HEATRAN, DRAGO, _, _ = BASE[1].split("]")


def team(first: str, second: str) -> str:
    reserves = [HEATRAN, DRAGO, GRASS, WIND, BIRD, KING]
    return "]".join([first, second] + [m for m in reserves if m not in (first, second)][:4])


def shown_forms(log: list[str]) -> dict[str, str]:
    """Read each active form from the public log, without either seat's tracker."""
    forms = {}
    for line in log:
        match line.split("|"):
            case [
                _,
                "switch" | "drag" | "replace" | "detailschange" | "-formechange",
                mon,
                form,
                *_,
            ]:
                forms[mon[:3]] = to_id(form.split(",")[0])
            case [_, "-transform", mon, target, *_]:
                forms[mon[:3]] = forms[target[:3]]
            case [_, "swap", mon, position, *_]:
                slot, other = mon[:3], mon[:2] + "ab"[int(position)]
                forms[slot], forms[other] = forms[other], forms[slot]
            case [_, "faint", mon, *_]:
                forms.pop(mon[:3], None)
    return forms


class Trace:
    def __init__(self, teams: list[str], seed: bytes = bytes(16)):
        self.teams = teams
        self.seed = seed
        self.battle = ChannelBattle(teams, seed.ljust(32, b"\0"), players=PLAYERS)
        self.native = NativeBattle(teams, seed.ljust(32, b"\0"), players=PLAYERS)
        self.sheets = self.native.engine.open_team_sheets()
        self.requests: list[list[dict]] = [[], []]
        self.orders: list[str] = []
        self.errors: list[list[tuple[int, str]]] = [[], []]
        self.builder = ObservationBuilder(default_runtime_resources())
        self.decisions: list[list[Decision]] = [[], []]

        self.check_views()

    def check_views(self):
        assert self.native.acting_sides() == self.battle.acting_sides()
        assert self.native.engine.over == self.battle.engine.over
        assert self.native.engine.winner == self.battle.engine.winner
        for side in (0, 1):
            context = (
                f"seed {self.seed.hex()} turn {self.battle.engine.turn} seat {side} "
                f"after {self.orders[-2:]}"
            )
            actual = self.native.observation_view(side)
            reference = self.battle.observation_view(side)
            if not self.battle.engine.over:
                assert actual.request == json.loads(self.battle.engine.request_json(side)), context
            assert actual.spatial_events == reference.spatial_events, context
            assert actual.decision == reference.decision, context
            # The two trackers share code, so agreement alone cannot show a
            # stale form. A seat may know that Greninja is Greninja-Bond, and
            # which of its own Pokemon is a disguised Zoroark.
            log = self.battle.engine.log(side)
            for slot, form in shown_forms(log).items():
                species = actual._slots[slot].species
                own_zoroark = slot[:2] == actual.player_role and species == "zoroark"
                if not own_zoroark:
                    assert species.replace("greninjabond", "greninja") == form, (context, slot)
            if not any("|illusion|" in sheet.lower() for sheet in self.teams):
                # Without Illusion, Pikapro tracks types and boosts independently.
                view: Any = self.battle.engine.view(side)
                for tracked, shown in (
                    (actual.active_pokemon, view.active_pokemon),
                    (actual.opponent_active_pokemon, view.opponent_active_pokemon),
                ):
                    for mon, row in zip(tracked, shown, strict=True):
                        if mon is None or row is None or mon.fainted or row.fainted:
                            continue
                        types = [
                            t.name.lower() for t in mon.types if t.name != "THREE_QUESTION_MARKS"
                        ]
                        assert types == list(row.types), (context, mon.identity)
                        assert mon.boosts == dict(row.boosts), (context, mon.identity)
                if not self.battle.engine.over:
                    # Sheets and announced changes disclose every opposing item.
                    party = json.loads(self.battle.engine.request_json(1 - side))["side"]["pokemon"]
                    held = {mon["ident"]: mon["item"] or None for mon in party}
                    names = (
                        f"p{2 - side}: " + s.split("|")[0] for s in self.teams[1 - side].split("]")
                    )
                    foes = actual.opponent_team.values()
                    for name, mon in zip(names, foes, strict=True):
                        # Requests omit the two members left behind at preview.
                        assert name not in held or mon.item == held[name], (context, name)
            if actual.request is not None:
                for mon in actual.request["side"]["pokemon"]:
                    if mon["active"] and not mon["condition"].endswith("fnt"):
                        ability = actual.team[mon["ident"]].ability
                        assert ability == mon["ability"], (context, mon["ident"])
            native = self.builder.build(actual)
            expected = self.builder.build(reference)
            if (
                self.seed.hex() == "5add5e8e27b449f94b41e6522c1df530"
                and side == 1
                and self.battle.engine.turn == 10
            ):
                row = 7 if self.battle.engine.over else 8
                assert expected.categorical[row, 0] == 183 and expected.categorical[row, 2] == 0
                assert (
                    expected.numerical[row, 19] == 19 / 20 and expected.numerical[row, 22] == 9 / 12
                )
                # The disguise's Flamethrower gives the fallback spread a second
                # special attack. Indeedee's own sheet is unchanged since preview.
                preview = self.decisions[side][0].observation
                assert preview.categorical[7, 0] == 183
                torch.testing.assert_close(
                    expected.numerical[row, 38:42], preview.numerical[7, 38:42], rtol=0, atol=0
                )
            for field in ("categorical", "numerical", "spatial_cat", "spatial_num"):
                torch.testing.assert_close(
                    getattr(native, field),
                    getattr(expected, field),
                    rtol=0,
                    atol=0,
                    msg=lambda detail: f"{context} {field} {detail}",
                )

    def step(self, actions: dict[int, tuple[int, int]], *, retry_rng: random.Random | None = None):
        engine = self.battle.engine
        assert not engine.over and actions
        assert tuple(actions) == self.battle.acting_sides()
        for side in range(2):
            request = json.loads(engine.request_json(side))
            assert (side in actions) == (not request.get("wait"))
            self.requests[side].append(request)
        for side, pair in actions.items():
            self._submit(side, pair, retry_rng)
        self.check_views()

    def _submit(self, side: int, pair: tuple[int, int], retry_rng: random.Random | None):
        engine = self.battle.engine
        while True:
            view = self.battle.view(side)
            observation = self.builder.build(view)
            mask = action_mask(view.decision)
            second = second_action_mask(view.decision, pair[0])
            assert mask[0, pair[0]] and second[pair[1]]
            request = self.requests[side][-1]
            choice = to_choice(view, request, pair)
            self.decisions[side].append(
                Decision(side, request, str(choice), pair, observation, mask, second)
            )
            self.orders.append(f"p{side + 1} {choice}")
            try:
                accepted = self.battle.submit(side, pair)
            except RetryChoice as error:
                if retry_rng is None:
                    raise
                with pytest.raises(RetryChoice) as native:
                    self.native.submit(side, pair)
                assert str(native.value) == str(error)
                self.errors[side].append((len(self.requests[side]), f"|error|{error}"))
            else:
                assert str(self.native.submit(side, pair)) == str(accepted) == str(choice)
                return
            revised = json.loads(engine.request_json(side))
            assert revised != request
            self.requests[side].append(revised)
            self.check_views()
            pair = sample_pair(self, side, retry_rng)

    def compare(self, turn: int, *, finished: bool = False):
        engine = self.battle.engine
        assert engine.turn == turn and engine.over == finished
        record = dict(
            seed="sodium," + self.seed.hex(),
            orders=self.orders,
            turns=turn,
            partial=not finished,
            validateTeams=True,
            retry=any(self.errors),
        )
        (streams,) = replay_showdown(dict(teams=self.teams, games=[record]))
        self.streams = streams
        for side, lines in enumerate(streams):
            # Rejected orders are decisions too. Verify the error and its
            # position before comparing both original and revised requests.
            expected, errors = [], []
            for line in lines:
                if line.startswith("|request|"):
                    expected.append(json.loads(line[9:]))
                elif line.startswith("|error|"):
                    errors.append((len(expected), line))
            assert errors == self.errors[side]
            if errors:
                lines = [line for line in lines if not line.startswith("|error|")]
            actual = self.requests[side].copy()
            if not finished:
                actual.append(json.loads(engine.request_json(side)))
            for i, (received, reference) in enumerate(zip(actual, expected, strict=True)):
                assert received == reference, (side, i, self.seed.hex())
            # Independently decode each submitted order from Showdown party/move
            # positions. A wrong but legal target can otherwise replay perfectly.
            orders = [d.order for d in self.decisions[side]]
            submitted = (
                lines
                if finished
                else lines[: max(j for j, line in enumerate(lines) if line.startswith("|request|"))]
            )
            reference_rows = _capture(side, self.teams[side], submitted, orders)
            for i, (row, ref) in enumerate(zip(self.decisions[side], reference_rows, strict=True)):
                context = f"seed {self.seed.hex()} seat {side} decision {i}"
                assert row.actions == ref.actions, context
                np.testing.assert_array_equal(row.mask, ref.mask, strict=True, err_msg=context)
                np.testing.assert_array_equal(
                    row.second_mask, ref.second_mask, strict=True, err_msg=context
                )
                for value, target in zip(
                    row.observation.tensors(), ref.observation.tensors(), strict=True
                ):
                    torch.testing.assert_close(
                        value, target, rtol=0, atol=0, msg=lambda detail: f"{context} {detail}"
                    )
            # Compare every battle line, preserving per-seat HP and event order.
            # Only timestamps and the single-game open-sheet prompt are transport.
            logs = engine.log(side)
            observed = [
                line
                for line in logs[logs.index("|start") :]
                if not line.startswith(("|t:|", "|uhtmlchange|otsrequest|"))
            ]
            events = [
                line for line in lines[lines.index("|start") :] if not line.startswith("|request|")
            ]
            assert observed == events, (side, self.seed.hex())
            if finished:
                outcome = "|tie" if engine.winner is None else f"|win|{PLAYERS[engine.winner]}"
                assert events[-1] == outcome
        return engine.log(0)

    def live_seat(self, side: int):
        """Read the pinned Showdown stream through the end of this trace."""
        room = BattleRoom(f"battle-{FORMAT.battle_format}-1", PLAYERS[side])
        room.team = self.teams[side]
        channel = LiveBattle(room)
        for line in self.streams[side]:
            room.observe(line, to_id(room.username))
            channel.feed(room, [line])
        assert room.ended == self.battle.engine.over and channel.seat is not None
        return channel.seat

    def observations(self, side: int):
        """Check the current boundary on both native and Showdown-fed live seats."""
        for seat in (self.native.observation_view(side), self.live_seat(side)):
            yield self.builder.build(seat)


def opening(first: str, second: str):
    trace = Trace([first, second])
    trace.step({0: (1, 15), 1: (1, 15)})
    assert trace.orders == ["p1 team 1234", "p2 team 1234"]
    return trace


def test_two_pressure_users_cost_three_pp_even_behind_wide_guard():
    trace = opening(team(GOLD, CHOMP), team(AERO, KING))
    for expected in (5, 2, 8):
        trace.step({0: (9, 19), 1: (9, 19)})
        for member in leads(trace):
            assert member.moves["makeitrain"].current_pp == expected
    events = trace.compare(4)
    requests = trace.requests[0][1:] + [json.loads(trace.battle.engine.request_json(0))]
    moves = [r["active"][0]["moves"][0] for r in requests]
    assert [(m["id"], m["pp"], m["maxpp"]) for m in moves] == [
        ("makeitrain", n, 8) for n in (8, 5, 2, 8)
    ]
    assert events.count("|-enditem|p1a: Gholdengo|Leppa Berry|[eat]") == 1
    for target in ("p2a: Aerodactyl", "p2b: Kingambit"):
        assert events.count(f"|-activate|{target}|move: Wide Guard") == 3
    assert not any(line.startswith(("|-damage|", "|-unboost|")) for line in events)


@pytest.mark.parametrize("seed, suffix", [(0, ""), (1, "|[miss]")], ids=["hit", "miss"])
def test_each_round_user_spends_pp_and_records_its_own_move(seed, suffix):
    evasive = "Alakazam|||magicguard|doubleteam,skillswap,calmmind,psychic|Timid|32,,,2,,32,||||50|"
    teams = [team(SLOWBRO, CHOMP.replace("dragonclaw", "round")), team(evasive, MILO)]
    trace = Trace(teams, seed.to_bytes(16, "big"))
    trace.step({0: (1, 15), 1: (1, 15)})
    trace.step({0: (10, 10), 1: (9, 19)})
    events = trace.compare(2)
    assert [line for line in events if line.startswith("|move|p1")] == [
        "|move|p1b: Garchomp|Round|p2a: Alakazam",
        "|move|p1a: Slowbro|Round|p2a: Alakazam|[from] move: Round" + suffix,
    ]
    # The private request proves PP expenditure. The opponent saw both uses.
    request = trace.live_seat(0).request
    assert request is not None
    for slot in request["active"]:
        move = slot["moves"][0]
        assert (move["id"], move["pp"], move["maxpp"]) == ("round", 15, 16)
    for side, first in enumerate((0, 6)):
        for obs in trace.observations(side):
            rows = obs.numerical[first : first + 2]
            assert rows[:, NUM_IDX_MOVE_PP].tolist() == [15 / 16, 15 / 16]
            assert rows[:, NUM_IDX_MOVE_LAST].tolist() == [1, 1]


def test_regenerator_switch_preserves_announced_hp_for_each_seat():
    trace = opening(team(SLOWBRO, CHOMP), team(PELIPPER, MILO))
    trace.step({0: (24, 19), 1: (10, 19)})
    trace.step({0: (3, 19), 1: (19, 19)})
    trace.compare(3)
    for side, row, hp in ((0, 2, "150/202"), (1, 8, "74/100")):
        lines = trace.streams[side]
        heal = f"|-heal|p1a: Slowbro|{hp}|[from] ability: Regenerator|[silent]"
        assert lines[lines.index(heal) + 1].startswith("|switch|p1a: Heatran|")
        current, maximum = map(int, hp.split("/"))
        for obs in trace.observations(side):
            assert obs.numerical[row, NUM_IDX_HP_FRACTION] == current / maximum


DELPHOX = "Delphox|||magician|psychic,flamethrower,protect,shadowball|Timid|32,,,2,,32,||||50|"
FLORGES = "Florges||Leftovers|symbiosis|moonblast,calmmind,protect,psychic|Bold|32,,17,,17,|F|||50|"
COVET = "Sylveon|||pixilate|covet,calmmind,protect,psychic|Modest|32,,,32,,2||||50|"


@pytest.mark.parametrize(
    "first, second, action, holders, event",
    [
        (
            DELPHOX,
            CHOMP,
            10,
            (0, 6),
            "|-item|p1a: Delphox|{}|[from] ability: Magician|[of] p2a: Milotic",
        ),
        (COVET, CHOMP, 10, (0, 6), "|-item|p1a: Sylveon|{}|[from] move: Covet|[of] p2a: Milotic"),
        (
            INDEEDEE,
            FLORGES,
            19,
            (0, 1),
            "|-activate|p1b: Florges|ability: Symbiosis|{}|[of] p1a: Indeedee",
        ),
    ],
    ids=["magician", "covet", "symbiosis"],
)
def test_item_transfer_updates_both_holders(first, second, action, holders, event):
    # The line names the giver only as a source, with no -enditem of its own.
    trace = opening(team(first, second), team(MILO.replace("|||", "||Leftovers|"), GIRAFFE))
    trace.step({0: (action, 19), 1: (14, 14)})
    assert event.format("Leftovers") in trace.compare(2)
    for side in (0, 1):
        # Each seat's own side occupies the first six rows.
        receiver, giver = ((row + 6 * side) % 12 for row in holders)
        for obs in trace.observations(side):
            assert obs.categorical[receiver, 2] == tokenizer.items["leftovers"]
            assert obs.categorical[giver, 2] == 0


def test_weather_age_counts_from_activation_until_replaced():
    trace = opening(team(WIND, CHOMP).replace("taunt", "sunnyday"), team(PELIPPER, MILO))
    trace.step({0: (19, 19), 1: (19, 19)})
    trace.step({0: (9, 19), 1: (19, 19)})
    events = trace.compare(3)
    assert [line for line in events if line.startswith("|-weather|")] == [
        "|-weather|RainDance|[from] ability: Drizzle|[of] p2a: Pelipper",
        "|-weather|RainDance|[upkeep]",
        "|-weather|SunnyDay",
        "|-weather|SunnyDay|[upkeep]",
    ]
    for side in (0, 1):
        rain = trace.decisions[side][-1].observation
        sun = trace.builder.build(trace.live_seat(side))
        for obs, weather, age in ((rain, "RAINDANCE", 2), (sun, "SUNNYDAY", 1)):
            assert (
                obs.categorical[TOKEN_IDX_GLOBAL_FIELD, CAT_EFFECT_START]
                == tokenizer.weathers[Name(weather)]
            )
            assert obs.numerical[TOKEN_IDX_GLOBAL_FIELD, effect_num_slice(0)][1] == age


def test_champions_flip_turn_and_eject_button_interrupt_the_same_move():
    trace = opening(team(FISH, GIRAFFE), team(INCIN, CHOMP))
    trace.step({0: (15, 20), 1: (11, 19)})
    pending = trace.compare(1)
    assert pending[-1] == "|-enditem|p2a: Incineroar|Eject Button"
    for side in (0, 1):
        mask = action_mask(trace.battle.view(side).decision)
        assert [np.flatnonzero(row).tolist() for row in mask] == [[3, 4], [0]]
    trace.step({0: (3, 0), 1: (3, 0)})
    events = trace.compare(2)
    assert [e for e in events if e.startswith("|move|p1b:")] == [
        "|move|p1b: Farigiraf|Psychic|p2a: Heatran"
    ]
    assert not any(e.startswith("|move|p2a: Incineroar") for e in events)


def test_only_the_non_grass_attacker_is_redirected_by_rage_powder():
    trace = opening(team(CHOMP, GRASS), team(TEA, MILO))
    trace.step({0: (11, 26), 1: (9, 14)})
    assert trace.orders[2] == "p1 move 1 2, move 4 2"
    events = trace.compare(1)
    assert [e for e in events if e.startswith("|move|p1")] == [
        "|move|p1a: Garchomp|Dragon Claw|p2a: Sinistcha",
        "|move|p1b: Rillaboom|Wood Hammer|p2b: Milotic",
    ]
    assert trace.battle.acting_sides() == (1,)
    assert trace.battle.view(1).decision.slots[1].force_switch


@pytest.mark.parametrize("target", [1, 2])
def test_psychic_terrain_protects_only_the_grounded_target(target):
    trace = opening(team(INCIN, CHOMP), team(INDEEDEE, BIRD))
    trace.step({0: (14 + target, 19), 1: (25, 14)})
    events = trace.compare(2)
    assert ("|-activate|p2a: Indeedee|move: Psychic Terrain" in events) == (target == 1)
    assert ("|cant|p2b: Corviknight|flinch" in events) == (target == 2)
    assert ("|-sidestart|p2: Bob|move: Tailwind" in events) == (target == 1)
    assert any(e.startswith("|-damage|p2b:") for e in events) == (target == 2)


@pytest.mark.parametrize("target", [1, 2])
def test_prankster_taunt_cannot_disable_a_dark_target(target):
    trace = opening(team(WIND, GIRAFFE), team(KING, MILO))
    trace.step({0: (9 + target, 14), 1: (16, 14)})
    events = trace.compare(2)
    assert ("|-immune|p2a: Kingambit" in events) == (target == 1)
    assert ("|cant|p2b: Milotic|move: Taunt|Life Dew" in events) == (target == 2)
    assert any(e.startswith("|move|p2b: Milotic|Life Dew|") for e in events) == (target == 1)
    assert trace.battle.view(1).decision.slots[1].move_targets[1] == (() if target == 2 else (0,))


def test_intimidate_triggers_distinct_counterboosts():
    trace = opening(team(INCIN, CHOMP), team(MILO, KING.replace("Pressure", "Defiant")))
    events = trace.compare(1)
    assert [e for e in events if e.startswith(("|-boost|", "|-unboost|"))] == [
        "|-unboost|p2a: Milotic|atk|1",
        "|-boost|p2a: Milotic|spa|2",
        "|-unboost|p2b: Kingambit|atk|1",
        "|-boost|p2b: Kingambit|atk|2",
    ]


@pytest.mark.parametrize("tailwind", [False, True])
def test_tailwind_reorders_moves_already_queued(tailwind):
    trace = opening(team(WIND, GIRAFFE), team(CHOMP, MILO))
    trace.step({0: (24 if tailwind else 19, 20), 1: (11, 14)})
    events = trace.compare(2)
    moves = [e.split("|")[3] for e in events if e.startswith("|move|")]
    assert moves == (
        ["Tailwind", "Psychic", "Dragon Claw", "Life Dew"]
        if tailwind
        else ["Protect", "Dragon Claw", "Life Dew", "Psychic"]
    )


def test_second_trick_room_cancels_the_first_in_the_same_turn():
    trace = opening(team(INDEEDEE.replace("Protect", "TrickRoom"), GIRAFFE), team(CHOMP, MILO))
    trace.step({0: (19, 24), 1: (19, 14)})
    events = trace.compare(2)
    assert [e for e in events if e.startswith("|-field") and "Trick Room" in e] == [
        "|-fieldstart|move: Trick Room|[of] p1a: Indeedee",
        "|-fieldend|move: Trick Room",
    ]
    for side in (0, 1):
        assert all(field.name != "TRICK_ROOM" for field in trace.battle.view(side).fields)


# All ordered matchups, including the reverse seat assignment. These are
# development cases. They must not become part of a future blind evaluation.
TEAMS = [
    team(GOLD, CHOMP),
    team(AERO, KING),
    team(INCIN, GIRAFFE),
    team(INDEEDEE, BIRD),
    team(WIND, MILO),
]


@pytest.mark.parametrize(
    "seed,matchup", enumerate(list(permutations(range(len(TEAMS)), 2)) * 5, start=13000)
)
def test_seeded_games_match_every_request_and_battle_event(seed, matchup):
    play_seeded([TEAMS[i] for i in matchup], seed)


def sample_pair(trace: Trace, side: int, rng: random.Random) -> tuple[int, int]:
    decision = trace.battle.view(side).decision
    first = int(rng.choice(np.flatnonzero(action_mask(decision)[0])))
    second = int(rng.choice(np.flatnonzero(second_action_mask(decision, first))))
    return first, second


def play_seeded(teams: list[str], seed: int, *, retries: bool = False) -> Trace:
    rng = random.Random(seed)
    trace = Trace(teams, rng.randbytes(16))
    for _ in range(DECISION_STEP_LIMIT):
        actions = {side: sample_pair(trace, side, rng) for side in trace.battle.acting_sides()}
        trace.step(actions, retry_rng=rng if retries else None)
        if trace.battle.engine.over:
            break
    assert trace.battle.engine.over
    for side in (0, 1):
        assert trace.battle.engine.log(side) == trace.native.engine.log(side)
    trace.compare(trace.battle.engine.turn, finished=True)
    return trace


REGRESSIONS = json.loads((ROOT / "fixtures/seat-regressions.json").read_text())


@pytest.mark.parametrize("case", REGRESSIONS["games"])
def test_seat_regression(case):
    game = REGRESSIONS["games"][case]
    teams = [REGRESSIONS["teams"][i] for i in game["matchup"]]
    trace = play_seeded(teams, game["seed"], retries=case == "trapped-switch")
    if case == "trapped-switch":
        assert sum(map(len, trace.errors)) == 1
        assert "trapped" in next(error for seat in trace.errors for _, error in seat)
    if case == "wandering-spirit":
        # The final switch has no subsequent request to restore Pelipper's ability.
        outgoing = trace.requests[1][-1]["side"]["pokemon"][1]
        assert outgoing["ident"] == "p2: Pelipper" and outgoing["ability"] == "mummy"
        assert trace.live_seat(1).team["p2: Pelipper"].ability == "keeneye"


MECHANICS = json.loads((ROOT / "fixtures/mechanics.json").read_text())


def interaction_team(first: str, second: str) -> str:
    return "]".join([first, second, *MECHANICS["reserves"]])


@pytest.mark.parametrize("name", MECHANICS["cases"])
def test_champions_interaction(name):
    """Check a forced interaction against frozen and live pinned Showdown."""
    case = MECHANICS["cases"][name]
    leads = [MECHANICS["sets"][key] for key in case["leads"]]
    teams = [interaction_team(leads[i], leads[i + 1]) for i in (0, 2)]
    trace = Trace(teams, bytes.fromhex(case["seed"]))
    trace.step({0: (1, 15), 1: (1, 15)})
    trace.step({i: (a, b) for i, (a, b) in enumerate(case["actions"])})
    assert trace.orders == [
        "p1 team 1234",
        "p2 team 1234",
        "p1 " + case["orders"][0],
        "p2 " + case["orders"][1],
    ]
    events = trace.compare(case["turn"])
    # Hold the initial switch-ins fixed and check every subsequent effect,
    # including activations on entry, from the first player's perspective.
    start = events.index("|start")
    lines = [
        line
        for line in events[start + 1 :]
        if not line.startswith(("|t:|", "|uhtmlchange|otsrequest|", "|turn|", "|upkeep"))
        and line != "|"
    ]
    assert [line.split("|")[2][:3] for line in lines[:4]] == ["p1a", "p1b", "p2a", "p2b"]
    assert lines[4:] == case["events"]


def test_encore_forces_consecutive_gigaton_hammers_through_disable():
    tinkaton = (
        "Tinkaton|||owntempo|gigatonhammer,swordsdance,protect,substitute|Hardy|32,,17,,17,||||50|"
    )
    dragapult = (
        "Dragapult|||clearbody|protect,disable,substitute,dragonclaw|Hardy|32,,17,,17,||||50|"
    )
    alakazam = "Alakazam|||magicguard|protect,encore,substitute,psychic|Hardy|32,,17,,17,||||50|"
    trace = opening(
        interaction_team(tinkaton, MECHANICS["sets"]["Lucario-protect"]),
        interaction_team(dragapult, alakazam),
    )
    trace.step({0: (10, 9), 1: (9, 9)})
    trace.step({0: (14, 9), 1: (15, 15)})
    assert trace.orders[2:] == [
        "p1 move 1 1, move 1",
        "p2 move 1, move 1",
        "p1 move 2, move 1",
        "p2 move 2 1, move 2 1",
    ]
    # Only Struggle is offered. Switch out and back to expose Hammer PP.
    trace.step({0: (3, 9), 1: (9, 9)})
    trace.step({0: (1, 9), 1: (9, 9)})
    assert trace.orders[-4:] == ["p1 switch 3, move 1", "p2 move 1, move 1"] * 2
    events = trace.compare(5)
    hammer = "|move|p1a: Tinkaton|Gigaton Hammer|p2a: Dragapult"
    assert events.count(hammer) == 2
    i = events.index("|-start|p1a: Tinkaton|Disable|Gigaton Hammer")
    assert events[i + 1 : i + 4] == [
        "|move|p2b: Alakazam|Encore|p1a: Tinkaton",
        "|-start|p1a: Tinkaton|Encore",
        hammer,
    ]
    assert [m["id"] for m in trace.requests[0][3]["active"][0]["moves"]] == ["struggle"]
    requests = [*trace.requests[0][1:3], json.loads(trace.battle.engine.request_json(0))]
    moves = [r["active"][0]["moves"][0] for r in requests]
    assert [(m["id"], m["pp"], m["maxpp"], m["disabled"]) for m in moves] == [
        ("gigatonhammer", 8, 8, False),
        ("gigatonhammer", 7, 8, True),
        ("gigatonhammer", 6, 8, False),
    ]


def test_encore_replaces_stalwart_spread_move_with_single_target_dragon_pulse():
    arch = "Archaludon|||stalwart|dragonpulse,snarl,protect,substitute|Hardy|32,,17,,17,||||50|"
    wind = "Whimsicott|||prankster|protect,encore,substitute,moonblast|Hardy|32,,17,,17,||||50|"
    trace = opening(
        interaction_team(arch, MECHANICS["sets"]["Lucario-protect"]),
        interaction_team(MECHANICS["sets"]["Umbreon-protect"], wind),
    )
    trace.step({0: (10, 9), 1: (9, 9)})
    trace.step({0: (14, 9), 1: (14, 15)})
    assert trace.orders[-2:] == ["p1 move 2, move 1", "p2 move 2, move 2 1"]
    events = trace.compare(3)
    turn = events[events.index("|turn|2") :]
    i = turn.index("|-start|p1a: Archaludon|Encore")
    assert turn[i + 1] == "|move|p1a: Archaludon|Dragon Pulse|p2a: Umbreon"
    assert [line for line in turn if line.startswith("|-damage|")] == [
        "|-damage|p2a: Umbreon|76/100",
        "|-damage|p2a: Umbreon|51/100",
    ]


@pytest.mark.parametrize("swap", [False, True], ids=["retain", "skill-swap"])
def test_flash_fire_boost_survives_ability_loss(swap):
    houndoom = (
        "Houndoom|||flashfire|nastyplot,flamethrower,protect,substitute|Hardy|32,,17,,17,||||50|"
    )
    arcanine = (
        "Arcanine|||justified|flamethrower,helpinghand,protect,substitute|Hardy|32,,17,,17,||||50|"
    )
    alakazam = "Alakazam|||magicguard|protect,skillswap,calmmind,psychic|Hardy|32,,17,,17,||||50|"
    trace = opening(
        interaction_team(houndoom, MECHANICS["sets"]["Lucario-protect"]),
        interaction_team(arcanine, alakazam),
    )
    trace.step({0: (9, 9), 1: (10, 9)})
    trace.step({0: (15, 9), 1: (12, 15 if swap else 19)})
    assert trace.orders[2:] == [
        "p1 move 1, move 1",
        "p2 move 1 1, move 1",
        "p1 move 2 1, move 1",
        "p2 move 2 -2, " + ("move 2 1" if swap else "move 3"),
    ]
    # Both lines get the same critical hit. Check the defender's exact HP
    # separately so an earlier missing activation cannot hide a damage bug.
    log = trace.battle.engine.log(1)
    hit = log.index("|move|p1a: Houndoom|Flamethrower|p2a: Arcanine")
    if swap:
        assert (
            log[hit - 1]
            == "|-activate|p2b: Alakazam|Skill Swap|Flash Fire|Magic Guard|[of] p1a: Houndoom"
        )
    assert log[hit + 1 : hit + 4] == [
        "|-resisted|p2a: Arcanine|1",
        "|-crit|p2a: Arcanine",
        "|-damage|p2a: Arcanine|50/197",
    ]
    events = trace.compare(3)
    assert events.count("|-start|p1a: Houndoom|ability: Flash Fire") == 1
    assert not any(line.startswith("|-end|p1a: Houndoom|ability: Flash Fire") for line in events)
    for side, row in enumerate((0, 6)):
        for obs in trace.observations(side):
            effects = obs.categorical[row, CAT_EFFECT_START::EFFECT_CATEGORICAL_WIDTH]
            assert tokenizer.volatiles[Name("FLASHFIRE")] in effects


ZOROARK = "Zoroark|||illusion|uturn,darkpulse,taunt,flamethrower|Bold|32,,17,,17,|F|||50|"


def leads(trace: Trace):
    own = trace.native.observation_view(0).active_pokemon[0]
    seen = trace.native.observation_view(1).opponent_active_pokemon[0]
    assert own is not None and seen is not None
    return own, seen


def assert_same_opponent_view(first: Trace, second: Trace):
    assert first.native.view(0).request != second.native.view(0).request
    a, b = first.native.view(1), second.native.view(1)
    assert first.sheets == second.sheets
    assert first.native.engine.log(1) == second.native.engine.log(1)
    assert a.request == b.request and a.spatial_events == b.spatial_events
    assert a.decision == b.decision
    builder = first.builder
    for left, right in zip(builder.build(a).tensors(), builder.build(b).tensors(), strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_private_hp_differences_survive_damage_and_recovery_without_leaking():
    first = opening(team(MILO, CHOMP), team(GRASS, GIRAFFE))
    alternate = MILO.replace("32,,17,,17,", "30,,17,,17,2")
    second = opening(team(alternate, CHOMP), team(GRASS, GIRAFFE))
    assert_same_opponent_view(first, second)
    for trace, hp in ((first, "187/202"), (second, "185/200")):
        trace.step({0: (14, 19), 1: (10, 14)})
        events = trace.compare(2)
        assert f"|-heal|p1a: Milotic|{hp}|[from] Grassy Terrain" in events
        visible = trace.native.engine.log(1)
        assert "|-damage|p1a: Milotic|86/100" in visible
        assert "|-heal|p1a: Milotic|92/100|[from] Grassy Terrain" in visible
    assert_same_opponent_view(first, second)


def test_hidden_lead_is_indistinguishable_until_illusion_breaks():
    teams = [team(ZOROARK, CHOMP), team(GRASS, GIRAFFE)]
    disguised = opening(*teams)
    real = Trace(teams)
    real.step({0: (19, 12), 1: (1, 15)})
    assert real.orders == ["p1 team 4231", "p2 team 1234"]
    assert leads(disguised)[0].species == "zoroark"
    assert leads(real)[0].species == "regidrago"
    assert_same_opponent_view(disguised, real)
    a, b = disguised.native.view(1), real.native.view(1)
    builder = disguised.builder
    for trace in (disguised, real):
        assert leads(trace)[1].species == "regidrago"
        trace.step({0: (10, 19), 1: (10, 14)})
        events = trace.compare(2)
        assert "|move|p2a: Rillaboom|Fake Out|p1a: Regidrago" in events
        assert ("|-end|p1a: Zoroark|Illusion" in events) == (trace is disguised)
    assert leads(disguised)[1].species == "zoroark"
    assert leads(real)[1].species == "regidrago"
    assert not torch.equal(builder.build(a).categorical, builder.build(b).categorical)


def test_illusion_pivots_then_reveals_after_returning():
    trace = opening(team(ZOROARK, CHOMP), team(MILO, GIRAFFE))
    assert leads(trace)[0].species == "zoroark"
    move = leads(trace)[0].moves["uturn"]
    assert move.current_pp == move.max_pp == 20
    assert leads(trace)[1].species == "regidrago"
    trace.step({0: (10, 19), 1: (14, 14)})
    assert trace.native.acting_sides() == (0,)
    assert leads(trace)[0].moves["uturn"].current_pp == 19
    trace.step({0: (3, 0)})
    assert leads(trace)[1].species == "heatran"
    trace.step({0: (1, 19), 1: (24, 14)})
    events = trace.compare(3)
    before = trace.requests[0][1]["active"][0]["moves"][0]
    after = json.loads(trace.battle.engine.request_json(0))["active"][0]["moves"][0]
    assert (before["id"], before["pp"], after["id"], after["pp"]) == ("uturn", 20, "uturn", 19)
    assert leads(trace)[0].moves["uturn"].current_pp == 19
    assert "|move|p1a: Regidrago|U-turn|p2a: Milotic" in events
    assert "|-end|p1a: Zoroark|Illusion" in events
    for member in leads(trace):
        assert member.species == "zoroark"
        assert member.boosts["spe"] == -1
        assert 0 < member.current_hp_fraction < 1


@pytest.mark.parametrize("entered", [False, True], ids=["unseen", "damaged"])
def test_broken_disguise_restores_the_copied_members_hp(entered):
    trace = opening(team(ZOROARK, CHOMP), team(GRASS, GIRAFFE))
    if entered:
        # Regidrago itself is hit before Zoroark returns disguised as it.
        trace.step({0: (4, 19), 1: (10, 14)})
        trace.step({0: (1, 19), 1: (15, 14)})
    else:
        trace.step({0: (10, 19), 1: (10, 14)})
    events = trace.compare(3 if entered else 2)
    assert "|replace|p1a: Zoroark|Zoroark, L50, F" in events
    party = json.loads(trace.battle.engine.request_json(0))["side"]["pokemon"]
    condition = next(mon["condition"] for mon in party if mon["ident"] == "p1: Regidrago")
    hp, maximum = map(int, condition.split("/"))
    assert 0 < hp < maximum if entered else hp == maximum
    for seat in (trace.native.view(1), trace.live_seat(1)):
        copied = seat.opponent_team["p1: Regidrago"]
        assert copied.current_hp_fraction == pytest.approx(hp / maximum, abs=0.01)
        assert not copied.fainted and copied.status is None
        # Illusion copies only brought members, so the reveal discloses this one.
        assert copied.revealed
        # Heatran was brought too, but nothing has shown that yet.
        reserve = seat.opponent_team["p1: Heatran"]
        assert not reserve.revealed and reserve.current_hp_fraction == 0


def test_recharge_replaces_moves_for_one_decision():
    trace = opening(team(MILO.replace("scald", "hyperbeam"), CHOMP), team(MILO, GIRAFFE))
    original = tuple(leads(trace)[0].moves)
    trace.step({0: (10, 19), 1: (14, 14)})
    assert tuple(leads(trace)[0].moves) == ("recharge",)
    assert np.flatnonzero(action_mask(trace.native.view(0).decision)[0]).tolist() == [48]
    trace.step({0: (48, 19), 1: (14, 14)})
    events = trace.compare(3)
    assert "|cant|p1a: Milotic|recharge" in events
    assert tuple(leads(trace)[0].moves) == original


def test_transform_cannot_reveal_an_opponents_spread():
    first = opening(team(MILO, GIRAFFE), team(DITTO, CHOMP))
    alternate = GIRAFFE.replace("32,,17,,17,", "32,,15,,19,")
    second = opening(team(MILO, alternate), team(DITTO, CHOMP))
    for trace in (first, second):
        events = trace.compare(1)
        assert "|-transform|p2a: Ditto|p1b: Farigiraf|[from] ability: Imposter" in events
        for obs in trace.observations(1):
            assert obs.categorical[0, CAT_IDX_STAT_PROVENANCE] == StatProvenance.IMPUTED
    assert_same_opponent_view(first, second)


def test_transform_copies_moves_until_switch():
    trace = opening(team(DITTO, CHOMP), team(MILO, GIRAFFE))
    for member in leads(trace):
        assert member.species == "farigiraf" and member.base_stats["hp"] == 48
        assert tuple(member.moves) == ("helpinghand", "protect", "psychic", "trickroom")
        assert all(move.current_pp == move.max_pp == 5 for move in member.moves.values())
    trace.step({0: (14, 19), 1: (14, 14)})
    assert leads(trace)[1].moves["protect"].current_pp == 4
    trace.step({0: (3, 19), 1: (14, 14)})
    events = trace.compare(3)
    assert "|-transform|p1a: Ditto|p2b: Farigiraf|[from] ability: Imposter" in events
    for decision in trace.decisions[0][1:]:
        assert (
            decision.observation.categorical[0, CAT_IDX_STAT_PROVENANCE] == StatProvenance.IMPUTED
        )
    for restored in trace.observations(0):
        assert restored.categorical[2, CAT_IDX_STAT_PROVENANCE] == StatProvenance.KNOWN
    for member in (
        trace.native.view(0).team["p1: Ditto"],
        trace.native.view(1).opponent_team["p1: Ditto"],
    ):
        assert member.species == "ditto" and member.ability == "imposter"
        assert tuple(member.moves) == ("transform",)


def test_transform_into_an_ally_preserves_known_stats():
    ditto = DITTO.replace("imposter", "limber")
    trace = opening(team(ditto, GIRAFFE), team(MILO, CHOMP))
    trace.step({0: (7, 24), 1: (19, 19)})
    events = trace.compare(2)
    assert "|-transform|p1a: Ditto|p1b: Farigiraf" in events
    before = trace.decisions[0][-1].observation.numerical
    copied = slice(NUM_IDX_LEVEL_STATS + 1, NUM_IDX_LEVEL_STATS + 6)
    for obs in trace.observations(0):
        assert obs.categorical[0, CAT_IDX_STAT_PROVENANCE] == StatProvenance.KNOWN
        assert obs.numerical[0, NUM_IDX_LEVEL_STATS] == before[0, NUM_IDX_LEVEL_STATS]
        assert torch.equal(obs.numerical[0, copied], before[1, copied])


def test_commanding_tatsugiri_is_no_moves_target():
    trace = opening(team(*COMMANDER.split("]")), team(GOLD, CHOMP))
    trace.step({0: (12, 0), 1: (19, 14)})
    assert trace.orders[2:] == ["p1 move 2 -2, pass", "p2 move 3, move 2"]
    # Gholdengo is Earthquake's other target. Tatsugiri is neither hit nor missed.
    events = trace.compare(2)
    assert any("|ability: Commander|" in line for line in events)
    assert [line for line in events if line.startswith("|move|p2b")] == [
        "|move|p2b: Garchomp|Earthquake|p1a: Dondozo|[spread] p1a"
    ]
    assert "|-fail|p1a: Dondozo" in events
    assert not any(line.startswith("|-miss|") for line in events)


def test_commander_releases_partner_after_faint():
    sets = MECHANICS["sets"]
    trace = opening(
        team(sets["Dondozo-raindance"], sets["Tatsugiri-protect"]),
        team(sets["Serperior-leafstorm"], GRASS),
    )
    assert np.flatnonzero(action_mask(trace.native.view(0).decision)[1]).tolist() == [0]
    trace.step({0: (9, 0), 1: (10, 25)})
    trace.step({0: (9, 0), 1: (10, 19)})
    assert trace.native.acting_sides() == (0,)
    trace.step({0: (3, 0)})
    assert action_mask(trace.native.view(0).decision)[1, 9]
    trace.step({0: (24, 9), 1: (14, 19)})
    events = trace.compare(4)
    assert events.index("|faint|p1a: Dondozo") < events.index(
        "|move|p1b: Tatsugiri|Protect|p1b: Tatsugiri"
    )


def test_simultaneous_last_faints_use_showdown_result():
    sets = MECHANICS["sets"]
    politoed = (
        "Politoed|||waterabsorb|perishsong,protect,substitute,endure|Hardy|32,,17,,17,||||50|"
    )
    first = "]".join(
        [sets["Gengar-perishsong"], sets["Lucario-protect"], politoed, *MECHANICS["reserves"][:3]]
    )
    trace = opening(first, interaction_team(sets["Milotic-protect"], sets["Umbreon-protect"]))
    for wave in range(2):
        if wave:
            trace.step({0: (3, 4), 1: (3, 4)})
        trace.step({0: (9, 9), 1: (9, 9)})
        for _ in range(3):
            trace.step({0: (14, 9), 1: (9, 9)})
    events = trace.compare(8, finished=True)
    assert (
        len([line for line in events[events.index("|turn|8") :] if line.startswith("|faint|")]) == 4
    )
    assert events[-1] == "|win|Bob"
    assert trace.native.engine.winner == 1
    assert not trace.native.acting_sides()


@pytest.mark.parametrize("seed", [13121412, 13121413])
def test_illusion_reveals_beside_mega_and_after_item_consumption(seed):
    from tests.migration.test_requests import ZOROARK

    trace = play_seeded([team(ZOROARK, INDEEDEE), team(MILO, BIRD)], seed)
    assert any(line.startswith("|replace|p1") for line in trace.native.engine.log(1))


def test_later_item_acquisition_survives_another_illusion_reveal():
    from tests.migration.test_requests import ZOROARK

    # Controlled public protocol sequence. Both p1b displays are disguises.
    battle = NativeBattle([team(ZOROARK, INDEEDEE), team(MILO, BIRD)], bytes(32))
    seat = battle.view(1)
    indeedee = "|switch|p1b: Indeedee|Indeedee-F, L50, F|100/100"
    reveal = "|replace|p1b: Zoroark|Zoroark, L50, F"
    seat.read_lines(
        [
            indeedee,
            "|switch|p1a: Indeedee|Indeedee-F, L50, F|100/100",
            "|-enditem|p1a: Indeedee|Psychic Seed",
            reveal,
        ]
    )
    key = "p1: Indeedee-F"
    assert seat.opponent_team[key].item is None
    seat.read_lines(["|-item|p1a: Indeedee|Choice Scarf|[from] move: Trick"])
    assert seat.opponent_team[key].item == "choicescarf"
    seat.read_lines(
        [
            "|switch|p1b: Rillaboom|Rillaboom, L50, M|100/100",
            "|switch|p1a: Regidrago|Regidrago, L50|100/100",
            indeedee,
            reveal,
        ]
    )
    assert seat.opponent_team[key].item == "choicescarf"


def test_healthy_disguise_reuses_a_burned_display():
    from tests.migration.test_requests import ZOROARK

    trace = play_seeded([team(ZOROARK, GRASS), team(GIRAFFE, MILO)], 14012103)
    lines = trace.native.engine.log(1)
    burn = lines.index("|-status|p1a: Whimsicott|brn")
    healthy = lines.index("|switch|p1a: Whimsicott|Whimsicott, L50, M|100/100", burn)
    assert lines[healthy:].index("|replace|p1a: Zoroark|Zoroark, L50, F") > 0


def test_disguised_healing_identifies_an_item_before_the_user():
    from tests.migration.test_requests import ZOROARK

    trace = play_seeded([team(ZOROARK, BIRD), team(ZOROARK, INDEEDEE)], 14012122)
    lines = trace.native.engine.log(0)
    heal = lines.index("|-heal|p2b: Regidrago|62/100|[from] item: Leftovers")
    assert "|replace|p2b: Zoroark|Zoroark, L50, F" in lines[heal:]


@pytest.mark.parametrize("seed", [14012132, 14012133])
def test_transform_and_duplicate_displays_do_not_steal_switch_history(seed):
    from tests.migration.test_requests import ZOROARK

    trace = play_seeded([team(DITTO, KING), team(ZOROARK, INCIN)], seed)
    if seed == 14012132:
        lines = trace.native.engine.log(1)
        copied = lines.index("|-transform|p1b: Ditto|p2a: Rillaboom|[from] ability: Imposter")
        assert "|switch|p1b: Rillaboom|Rillaboom, L50, M|100/100" in lines[copied:]
    else:
        lines = trace.native.engine.log(0)
        drop = lines.index("|-unboost|p2a: Regidrago|spa|2")
        returned = lines.index("|switch|p2a: Regidrago|Regidrago, L50|92/100", drop)
        assert "|replace|p2b: Zoroark|Zoroark, L50, F" in lines[returned:]


def test_imposter_switches_out_and_is_dragged_back_before_next_request():
    heracross = "Heracross|||Guts|circlethrow,protect|Adamant|32,32,,,,2|M|||50|"
    trace = opening(team(DITTO, CHOMP), team(MILO, heracross))
    assert leads(trace)[0].species == "heracross"
    trace.step({0: (3, 10), 1: (19, 11)})
    events = trace.compare(2)
    assert any(line.startswith("|drag|p1b: Ditto|") for line in events)
    assert "|-transform|p1b: Ditto|p2a: Milotic|[from] ability: Imposter" in events
    for member in (
        trace.live_seat(0).team["p1: Ditto"],
        trace.live_seat(1).opponent_team["p1: Ditto"],
        trace.native.view(0).team["p1: Ditto"],
        trace.native.view(1).opponent_team["p1: Ditto"],
        trace.battle.view(0).active_pokemon[1],
        trace.battle.view(1).opponent_active_pokemon[1],
        trace.battle.view(0).team["p1: Ditto"],
        trace.battle.view(1).opponent_team["p1: Ditto"],
    ):
        assert member is not None and member.species == "milotic"
        assert tuple(member.moves) == ("scald", "lifedew", "protect", "icywind")

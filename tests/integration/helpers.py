"""Capture private Showdown requests and enumerate orders independently of p0 masks."""

import asyncio
import json
import os
import random
from itertools import product
from typing import NamedTuple

from pikapro.rl import ChannelSession
from pikapro.showdown import BattleHandler, BattleRoom, ServerConfig, SessionHandler, ShowdownClient

from p0.battle.actions import (
    FORCED_ACTION,
    MEGA_FORCED_ACTION,
    TEAM_SIZE,
    ActionKind,
    SlotAction,
    encode_action,
    encode_team_pair,
)
from p0.format_config import FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.model.structured_observation import StructuredObservation
from p0.pikapro.actions import to_choice
from p0.pikapro.live import LiveBattle
from p0.pikapro.seat import Seat
from tests.team_fixtures import default_test_corpus


def canonical_team_actions(
    selection: tuple[int, ...], team_size: int = TEAM_SIZE
) -> tuple[int, int]:
    """Derive ordered lead and back pair preview actions from a team order."""
    defaults = tuple(range(team_size))
    values = tuple(index for index in selection if 0 <= index < team_size)
    values += tuple(index for index in defaults if index not in values)

    lead = values[:2]
    back = values[2:4]

    if len(set((*lead, *back))) != 4:
        raise ValueError("Team preview must select four distinct members")

    return (
        encode_team_pair(lead[0], lead[1], team_size),
        encode_team_pair(back[0], back[1], team_size),
    )


def request_orders(seat: Seat) -> dict[tuple[int, int], str]:
    """Use Showdown party and move positions for wire orders and roster rows for p0 IDs."""
    request = seat.request
    assert request is not None and not seat.teampreview and not seat.wait
    party = request["side"]["pokemon"]
    revive = any(mon.get("reviving") for mon in party)
    roster = tuple(seat.team)
    bench = {
        roster.index(mon["ident"]) + 1: f"switch {i + 1}"
        for i, mon in enumerate(party)
        if (
            mon["condition"].endswith(" fnt")
            if revive
            else not mon["active"] and not mon["condition"].endswith(" fnt")
        )
    }
    force = request.get("forceSwitch")
    # Showdown lets a slot decline when too few healthy reserves could enter.
    healthy = sum(not mon["active"] and not mon["condition"].endswith(" fnt") for mon in party)
    slots = []
    for index in range(2):
        orders = {}
        if force:
            if force[index]:
                orders.update(bench)
            if not force[index] or sum(force) > healthy:
                orders[0] = "pass"
        elif party[index]["condition"].endswith(" fnt") or party[index].get("commanding"):
            orders[0] = "pass"
        else:
            active = request["active"][index]
            if not active.get("trapped"):
                orders.update(bench)
            mon = seat.active_pokemon[index]
            assert mon is not None
            move_ids = tuple(mon.moves)
            gimmicks = (False, True) if active.get("canMegaEvo") else (False,)
            for pos, move in enumerate(active["moves"]):
                if move.get("disabled"):
                    continue
                forced = len(active["moves"]) == 1 and (
                    "target" not in move or move["id"] == "struggle"
                )
                move_slot = 0 if forced else move_ids.index(move["id"])
                targets = {
                    "normal": (index - 2, 1, 2),
                    "any": (index - 2, 1, 2),
                    "adjacentAlly": (index - 2,),
                    "adjacentAllyOrSelf": (-2, -1),
                    "adjacentFoe": (1, 2),
                }.get(move.get("target"), (0,))
                for target in (0,) if forced else targets:
                    for mega in gimmicks:
                        if forced:
                            action = MEGA_FORCED_ACTION if mega else FORCED_ACTION
                        else:
                            action = encode_action(
                                SlotAction(
                                    ActionKind.MOVE,
                                    move_slot=move_slot,
                                    target=target,
                                    mega=mega,
                                )
                            )
                        orders[action] = (
                            f"move {pos + 1}"
                            + (f" {target}" if target else "")
                            + (" mega" if mega else "")
                        )
        slots.append(orders)
    return {
        (a, b): f"{x}, {y}"
        for (a, x), (b, y) in product(slots[0].items(), slots[1].items())
        if not (x == y and x.startswith("switch"))
        and not (x == y == "pass" and force and sum(force) == 2)
        and not ("mega" in x and "mega" in y)
    }


class CapturePlayer(BattleHandler):
    client: ShowdownClient

    def open(self, room: BattleRoom):
        room.state = LiveBattle(room)

    def feed(self, room: BattleRoom, lines: list[str]) -> bool:
        return room.state.feed(room, lines)

    async def choose(self, rooms: list[BattleRoom]) -> list[str | None]:
        return [self.decide(room) for room in rooms]

    def decide(self, room: BattleRoom) -> str:
        seat: Seat = room.state.seat
        if seat.teampreview:
            indices = random.sample(range(6), 4)
            pair = canonical_team_actions(tuple(indices))
            text = "team " + "".join(str(i + 1) for i in indices)
            orders = {pair: text}
        else:
            orders = request_orders(seat)
            pair = random.choice(list(orders))
            text = orders[pair]
        self.record(room, seat, pair, orders)
        seat.consume()
        return text

    def record(
        self,
        room: BattleRoom,
        seat: Seat,
        pair: tuple[int, int],
        orders: dict[tuple[int, int], str],
    ) -> None:
        raise NotImplementedError


async def play_games(
    server,
    first: BattleHandler,
    second: BattleHandler,
    teams,
    count: int = 1,
    concurrency: int = 1,
    names=("GroundTruthA", "GroundTruthB"),
):
    config = ServerConfig(server.websocket_url)
    left, right = [
        ShowdownClient(
            name,
            server=config,
            handler=handler,
            max_concurrent=concurrency,
            open_team_sheets=True,
            reconnect=False,
        )
        for name, handler in zip(names, (first, second), strict=True)
    ]
    for player, client in ((first, left), (second, right)):
        if isinstance(player, CapturePlayer):
            player.client = client
    async with left, right:
        results = await asyncio.gather(
            left.challenge(names[1], FORMAT.battle_format, teams[0], n=count),
            right.accept_challenges(names[0], format=FORMAT.battle_format, team=teams[1], n=count),
        )
        for games in results:
            assert len(games) == len({g.room for g in games}) == count
            for game in games:
                assert (
                    game.finished and not game.fallbacks and not game.stale and not game.reason
                ), game
        assert {g.room for g in results[0]} == {g.room for g in results[1]}


class GroundTruthDecision(NamedTuple):
    """
    One observation and order set captured from a live Showdown request.

    Contains the observation, legal action indices, and chosen and regenerated
    Showdown commands.
    """

    observation: StructuredObservation
    # Tuple of valid discrete action IDs per position slot: (slot_0_actions, slot_1_actions)
    legal_actions: tuple[tuple[int, ...], tuple[int, ...]]
    # Valid pairwise combinations of (slot_0_action, slot_1_action) for double battles
    legal_joint_actions: tuple[tuple[int, int], ...]
    chosen_action: tuple[int, int]
    chosen_order: str
    regenerated_order: str
    battle_tag: str


class _GroundTruthPlayer(CapturePlayer):
    def __init__(self):
        self.builder = ObservationBuilder(default_runtime_resources())
        self.decisions: list[GroundTruthDecision] = []

    def record(self, room, seat, pair, orders):
        if seat.teampreview:
            return
        assert seat.request is not None
        legal = tuple(sorted(set(a for a, b in orders))), tuple(sorted(set(b for a, b in orders)))
        self.decisions.append(
            GroundTruthDecision(
                self.builder.build(seat).cpu(),
                legal,
                tuple(orders),
                pair,
                orders[pair],
                str(to_choice(seat, seat.request, pair)),
                room.id,
            )
        )


async def capture_showdown_decisions(
    server_configuration, *, game_count: int = 1, max_concurrent_battles: int = 1
):
    player = _GroundTruthPlayer()
    team = default_test_corpus().teams[0][0]
    await play_games(
        server_configuration,
        player,
        SessionHandler("random"),
        (team, team),
        game_count,
        max_concurrent_battles,
    )
    return tuple(player.decisions)


def integration_count(name: str, default: int) -> int:
    """Read a positive integration workload count from the environment."""
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be at least one, got {value}")
    return value


def public_channel(document, perspective: int):
    """Observe the named side from across the field using only public Showdown lines."""
    session = ChannelSession(FORMAT.battle_format)
    target = document.ots[perspective]
    observer = document.ots[1 - perspective]
    session.feed_many(f"|poke|{target.side}|{mon.species}, L{mon.level}|" for mon in target.members)
    party = [
        {"ident": f"{observer.side}: {mon.nickname}", "details": f"{mon.species}, L{mon.level}"}
        for mon in observer.members
    ]
    session.feed(
        "|request|" + json.dumps({"wait": True, "side": {"id": observer.side, "pokemon": party}})
    )
    return session

"""Map the checkpoint's roster and move slots to the current Pikapro request."""

from typing import Any, Literal

import pikapro

from p0.battle.actions import ACT_SIZE, ActionKind, decode_action, decode_team_pair
from p0.battle.legality import validate_joint_action
from p0.battle.views import BattleView


class RetryChoice(ValueError):
    """An unavailable order revealed new information in this seat's request."""


def _slot(
    battle: BattleView, request: dict[str, Any], position: int, action: int
) -> pikapro.SlotAction:
    slot = decode_action(action)
    if slot.kind is ActionKind.PASS:
        return pikapro.SlotAction("pass")
    if slot.kind is ActionKind.SWITCH:
        ident = tuple(battle.team)[slot.switch_slot]
        party = request["side"]["pokemon"]
        index = [member["ident"] for member in party].index(ident)
        return pikapro.SlotAction("switch", index)

    gimmick: Literal["mega"] | None = "mega" if slot.mega else None
    if slot.kind is ActionKind.FORCED_MOVE:
        return pikapro.SlotAction("move", 0, gimmick=gimmick)

    active = battle.active_pokemon[position]
    if active is None:
        raise ValueError(f"Cannot move from empty position {position}")
    move = tuple(active.moves)[slot.move_slot]
    moves = request["active"][position]["moves"]
    index = [entry["id"] for entry in moves].index(move)
    return pikapro.SlotAction("move", index, target=slot.target or None, gimmick=gimmick)


def to_choice(
    battle: BattleView, request: dict[str, Any], actions: tuple[int, int]
) -> pikapro.Choice:
    first, second = actions
    decision = battle.decision
    if not 0 <= second < ACT_SIZE or not validate_joint_action(decision, first, second):
        raise ValueError(f"Illegal p0 action pair {actions}")
    if decision.team_preview:
        leads = decode_team_pair(first, decision.team_size)
        backs = decode_team_pair(second, decision.team_size)
        return pikapro.Choice.team((*leads, *backs))
    return pikapro.Choice.from_actions(
        [_slot(battle, request, 0, first), _slot(battle, request, 1, second)]
    )

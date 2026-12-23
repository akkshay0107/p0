"""Immutable public displays from the same chronological tracker used during play."""

from __future__ import annotations

from functools import lru_cache

import orjson
from pikapro.rl import ChannelSession

from p0.format_config import FORMAT
from p0.pikapro.seat import Member, VisibleState
from p0.replays.identity import normalize_showdown_id
from p0.replays.reconstruction.resolution import ResolvedProtocolEvent
from p0.replays.reconstruction.state import (
    AbilityState,
    MoveState,
    PublicSideState,
    ReplayPokemonState,
    TransformSnapshot,
    dex_indexes,
    move_state,
)
from p0.replays.schema import OTSData

# Tags where ChannelSession can update opponent fields that VisibleState.read_lines
# does not mirror directly (form, types, ability, boosts, or reveals).
_VIEW_MUTATING_TAGS = frozenset(
    {
        "detailschange",
        "-formechange",
        "-mega",
        "-primal",
        "-burst",
        "-terastallize",
        "-ability",
        "-endability",
        "-transform",
        "replace",
        "-clearboost",
        "-clearallboost",
        "-clearnegativeboost",
        "-clearpositiveboost",
        "-invertboost",
        "-swapboost",
        "-copyboost",
        "-setboost",
        "-start",
        "-end",
    }
)
# Departures can revert temporary forms or swapped abilities without detailschange.
_DEPARTURE_TAGS = frozenset({"switch", "drag", "faint"})
# Tags where VisibleState.read_lines consults opponent fields written by update_opponents.
_VIEW_READING_TAGS = frozenset(
    {"switch", "drag", "replace", "faint", "move", "-transform", "-activate"}
)


class PublicReplayTracker:
    """Track the opponent's displayed identities independently of later reveals."""

    def __init__(
        self,
        ots: tuple[OTSData, OTSData],
        initial: tuple[ReplayPokemonState, ...],
        *,
        perspective: int,
    ) -> None:
        own, foe = ots[perspective], ots[1 - perspective]
        self._own = own
        self._initial = tuple(m for m in initial if m.member_id.side == foe.side)
        self._channel = ChannelSession(FORMAT.bo3_format)
        self._channel.feed_many(
            f"|poke|{foe.side}|{member.species}, L{member.level}|" for member in foe.members
        )
        # ChannelSession buffers events until a request identifies the observer.
        # Bootstrap with only sheet identifiers. No HP, stats, selection or legal
        # choices enter this wait message. It never defines a replay decision.
        party = [
            {
                "ident": f"{own.side}: {member.nickname}",
                "details": f"{member.species}, L{member.level}",
            }
            for member in own.members
        ]
        wait = {"wait": True, "side": {"id": own.side, "pokemon": party}}
        self._channel.feed("|request|" + orjson.dumps(wait).decode())
        view = self._channel.view
        rosters = []
        for sheet, team in ((own, view.team), (foe, view.opponent_team)):
            roster = {}
            for member, pokemon in zip(sheet.members, team.values(), strict=True):
                mon = Member(
                    pokemon,
                    moves=member.moves,
                    item=member.item,
                    ability=member.ability,
                    nature=member.nature,
                )
                if sheet is own:
                    # Own displays matter for Pressure and Transform. A wait
                    # without private stats carries no ability information.
                    mon.update(pokemon)
                    mon.ability = mon.sheet_ability
                roster[f"{sheet.side}: {member.nickname}"] = mon
            rosters.append(roster)
        self._state = VisibleState(own.side, rosters[0], rosters[1])
        self._state.update_opponents(view)
        self._dirty = False
        self._sync_needed = False
        self._snapshots: dict[Member, ReplayPokemonState] = {}

    def _sync(self) -> None:
        self._state.update_opponents(self._channel.view)
        self._dirty = False
        self._sync_needed = False

    def apply(self, resolved: ResolvedProtocolEvent) -> None:
        event = resolved.event
        tag = event.tag
        if self._sync_needed and tag in _VIEW_READING_TAGS:
            self._sync()
        parts = event.raw_line.split("|")
        for reference in resolved.pokemon_refs:
            member_id = reference.member_id
            if member_id is None or member_id.side != self._own.side:
                continue
            member = self._own.members[member_id.roster_index]
            index = reference.argument_index + 2
            prefix = parts[index].split(":", 1)[0]
            parts[index] = f"{prefix}: {member.nickname}"
            if (
                reference.argument_index == 0
                and tag in {"switch", "drag"}
                and normalize_showdown_id(member.ability) == "illusion"
            ):
                parts[3] = f"{member.species}, L{member.level}"
        line = "|".join(parts)
        departing_altered = False
        if tag in _DEPARTURE_TAGS and len(parts) > 2:
            slot = parts[2][:3]
            outgoing = self._state._slots.get(slot)
            departing_altered = (
                outgoing is not None
                and slot[:2] == self._state.opponent_role
                and (
                    outgoing.ability != outgoing.sheet_ability
                    or outgoing.species != outgoing.base_species
                )
            )
        self._state.read_lines([line])
        self._channel.feed(line)
        self._dirty = True
        if departing_altered or (
            tag in _VIEW_MUTATING_TAGS
            and (tag not in {"-start", "-end"} or "typechange" in event.raw_line)
        ):
            self._sync_needed = True

    def snapshot(self) -> PublicSideState:
        if self._dirty:
            self._sync()
        entries = self._state.opponent_team.values()
        active = self._state.opponent_active_pokemon
        snapshots = {
            mon: self._snapshot(mon)
            for mon in dict.fromkeys((*entries, *active))
            if mon is not None
        }
        active_states = tuple(None if mon is None else snapshots[mon] for mon in active)
        self._snapshots = snapshots
        return PublicSideState(
            tuple(snapshots[mon] for mon in entries), (active_states[0], active_states[1])
        )

    def _snapshot(self, view: Member) -> ReplayPokemonState:
        # Transform changes the displayed species. A duplicate display can
        # share a roster index, but never the other display's snapshot.
        initial = self._initial[view.row]
        species = dex_indexes()[0]
        form = species[view.species].species
        moves = tuple(_public_move(m.id, m.current_pp, m.max_pp) for m in view.moves.values())
        ability = view.ability or "unknown"
        transform = (
            TransformSnapshot(
                form,
                view.weight,
                tuple((name, value) for name, value in view.base_stats.items() if name != "hp"),
                ability,
                moves,
            )
            if view.is_transformed
            else None
        )
        state = initial._replace(
            original_species=species[view.base_species].base_species,
            current_form=form,
            nature=view.nature or "",
            hp_fraction=view.current_hp_fraction,
            status=None if view.status is None else view.status.name.lower(),
            item=view.item,
            ability=AbilityState(ability),
            current_types=tuple(t.name.title() for t in view.types),
            base_stats=tuple(view.base_stats.items()),
            weight=view.weight,
            moves=moves,
            boosts=tuple(view.boosts.items()),
            effects=tuple(
                (normalize_showdown_id(effect.name), count)
                for effect, count in view.effects.items()
            ),
            transform=transform,
            revealed=view.revealed,
            fainted=view.fainted,
            active_turns=int(view.first_turn),
            status_counter=view.status_counter,
            protect_counter=view.protect_counter,
            preparing="preparing" if view.preparing else None,
            last_move=None if view.last_move is None else view.last_move.id,
        )
        previous = self._snapshots.get(view)
        return previous if previous is not None and previous == state else state


@lru_cache(maxsize=1 << 14)
def _public_move(move_id: str, current_pp: int, max_pp: int) -> MoveState:
    move = move_state(move_id)
    return MoveState(
        move.move_id, move.name, move.move_type, move.category, move.target, current_pp, max_pp
    )

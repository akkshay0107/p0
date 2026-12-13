"""Checkpoint-facing state from one Pikapro player view and its visible protocol."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import Any, NamedTuple

from pikapro import to_id
from pikapro.rl.view import BattleView, PokemonView

from p0.battle.events import SpatialEventRecorder, get_hp_fraction
from p0.battle.legality import GAME_END_DECISION, DecisionView, SlotDecision
from p0.model.resources import default_runtime_resources
from p0.model.tokenizer import tokenizer
from p0.teams.stat_points import STAT_NAMES, BaseStats, StatPoints, calculate_stats

_DEX = default_runtime_resources().dex
_MOVES = {entry["id"]: entry for entry in _DEX["moves"]}
_WEIGHTS = {entry["id"]: entry["weightkg"] for entry in _DEX["species"]}


class Name(NamedTuple):
    """Enum spelling used by the observation encoder."""

    name: str


def _effect(text: str) -> Name:
    key = to_id(text.split(": ")[-1])
    return Name(
        {
            "trickroom": "TRICK_ROOM",
            "magicroom": "MAGIC_ROOM",
            "wonderroom": "WONDER_ROOM",
            "toxicspikes": "TOXIC_SPIKES",
        }.get(key, key.upper())
    )


@dataclass(slots=True)
class Move:
    id: str
    type: Name
    category: Name
    current_pp: int
    max_pp: int

    @classmethod
    def from_id(cls, move_id: str) -> Move:
        # Recharge is a forced request placeholder, absent from the move dex.
        if move_id == "recharge":
            return cls(move_id, Name("Normal"), Name("Special"), 1, 1)
        move = _MOVES[move_id]
        pp = move["pp"]
        if not move.get("noPPBoosts"):
            pp = (pp // 5 + 1) * 4
        return cls(move_id, Name(move["type"]), Name(move["category"]), pp, pp)


_GUARDS = {"wideguard", "quickguard"}
_TURN_COUNTERS = frozenset(
    "BIDE BIND CLAMP DISABLE DOOMDESIRE EMBARGO ENCORE FIRESPIN FUTURESIGHT GRAVITY "
    "HEALBLOCK INFESTATION MAGMASTORM MAGNETRISE SANDTOMB SKYDROP SLOWSTART SNAPTRAP "
    "TAUNT TELEKINESIS THROATCHOP THUNDERCAGE UPROAR WHIRLPOOL WRAP".split()
)
_ONE_TURN = frozenset(
    "AFTERYOU BANEFULBUNKER BEAKBLAST BURNINGBULWARK CRAFTYSHIELD FEINT FLINCH "
    "FOCUSPUNCH FOLLOWME KINGSSHIELD CUSTAPBERRY MINDREADER MAGICCOAT OBSTRUCT "
    "PROTECT QUASH QUICKCLAW QUICKDRAW QUICKGUARD RAGEPOWDER ROOST SPIKYSHIELD "
    "SPOTLIGHT WIDEGUARD INSTRUCT".split()
)


class Member:
    """A stable roster row, including the two allies omitted after preview."""

    def __init__(self, pokemon: PokemonView, sheet: str | None = None):
        self.stats: dict[str, int] | None = None
        self.nature: str | None = None
        self.item: str | None = None
        self.ability: str | None = None
        moves = list(pokemon.moves)
        if sheet is not None:
            _, _, item, ability, ids, nature, *_ = sheet.split("|")
            self.nature = to_id(nature) or None
            self.item = to_id(item) or None
            self.ability = to_id(ability) or None
            moves = [to_id(move) for move in ids.split(",")]
        self.sheet_ability = self.ability
        self.revealed = False
        self.illusion_cleared = False
        self.base_moves = {key: Move.from_id(key) for key in moves}
        # Like the live adapter, leave selection to the encoder's evidence
        # from active slots, available switches and faints.
        self.selected_in_teampreview = False
        self.effects: dict[Name, int] = {}
        self.leave()

    def leave(self) -> None:
        self.transformed: Member | None = None
        self.moves = self.base_moves
        self.active_turns = 0
        self.effects.clear()
        self.last_move: Move | None = None
        self.preparing = False
        self.protect_counter = 0

    @property
    def is_transformed(self) -> bool:
        return self.transformed is not None

    def transform(self, target: Member) -> None:
        # Copy the visible form at this instant, including its current moves.
        # Later changes to the target must not rewrite this snapshot.
        self.transformed = copy(target)
        self.moves = {}
        for key, move in target.moves.items():
            copied = copy(move)
            copied.current_pp = copied.max_pp = min(5, move.max_pp)
            self.moves[key] = copied

    @property
    def first_turn(self) -> bool:
        return self.active_turns == 1

    def next_turn(self) -> None:
        self.active_turns += 1
        for effect in tuple(self.effects):
            if effect.name in _ONE_TURN:
                del self.effects[effect]
            elif effect.name in _TURN_COUNTERS:
                self.effects[effect] += 1

    def apply(self, parts: list[str], pressure: int) -> None:
        tag = parts[1]
        if tag in {"-damage", "-heal", "-sethp"}:
            self.current_hp_fraction = get_hp_fraction(parts[3])
        elif tag == "move":
            move_id = to_id(parts[3])
            if parts[-1] in {"[from] ability: Magic Bounce", "[from] ability: Dancer"}:
                return
            move = self.moves.get(move_id)
            if move:
                move.current_pp = max(0, move.current_pp - 1 - pressure)
            self.last_move = move
            self.preparing = False
            # These tokens describe what the checkpoint last observed. The
            # engine separately determines whether a boost still affects damage.
            if move and _MOVES[move_id]["basePower"] > 0:
                if move.type.name == "Fire":
                    self.effects.pop(Name("FLASHFIRE"), None)
                if move.type.name == "Electric":
                    self.effects.pop(Name("CHARGE"), None)
            guarding = _MOVES[move_id].get("stallingMove") or move_id in _GUARDS
            if guarding and parts[-1] not in {"[still]", "[miss]", "[notarget]"}:
                self.protect_counter += 1
            else:
                self.protect_counter = 0
        elif tag == "cant":
            self.protect_counter = 0
        elif tag == "-prepare":
            self.preparing = True
        elif tag == "-activate" and parts[3] == "item: Leppa Berry":
            move = self.moves[to_id(parts[4])]
            recovery = 20 if self.ability == "ripen" else 10
            move.current_pp = min(move.max_pp, move.current_pp + recovery)
        elif tag in {"-singleturn", "-singlemove", "-start", "-activate"}:
            effect = _effect(parts[3])
            if effect.name in {
                "FEINT",
                "SHADOWFORCE",
                "PHANTOMFORCE",
                "HYPERSPACEFURY",
                "HYPERSPACEHOLE",
            }:
                self.protect_counter = 0
            self.effects[effect] = 0
        elif tag == "-end":
            self.effects.pop(_effect(parts[3]), None)

    def update(self, pokemon: PokemonView) -> None:
        self.species = pokemon.species
        self.base_species = pokemon.base_species or self.species
        self.weight = _WEIGHTS[self.species]
        self.base_stats = pokemon.base_stats
        self.level = pokemon.level
        self.types = tuple(Name(t.upper()) for t in pokemon.types)
        self.type_1 = self.types[0]
        self.type_2 = self.types[1] if len(self.types) > 1 else None
        self.boosts = pokemon.boosts
        self.status = Name(pokemon.status.upper()) if pokemon.status else None
        self.status_counter = pokemon.status_counter
        if pokemon.status == "tox" and pokemon.active:
            # The checkpoint counts the turn boundary after the status appears.
            self.status_counter += 1
        self.revealed |= pokemon.revealed or pokemon.active
        self.fainted = pokemon.fainted
        # An unseen opponent has no HP reading in the checkpoint's representation.
        self.current_hp_fraction = (
            pokemon.current_hp_fraction
            if pokemon.own or (self.revealed and not self.illusion_cleared)
            else 0.0
        )
        if pokemon.item != "unknown_item":
            self.item = pokemon.item or None
        self.ability = pokemon.ability or self.sheet_ability
        target = self.transformed
        if target:
            self.species = target.species
            self.base_species = target.base_species
            self.base_stats = {**target.base_stats, "hp": self.base_stats["hp"]}
            self.weight = target.weight
            self.types = target.types
            self.type_1, self.type_2 = target.type_1, target.type_2
            self.ability = target.ability


def _targets(target: str, position: int) -> tuple[int, ...]:
    # Targets are positions. Even a vacant ally position can be named in an order.
    ally = position - 2
    if target in ("normal", "any"):
        return (ally, 1, 2)
    if target == "adjacentAlly":
        return (ally,)
    if target == "adjacentAllyOrSelf":
        return (ally, -1 - position)
    if target == "adjacentFoe":
        return (1, 2)
    return (0,)


class Seat:
    """One seat owns its roster, event interval and latest private request."""

    def __init__(self, view: BattleView, request: dict[str, Any], opponent_sheet: str):
        if not view.teampreview or not request.get("teamPreview"):
            raise ValueError("Seat tracking must begin at team preview")
        self.player_role: str = request["side"]["id"]
        self.team = {
            entry["ident"]: Member(mon)
            for entry, mon in zip(request["side"]["pokemon"], view.team.values(), strict=True)
        }
        _, _, role, packed = opponent_sheet.split("|", 3)
        if role == self.player_role:
            raise ValueError("Expected the opponent's open team sheet")
        self.opponent_team = {
            f"{role}: {sheet.partition('|')[0]}": Member(mon, sheet)
            for sheet, mon in zip(packed.split("]"), view.opponent_team.values(), strict=True)
        }
        self._events = SpatialEventRecorder(player_role=self.player_role)
        self._slots: dict[str, Member] = {}
        self.stat_cache: dict[Any, Any] = {}
        self.fields: dict[Name, int] = {}
        self.weather: dict[Name, int] = {}
        self.side_conditions: dict[Name, int] = {}
        self.opponent_side_conditions: dict[Name, int] = {}
        self.turn = 0
        self.refresh(view, request, [])

    @property
    def spatial_events(self):
        return self._events.pending()

    def consume(self) -> None:
        self._events.consume()

    def last_move(self, pokemon: Member) -> str | None:
        return pokemon.last_move.id if pokemon.last_move else None

    def _hp_before(self, ident: str) -> float | None:
        mon = self._slots.get(ident[:3])
        return mon.current_hp_fraction if mon else None

    def _shown_member(self, parts: list[str]) -> Member:
        role = parts[2][:2]
        # Open sheets show species (Indeedee-F) where a switch can
        # use a nickname (Indeedee). Resolve foes by the displayed form.
        if role == self.player_role:
            return self.team[role + parts[2][3:]]
        species = to_id(parts[3].split(",")[0])
        return next(m for m in self.opponent_team.values() if m.species == species)

    def _switch(self, parts: list[str]) -> None:
        slot = parts[2][:3]
        if slot in self._slots:
            self._slots[slot].leave()
        member = self._shown_member(parts)
        member.illusion_cleared = False
        member.current_hp_fraction = get_hp_fraction(parts[4])
        self._slots[slot] = member

    def _pressure(self, parts: list[str]) -> int:
        """Count visible opposing Pressure targets even on blocked hits."""
        move = _MOVES[to_id(parts[3])]
        role = parts[2][:2]
        foes = {k: v for k, v in self._slots.items() if k[:2] != role}
        spread = move["target"] in {"all", "allAdjacent", "allAdjacentFoes"}
        if not (spread or move["flags"].get("mustpressure")):
            if move["target"] not in {"normal", "any", "randomNormal", "scripted"}:
                return 0
            if len(parts) > 4 and parts[4]:
                foes = {k: v for k, v in foes.items() if k == parts[4][:3]}
        gas = any(mon.ability == "neutralizinggas" for mon in self._slots.values())
        return sum(
            mon.ability == "pressure"
            and Name("GASTROACID") not in mon.effects
            and (not gas or mon.item == "abilityshield")
            for mon in foes.values()
        )

    def _identify(self, slot: str, member: Member) -> None:
        """Bind a previously disguised slot to the identity this seat now knows."""
        shown = self._slots[slot]
        if shown is member:
            return
        member.active_turns = shown.active_turns
        member.protect_counter = shown.protect_counter
        member.preparing = shown.preparing
        member.effects.update(shown.effects)
        member.current_hp_fraction = shown.current_hp_fraction
        shown.leave()
        shown.illusion_cleared = True
        self._slots[slot] = member

    def _read(self, lines: list[str]) -> None:
        """Record before applying each line, including intermediate HP changes."""
        for line in lines:
            parts = line.split("|")
            tag = parts[1]
            if tag in {"t:", "uhtml", "uhtmlchange"}:
                continue
            self._events.apply_line(parts, tokenizer, self._hp_before)
            if tag in {"upkeep", "turn"}:
                for guard in _GUARDS:
                    self.side_conditions.pop(_effect(guard), None)
                    self.opponent_side_conditions.pop(_effect(guard), None)
            if tag == "turn":
                self.turn = int(parts[2])
                for mon in self._slots.values():
                    mon.next_turn()
            elif tag == "-singleturn" and _effect(parts[3]).name.lower() in _GUARDS:
                own = parts[2][:2] == self.player_role
                conditions = self.side_conditions if own else self.opponent_side_conditions
                conditions[_effect(parts[3])] = self.turn
            elif tag in {"-fieldstart", "-fieldend"}:
                field = _effect(parts[2])
                if tag == "-fieldstart":
                    if field.name.endswith("TERRAIN"):
                        for old in tuple(self.fields):
                            if old.name.endswith("TERRAIN"):
                                del self.fields[old]
                    self.fields[field] = self.turn
                else:
                    self.fields.pop(field, None)
            elif tag == "-weather":
                # The reference encodes age since the latest announcement,
                # including upkeep, rather than time since the weather began.
                self.weather.clear()
                if parts[2] != "none":
                    self.weather[_effect(parts[2])] = self.turn
            elif tag in {"-sidestart", "-sideend"}:
                own = parts[2][:2] == self.player_role
                conditions = self.side_conditions if own else self.opponent_side_conditions
                condition = _effect(parts[3])
                if tag == "-sideend":
                    conditions.pop(condition, None)
                elif condition.name in {"SPIKES", "TOXIC_SPIKES"}:
                    conditions[condition] = conditions.get(condition, 0) + 1
                else:
                    conditions[condition] = self.turn
            elif tag in {"switch", "drag"}:
                self._switch(parts)
            elif len(parts) > 2 and (slot := parts[2][:3]) in self._slots:
                member = self._slots[slot]
                if tag == "swap":
                    # Ally Switch moves both active members without clearing
                    # counters, PP or other state that survives the exchange.
                    other = slot[:2] + "ab"[int(parts[3])]
                    self._slots[slot], self._slots[other] = self._slots[other], member
                elif tag == "replace":
                    self._identify(slot, self._shown_member(parts))
                elif tag == "-transform":
                    member.transform(self._slots[parts[3][:3]])
                elif tag == "faint":
                    if member.species == "dondozo":
                        for pos, partner in self._slots.items():
                            if pos[:2] == slot[:2]:
                                partner.effects.pop(Name("COMMANDER"), None)
                    self._slots.pop(slot).leave()
                else:
                    member.apply(parts, self._pressure(parts) if tag == "move" else 0)

    def refresh(self, view: BattleView, request: dict[str, Any] | None, lines: list[str]) -> None:
        if view.player_role != self.player_role:
            raise ValueError("View belongs to another seat")
        if request is not None and request["side"]["id"] != self.player_role:
            raise ValueError("Request belongs to another seat")
        if (request is None) != view.finished:
            raise ValueError("Expected a private request until game end")
        self.request = request
        self._read(lines)
        if request is not None and not view.teampreview:
            # A private request identifies our own Illusion user before any
            # public reveal. Keep subsequent move/PP records with that user.
            for pos, entry in zip("ab", request["side"]["pokemon"]):
                slot = self.player_role + pos
                if entry["active"] and slot in self._slots:
                    self._identify(slot, self.team[entry["ident"]])
        self.used_mega_evolve = view.used_mega_evolve
        self.opponent_used_mega_evolve = view.opponent_used_mega_evolve
        own = tuple(self.team.values())
        foes = tuple(self.opponent_team.values())
        for mon in view.team.values():
            own[mon.row].update(mon)
        for mon in view.opponent_team.values():
            foes[mon.row].update(mon)
        allies, opponents = view.active_pokemon, view.opponent_active_pokemon
        if not isinstance(allies, list) or not isinstance(opponents, list):
            raise ValueError("Expected doubles active positions")
        self.active_pokemon = [own[m.row] if m and not m.fainted else None for m in allies]
        self.opponent_active_pokemon = [
            foes[m.row] if m and not m.fainted else None for m in opponents
        ]
        self.teampreview = view.teampreview
        self.wait = False
        self.can_mega_evolve = [False, False]
        if request is None:
            # No new request. The encoder still uses the last switch list for
            # presence, even if a switch occurred on the final turn.
            self.decision = GAME_END_DECISION
            return
        self._request(request, own)

    def _request(self, request: dict[str, Any], own: tuple[Member, ...]) -> None:
        self.wait = request.get("wait", False)
        self.available_switches: list[list[Member]] = [[], []]
        party = request["side"]["pokemon"]
        reviving = any(entry.get("reviving") for entry in party)
        reserves = []
        for entry in party:
            member = self.team[entry["ident"]]
            if "/" in entry["condition"]:
                hp = int(entry["condition"].split("/")[1].split()[0])
                member.stats = {"hp": hp, **entry["stats"]}
                if target := member.transformed:
                    # Frozen p0 substitutes the open sheet's zero-point stats
                    # for copied non-HP stats. Never use the opponent's request.
                    copied = calculate_stats(
                        BaseStats.from_mapping(target.base_stats),
                        StatPoints(),
                        target.nature or "serious",
                        target.level,
                    )
                    member.stats = {**dict(zip(STAT_NAMES, copied, strict=True)), "hp": hp}
            elif member.stats is not None:
                # Faint conditions omit max HP, but stats can change on this turn.
                member.stats.update(entry["stats"])
            if reviving and member.fainted:
                reserves.append(member)
            elif not reviving and not entry["active"] and not member.fainted:
                reserves.append(member)
        slots = []
        for i, active in enumerate(self.active_pokemon):
            data = request["active"][i] if "active" in request and active else {}
            # Commander leaves all four moves enabled in the request. The
            # private party flag is the evidence that only a pass is possible.
            commanding = party[i].get("commanding", False)
            moves = data.get("moves", [])
            if active and not active.is_transformed:
                active.moves = active.base_moves
                if len(moves) == 1 and (called := moves[0]["id"]) not in active.moves:
                    active.moves = {called: Move.from_id(called)}
            targets = {}
            for move in moves:
                key = move["id"]
                if active and key in active.moves and "pp" in move:
                    active.moves[key].current_pp = move["pp"]
                if not commanding and not move.get("disabled"):
                    target = (
                        "self" if key == "recharge" else move.get("target") or _MOVES[key]["target"]
                    )
                    targets[key] = _targets(target, i)
            trapped = data.get("trapped", False)
            if not trapped and not commanding:
                self.available_switches[i] = reserves
            self.can_mega_evolve[i] = data.get("canMegaEvo", False)
            slots.append(
                SlotDecision(
                    switch_slots=tuple(
                        j for j, m in enumerate(own) if m in self.available_switches[i]
                    ),
                    move_targets=tuple(targets.get(key, ()) for key in active.moves)
                    if active
                    else (),
                    active=active is not None,
                    trapped=trapped,
                    force_switch=request.get("forceSwitch", (False, False))[i],
                    can_mega=self.can_mega_evolve[i],
                    forced_move=not commanding
                    and len(moves) == 1
                    and ("target" not in moves[0] or moves[0]["id"] == "struggle"),
                )
            )
        self.decision = DecisionView((slots[0], slots[1]), self.wait, self.teampreview, len(own))

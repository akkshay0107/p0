"""Checkpoint-facing state from one Pikapro player view and its visible protocol."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass
from typing import Any, NamedTuple

from pikapro import to_id
from pikapro.rl.view import BattleView, PokemonView

from p0.battle.events import SpatialEventRecorder, get_hp_fraction
from p0.battle.legality import GAME_END_DECISION, DecisionView, SlotDecision
from p0.model.resources import default_runtime_resources
from p0.model.tokenizer import tokenizer
from p0.replays.reconstruction.contract import COPYABLE_VOLATILES
from p0.teams.stat_points import STAT_NAMES, BaseStats, StatPoints, calculate_stats

_DEX = default_runtime_resources().dex
_MOVES = {entry["id"]: entry for entry in _DEX["moves"]}
_SPECIES = {entry["id"]: entry for entry in _DEX["species"]}
_BASE_FORMS = {key: to_id(entry["baseSpecies"]) for key, entry in _SPECIES.items()}
# These forms revert on leaving. Mega, Hero and Busted forms last.
_REVERTING = {"aegislash", "castform", "morpeko"}
_BOOSTS: tuple[str, ...] = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")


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


_CALLERS = {
    "[from] move: Copycat": "copycat",
    "[from] move: Sleep Talk": "sleeptalk",
    "[from] Sleep Talk": "sleeptalk",
}
_GUARDS = {"wideguard", "quickguard"}
_TURN_COUNTERS = frozenset(
    "BIDE BIND CLAMP DISABLE DOOMDESIRE EMBARGO ENCORE FIRESPIN FUTURESIGHT GRAVITY "
    "HEALBLOCK INFESTATION MAGMASTORM MAGNETRISE SANDTOMB SKYDROP SLOWSTART SNAPTRAP "
    "TAUNT TELEKINESIS THROATCHOP THUNDERCAGE UPROAR WHIRLPOOL WRAP".split()
)
_ONE_TURN = frozenset(
    "AFTERYOU BANEFULBUNKER BEAKBLAST BURNINGBULWARK CRAFTYSHIELD FEINT FLINCH "
    "FOCUSPUNCH FOLLOWME KINGSSHIELD CUSTAPBERRY MINDREADER MAGICCOAT OBSTRUCT "
    "PROTECT QUASH QUICKCLAW QUICKDRAW QUICKGUARD RAGEPOWDER SPIKYSHIELD "
    "SPOTLIGHT WIDEGUARD INSTRUCT".split()
)


def _form_types(species: str) -> tuple[Name, ...]:
    return tuple(Name(t.upper()) for t in _SPECIES[species]["types"])


class Member:
    """A stable roster row, including the two allies omitted after preview."""

    def __init__(
        self,
        pokemon: PokemonView,
        *,
        moves: tuple[str, ...] | None = None,
        nature: str = "",
        item: str = "",
        ability: str = "",
    ):
        self.row = pokemon.row
        # Forms and Transform change the displayed species during a game. Species
        # Clause keeps the base species unique on a team, so it names the member.
        self.identity = _BASE_FORMS.get(pokemon.species, pokemon.species)
        self.stats: dict[str, int] | None = None
        self.nature = to_id(nature) or None
        self.item = to_id(item) or None
        self.sheet_item = self.item
        # Set once Pikapro's one record has covered two displays of this member.
        # Its items, HP and faints then come from the log.
        self.shared_record = False
        self.ability = to_id(ability) or None
        if moves is None:
            moves = tuple(pokemon.moves)
        self.sheet_ability = self.ability
        self.original_ability = self.ability
        # The form that survives switching out, known once a view arrives.
        self.lasting_form: str | None = None
        self.status: Name | None = None
        self.status_counter = 0
        self.fainted = False
        self.revealed = False
        self.boosts: dict[str, int] = dict.fromkeys(_BOOSTS, 0)
        self.current_hp_fraction = 0.0
        # HP, status and its counter before this display last entered.
        self.before_entry: tuple[float, Name | None, int] = (0.0, None, 0)
        self.item_before_entry = self.item
        self.base_moves = {key: Move.from_id(key) for key in map(to_id, moves)}
        # Like the live adapter, leave selection to the encoder's evidence
        # from active slots, available switches and faints.
        self.selected_in_teampreview = False
        self.effects: dict[Name, int] = {}
        self.untransformed_stats: dict[str, int] | None = None
        self.leave()

    @classmethod
    def from_packed(cls, pokemon: PokemonView, sheet: str) -> Member:
        _, _, item, ability, ids, nature, *_ = sheet.split("|")
        return cls(pokemon, moves=tuple(ids.split(",")), nature=nature, item=item, ability=ability)

    def leave(self) -> None:
        if self.untransformed_stats is not None:
            # A terminal faint has no subsequent request to restore these.
            self.stats = self.untransformed_stats
            self.untransformed_stats = None
        self.transformed: Member | None = None
        self.moves = self.base_moves
        if self.lasting_form is not None:
            # The member can return, or the game can end, before the next view.
            self.show_form(self.lasting_form)
            self.ability = self._lasting_ability()
        self.active_turns = 0
        self.boosts = dict.fromkeys(self.boosts, 0)
        self.effects.clear()
        self.last_move: Move | None = None
        self.preparing = False
        self.protect_counter = 0

    @property
    def is_transformed(self) -> bool:
        return self.transformed is not None

    @property
    def stats_are_imputed(self) -> bool:
        # Only an ally's copied stats were available in our private request.
        return self.transformed is not None and self.transformed.stats is None

    def transform(self, target: Member) -> None:
        # Copy the visible form at this instant, including its current moves.
        # Later changes to the target must not rewrite this snapshot.
        self.untransformed_stats = self.stats
        self.transformed = copy(target)
        self.moves = {}
        for key, move in target.moves.items():
            copied = copy(move)
            copied.current_pp = copied.max_pp = min(5, move.max_pp)
            self.moves[key] = copied
        self.species = target.species
        self.base_species = target.base_species
        self.base_stats = {**target.base_stats, "hp": self.base_stats["hp"]}
        self.weight = target.weight
        self._set_types(target.own_types, target.added_type)
        self.ability = target.ability
        self.boosts = dict(target.boosts)

    def _set_types(self, types: tuple[Name, ...], added: Name | None = None) -> None:
        self.own_types, self.added_type = types, added
        self.types = types = (*types, added) if added else types
        # Roost's lost Flying type returns at upkeep, unless the types change.
        self.airborne_types: tuple[Name, ...] | None = None
        self.type_1 = types[0] if types else Name("THREE_QUESTION_MARKS")
        self.type_2 = types[1] if len(types) > 1 else None

    def land(self) -> None:
        airborne = self.own_types
        grounded = tuple(t for t in airborne if t.name != "FLYING")
        self._set_types(grounded or (Name("NORMAL"),), self.added_type)
        self.airborne_types = airborne

    def take_off(self) -> None:
        if self.airborne_types is not None:
            self._set_types(self.airborne_types, self.added_type)

    def reflect_type(self, source: Member) -> None:
        types = tuple(t for t in source.own_types if t.name != "THREE_QUESTION_MARKS")
        self._set_types(types or (Name("NORMAL"),), source.added_type)

    def show_form(self, species: str) -> None:
        """Apply a form the log announced, without waiting for the next view."""
        form = _SPECIES[species]
        self.species = species
        self.base_species = _BASE_FORMS[species]
        self.base_stats = form["baseStats"]
        self.weight = form["weightkg"]
        self._set_types(_form_types(species))

    def _lasting_ability(self) -> str | None:
        form = _SPECIES[self.lasting_form] if self.lasting_form else None
        if form and "Mega" in form["forme"].split("-"):
            return to_id(form["abilities"]["0"])
        return self.original_ability

    @property
    def first_turn(self) -> bool:
        return self.active_turns == 1

    def set_condition(self, condition: str) -> None:
        # A switch can reuse a previously statused display for a healthy
        # disguise. Follow the slot until replace identifies the actor.
        self.current_hp_fraction = get_hp_fraction(condition)
        status = condition.partition(" ")[2]
        self.status = Name(status.upper()) if status else None

    def next_turn(self) -> None:
        self.active_turns += 1
        if self.status == Name("TOX"):
            self.status_counter += 1
        for effect in tuple(self.effects):
            if effect.name in _ONE_TURN:
                del self.effects[effect]
            elif effect.name in _TURN_COUNTERS:
                self.effects[effect] += 1

    def apply(self, parts: list[str], pressure: int) -> None:
        tag = parts[1]
        # Count visible sleep attempts and toxic turn boundaries. Snapshot
        # counters instead describe the simulator's residual damage timing.
        if tag == "-status":
            self.status = Name(parts[3].upper())
        elif tag == "-curestatus":
            self.status = None
            self.status_counter = 0
        elif tag in {"cant", "move"} and self.status == Name("SLP"):
            self.status_counter += 1
        if tag == "-enditem":
            self.item = None
        elif tag == "-item":
            self.item = to_id(parts[3])
        elif tag in {"-boost", "-unboost", "-setboost"}:
            stat, amount = parts[3], int(parts[4])
            if tag != "-setboost":
                amount = self.boosts.get(stat, 0) + (amount if tag == "-boost" else -amount)
            self.boosts[stat] = max(-6, min(6, amount))
        elif tag == "-clearboost":
            self.boosts = dict.fromkeys(self.boosts, 0)
        elif tag == "-clearnegativeboost":
            self.boosts = {stat: max(0, n) for stat, n in self.boosts.items()}
        elif tag == "-clearpositiveboost":
            self.boosts = {stat: min(0, n) for stat, n in self.boosts.items()}
        elif tag == "-invertboost":
            self.boosts = {stat: -n for stat, n in self.boosts.items()}
        elif tag in {"detailschange", "-formechange"}:
            form = to_id(parts[3].split(",")[0])
            self.show_form(form)
            if tag == "detailschange":
                # Unlike -formechange, this form survives switching out.
                self.lasting_form = form
                self.ability = self._lasting_ability()
        elif tag == "-ability":
            self.ability = to_id(parts[3])
        elif tag == "move":
            self._move(parts, pressure)
        elif tag == "cant":
            self.protect_counter = 0
        elif tag == "-prepare":
            self.preparing = True
        elif tag == "-activate" and parts[3] == "item: Leppa Berry":
            move = self.moves[to_id(parts[4])]
            recovery = 20 if self.ability == "ripen" else 10
            move.current_pp = min(move.max_pp, move.current_pp + recovery)
        elif tag == "-endability":
            self.effects[Name("GASTROACID")] = 0
        elif tag == "-activate" and parts[3] in {
            "move: Trick",
            "ability: Wandering Spirit",
            "ability: Symbiosis",
        }:
            # These update items or abilities, without adding a volatile.
            return
        elif tag in {"-singleturn", "-singlemove", "-start", "-activate"}:
            effect = _effect(parts[3])
            if effect.name == "TYPECHANGE" and not parts[4].startswith("["):
                # Burn Up and Double Shock preserve the lost type's position.
                self._set_types(
                    tuple(
                        Name("THREE_QUESTION_MARKS" if t == "???" else t.upper())
                        for t in parts[4].split("/")
                    )
                )
            elif effect.name == "TYPEADD":
                airborne = self.airborne_types
                self._set_types(self.own_types, Name(parts[4].upper()))
                self.airborne_types = airborne
            elif effect.name == "ROOST":
                self.land()
            if effect.name in {
                "FEINT",
                "SHADOWFORCE",
                "PHANTOMFORCE",
                "HYPERSPACEFURY",
                "HYPERSPACEHOLE",
            }:
                self.protect_counter = 0
            self.effects.setdefault(effect, 0)
        elif tag == "-end":
            self.effects.pop(_effect(parts[3]), None)
            if parts[3] == "typechange":
                self._set_types(_form_types(self.species))

    def _move(self, parts: list[str], pressure: int) -> None:
        move_id = to_id(parts[3])
        if move_id == "minimize":
            # There is no separate -start announcement for Minimize.
            self.effects.setdefault(Name("MINIMIZE"), 0)
        if parts[-1] in {"[from] ability: Magic Bounce", "[from] ability: Dancer"}:
            return
        self.preparing = False
        if move_id == "struggle":
            self.last_move = None
            self.protect_counter = 0
            return
        # A continuation (e.g. Solar Blade or Uproar) has already paid PP.
        if "[from] lockedmove" in parts or "[from]lockedmove" in parts:
            self.protect_counter = 0
            return
        # Called moves leave the caller as the last move. Its base PP
        # was spent on the first line. Pressure applies to the target
        # of the called move, even when that move is also on the sheet.
        for source in parts[4:]:
            if caller_id := _CALLERS.get(source):
                caller = self.moves.get(caller_id)
                if caller:
                    caller.current_pp = max(0, caller.current_pp - pressure)
                self.protect_counter = 0
                return
        move = self.moves.get(move_id)
        # A disguise can use moves outside the displayed sheet. Frozen p0
        # retains these for stat estimation even beyond the four move tokens.
        if move is None and self.sheet_ability and not self.is_transformed:
            move = self.moves[move_id] = Move.from_id(move_id)
        # Round changes move order, but each user still spends its own PP.
        if move:
            move.current_pp = max(0, move.current_pp - 1 - pressure)
            if move.type.name == "Electric" and _MOVES[move_id]["basePower"] > 0:
                self.effects.pop(Name("CHARGE"), None)
        self.last_move = move
        guarding = _MOVES[move_id].get("stallingMove") or move_id in _GUARDS
        if guarding and parts[-1] not in {"[still]", "[miss]", "[notarget]"}:
            self.protect_counter += 1
        else:
            self.protect_counter = 0

    def _update_form(self, pokemon: PokemonView) -> None:
        self.species = pokemon.species
        if self.species == "greninja" and (pokemon.ability or self.sheet_ability) == "battlebond":
            self.species = "greninjabond"
        self.base_species = pokemon.base_species or self.species
        self.weight = _SPECIES[self.species]["weightkg"]
        self.base_stats = pokemon.base_stats
        self.level = pokemon.level
        self._set_types(tuple(Name(t.upper()) for t in pokemon.types))

    def update(self, pokemon: PokemonView) -> None:
        # Pikapro keeps one record per roster member, so a Pokemon and its
        # Illusion copy overwrite each other, and errors can outlast the
        # disguise. After the first view, forms, types and boosts come from the
        # log, as do opposing abilities. Our request names our own abilities.
        if self.lasting_form is None:
            self._update_form(pokemon)
            self.lasting_form = self.species
        if pokemon.own:
            self.ability = pokemon.ability or self.sheet_ability
        self.revealed |= pokemon.revealed or pokemon.active
        if not pokemon.own and self.shared_record:
            return
        # A sheet names the item until the log shows it.
        unknown = pokemon.item == "unknown_item"
        self.item = self.sheet_item if unknown else pokemon.item or None
        # A broken disguise proves the copied member was brought. If it never
        # entered itself, Pikapro calls it unrevealed and gives its full HP.
        # Keep a faint that only a returning Illusion copy revealed.
        if pokemon.own or (self.revealed and (pokemon.fainted or not self.fainted)):
            self.status = Name(pokemon.status.upper()) if pokemon.status else None
            self.fainted = pokemon.fainted
            self.current_hp_fraction = pokemon.current_hp_fraction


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


class VisibleState:
    """Roster and slot history shared by public channels and native seats."""

    def __init__(self, player_role: str, team: dict[str, Member], opponent_team: dict[str, Member]):
        self.player_role = player_role
        self.opponent_role = "p2" if player_role == "p1" else "p1"
        self.team = team
        self.opponent_team = opponent_team
        self._slots: dict[str, Member] = {}
        self._twins: dict[Member, Member] = {}
        self._illusion = next(
            (m for m in self.opponent_team.values() if m.sheet_ability == "illusion"), None
        )
        self.fields: dict[Name, int] = {}
        self.weather: dict[Name, int] = {}
        self.side_conditions: dict[Name, int] = {}
        self.opponent_side_conditions: dict[Name, int] = {}
        self.turn = 0

    def _visible_member(self, ident: str) -> Member | None:
        # Revival Blessing names a reserve without an active slot.
        if ident[2:4] == ": ":
            roster = self.team if ident[:2] == self.player_role else self.opponent_team
            return roster.get(ident)
        return self._slots.get(ident[:3])

    def _hp_before(self, ident: str) -> float | None:
        mon = self._visible_member(ident)
        return mon.current_hp_fraction if mon else None

    def _shown_member(self, parts: list[str]) -> Member:
        role = parts[2][:2]
        # Open sheets show species (Indeedee-F) where a switch can
        # use a nickname (Indeedee). Resolve foes by the displayed form.
        if role == self.player_role:
            return self.team[role + parts[2][3:]]
        species = to_id(parts[3].split(",")[0])
        identity = _BASE_FORMS.get(species, species)
        foes = self.opponent_team.values()
        shown = next((m for m in foes if m.identity == identity), None)
        # Illusion can also copy a transformed partner, which shows the species
        # it copied. That species need not be on this team.
        return shown or next(
            m for m in foes if m.is_transformed and _BASE_FORMS.get(m.species) == identity
        )

    def _depart(self, slot: str, leaving: Member, *, revealed: bool = False) -> None:
        # The remaining active display takes the roster row when its
        # same-species partner leaves. Keep both histories until a reveal.
        if slot[:2] != self.opponent_role or self._illusion is None:
            return
        partner = self._slots.get(slot[:2] + ("b" if slot[2] == "a" else "a"))
        if partner and partner.identity == leaving.identity:
            for key, member in self.opponent_team.items():
                if member is leaving:
                    self.opponent_team[key] = partner
            # A public reveal resolves the pair. The disguise can never
            # supply the real member's history on a later switch.
            if not revealed:
                self._twins[partner] = leaving

    def _reveal(self, shown: Member) -> None:
        # Restore the other display when an unresolved pair is identified.
        for key, member in self.opponent_team.items():
            twin = self._twins.get(member)
            if twin and (member is shown or twin.fainted):
                self.opponent_team[key] = self._twins.pop(member)

    def _switch(self, parts: list[str]) -> None:
        slot = parts[2][:3]
        member = self._shown_member(parts)
        if outgoing := self._slots.get(slot):
            causes = {to_id(value.removeprefix("[from]")) for value in parts[5:]}
            if causes & {"batonpass", "movebatonpass"}:
                member.boosts = dict(outgoing.boosts)
                member.effects.update(
                    {
                        key: value
                        for key, value in outgoing.effects.items()
                        if to_id(key.name) in COPYABLE_VOLATILES
                    }
                )
            elif causes & {"shedtail", "moveshedtail"} and Name("SUBSTITUTE") in outgoing.effects:
                member.effects[Name("SUBSTITUTE")] = outgoing.effects[Name("SUBSTITUTE")]
            if outgoing.status == Name("TOX"):
                outgoing.status_counter = 0
            # Champions reports Regenerator HP in a silent -heal before the switch.
            outgoing.leave()
            self._depart(slot, outgoing)
        partner = slot[:2] + ("b" if slot[2] == "a" else "a")
        if self._slots.get(partner) is member and member in self._twins:
            key = next(k for k, m in self.opponent_team.items() if m is member)
            member = self.opponent_team[key] = self._twins.pop(member)
        elif self._slots.get(partner) is member:
            # An Illusion user and its model can occupy both active slots.
            # Keep the previous display independent until a public reveal.
            # Only the log says which of the two an event belongs to.
            member.shared_record = True
            self._slots[partner] = deepcopy(member)
            member.leave()
        if member is self._illusion:
            self._reveal(member)
        elif member.fainted and self._illusion and slot[:2] == self.opponent_role:
            # A displayed faint cannot belong to a returning member. A
            # Revival Blessing heal would already have cleared the faint.
            self._illusion.fainted = True
            self._illusion.current_hp_fraction = 0.0
        member.before_entry = (member.current_hp_fraction, member.status, member.status_counter)
        member.item_before_entry = member.item
        form = to_id(parts[3].split(",")[0])
        if form != member.species and member.species != "greninjabond":
            # An Illusion copy can predate a lasting change to the real member,
            # or show the species a transformed partner copied.
            member.show_form(form)
            if member.identity == _BASE_FORMS[form] and member.identity not in _REVERTING:
                member.lasting_form = form
                member.ability = member._lasting_ability()
        member.fainted = False
        member.revealed = True
        member.set_condition(parts[4])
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
        member.boosts = dict(shown.boosts)
        types = shown.airborne_types or shown.own_types
        if shown.added_type or types != _form_types(shown.species):
            # Soak and similar moves changed the user, not the copied member.
            member._set_types(types, shown.added_type)
        member.current_hp_fraction = shown.current_hp_fraction
        member.status, shown.status = shown.status, None
        member.shared_record |= shown.shared_record
        if shown.item != shown.item_before_entry:
            member.item, shown.item = shown.item, shown.item_before_entry
        if slot[:2] == self.opponent_role:
            self._depart(slot, shown, revealed=True)
            self._reveal(shown)
        shown.leave()
        # The disguise's readings never belonged to the copied member.
        shown.current_hp_fraction, shown.status, shown.status_counter = shown.before_entry
        self._slots[slot] = member

    def read_lines(self, lines: list[str], recorder: SpatialEventRecorder | None = None) -> None:
        """Record before applying each line, including intermediate HP changes."""
        for line in lines:
            parts = line.split("|")
            tag = parts[1]
            if tag in {"t:", "uhtml", "uhtmlchange"}:
                continue
            if recorder is not None:
                recorder.apply_line(parts, tokenizer, self._hp_before)
            if tag in {"upkeep", "turn"}:
                # A forced replacement can precede the next turn marker.
                for active in self._slots.values():
                    active.effects.pop(Name("ROOST"), None)
                    active.take_off()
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
            elif tag == "-weather" and "[upkeep]" not in parts:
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
            elif tag == "-clearallboost":
                for mon in self._slots.values():
                    mon.boosts = dict.fromkeys(mon.boosts, 0)
            elif tag in {"switch", "drag"}:
                self._switch(parts)
            elif tag in {"-damage", "-heal", "-sethp"}:
                if member := self._visible_member(parts[2]):
                    member.set_condition(parts[3])
                    # Item attribution belongs to the display too. Healing
                    # after consumption must not restore an expended berry.
                    if len(parts) == 5 and parts[4].startswith("[from] item:"):
                        item = to_id(parts[4].split(":", 1)[1])
                        if tag == "-damage" or (
                            tag == "-heal"
                            and member.item
                            and "berry" not in item
                            and "herb" not in item
                        ):
                            member.item = item
                    if tag == "-heal" and member.current_hp_fraction:
                        member.fainted = False
            elif len(parts) > 2 and (slot := parts[2][:3]) in self._slots:
                member = self._slots[slot]
                if tag == "swap":
                    # Ally Switch moves both active members without clearing
                    # counters, PP or other state that survives the exchange.
                    other = slot[:2] + "ab"[int(parts[3])]
                    self._slots[slot], self._slots[other] = self._slots[other], member
                elif tag == "replace":
                    self._identify(slot, self._shown_member(parts))
                elif tag == "-activate" and parts[3] == "ability: Mummy":
                    target = parts[-1] if parts[-1].startswith("[of] ") else parts[4]
                    holder = self._slots[target.removeprefix("[of] ")[:3]]
                    holder.ability = "mummy"
                elif (
                    tag == "-activate"
                    and parts[3] in {"Skill Swap", "move: Skill Swap"}
                    and parts[-1].startswith("[of] ")
                ):
                    # Allied swaps omit the two names. Both abilities were
                    # already disclosed on the sheets.
                    other = self._slots[parts[-1].removeprefix("[of] ")[:3]]
                    if parts[4:6] == ["", ""]:
                        # At zero HP the public parser has already cleared
                        # temporary abilities. The private party still knows them.
                        member.ability, other.ability = (
                            other.ability
                            if other.current_hp_fraction or slot[:2] == self.player_role
                            else other.sheet_ability,
                            member.ability,
                        )
                    else:
                        member.ability, other.ability = (
                            to_id(parts[4]),
                            to_id(parts[5]),
                        )
                        member.apply(parts, 0)
                elif tag == "-start" and "[from] move: Reflect Type" in parts:
                    source = self._slots[parts[5].removeprefix("[of] ")[:3]]
                    member.reflect_type(source)
                elif tag == "-copyboost":
                    member.boosts = dict(self._slots[parts[3][:3]].boosts)
                elif tag == "-swapboost":
                    other = self._slots[parts[3][:3]]
                    named = parts[4] if len(parts) > 4 and not parts[4].startswith("[") else ""
                    for stat in named.split(", ") if named else _BOOSTS:
                        ours, theirs = member.boosts.get(stat, 0), other.boosts.get(stat, 0)
                        member.boosts[stat], other.boosts[stat] = theirs, ours
                elif tag == "-transform":
                    member.transform(self._slots[parts[3][:3]])
                elif tag == "faint":
                    if member.species == "dondozo":
                        for pos, partner in self._slots.items():
                            if pos[:2] == slot[:2]:
                                partner.effects.pop(Name("COMMANDER"), None)
                    member.current_hp_fraction = 0.0
                    member.fainted = True
                    member.status = Name("FNT")
                    self._slots.pop(slot).leave()
                    self._depart(slot, member)
                else:
                    member.apply(parts, self._pressure(parts) if tag == "move" else 0)

    def update_opponents(self, view: BattleView) -> None:
        foes = tuple(self.opponent_team.values())
        self.opponent_active_pokemon = [self._slots.get(self.opponent_role + pos) for pos in "ab"]
        for mon in view.opponent_team.values():
            foes[mon.row].update(mon)


class Seat(VisibleState):
    """One seat owns its roster, event interval and latest private request."""

    def __init__(self, view: BattleView, request: dict[str, Any], opponent_sheet: str):
        if not view.teampreview or not request.get("teamPreview"):
            raise ValueError("Seat tracking must begin at team preview")
        player_role = request["side"]["id"]
        team = {
            entry["ident"]: Member(mon)
            for entry, mon in zip(request["side"]["pokemon"], view.team.values(), strict=True)
        }
        _, _, role, packed = opponent_sheet.split("|", 3)
        if role == player_role:
            raise ValueError("Expected the opponent's open team sheet")
        opponent_team = {
            f"{role}: {sheet.partition('|')[0]}": Member.from_packed(mon, sheet)
            for sheet, mon in zip(packed.split("]"), view.opponent_team.values(), strict=True)
        }
        super().__init__(player_role, team, opponent_team)
        self._events = SpatialEventRecorder(player_role=self.player_role)
        self.stat_cache: dict[Any, Any] = {}
        self.refresh(view, request, [])
        for mon in team.values():
            mon.original_ability = mon.ability

    @property
    def spatial_events(self):
        return self._events.pending()

    @property
    def retry(self) -> bool:
        return self._events.consumed

    def consume(self) -> None:
        self._events.consume()

    def last_move(self, pokemon: Member) -> str | None:
        return pokemon.last_move.id if pokemon.last_move else None

    def refresh(self, view: BattleView, request: dict[str, Any] | None, lines: list[str]) -> None:
        if view.player_role != self.player_role:
            raise ValueError("View belongs to another seat")
        if request is not None and request["side"]["id"] != self.player_role:
            raise ValueError("Request belongs to another seat")
        if (request is None) != view.finished:
            raise ValueError("Expected a private request until game end")
        self.request = request
        self.read_lines(lines, self._events)
        if request is not None and not view.teampreview:
            # A private request identifies our own Illusion user before any
            # public reveal. Keep subsequent move/PP records with that user.
            for pos, entry in zip("ab", request["side"]["pokemon"]):
                slot = self.player_role + pos
                if entry["active"] and slot in self._slots:
                    ident = entry["ident"]
                    shown = self._slots[slot]
                    if shown.identity == self.team[ident].identity:
                        # The private request identifies the original of two copies.
                        self.team[ident] = shown
                    else:
                        self._identify(slot, self.team[ident])
        self.used_mega_evolve = view.used_mega_evolve
        self.opponent_used_mega_evolve = view.opponent_used_mega_evolve
        own = tuple(self.team.values())
        for mon in view.team.values():
            own[mon.row].update(mon)
        allies = view.active_pokemon
        if not isinstance(allies, list):
            raise ValueError("Expected doubles active positions")
        self.active_pokemon = [own[m.row] if m and not m.fainted else None for m in allies]
        self.update_opponents(view)
        self.teampreview = view.teampreview
        self.can_mega_evolve = [False, False]
        if request is None:
            self._finish()
        else:
            self._request(request, own)

    def finish_channel(self, view: BattleView, lines: list[str]) -> None:
        # ChannelSession's own party is the last private request. At game end
        # there is no new request, so a refresh would undo final damage,
        # faints, item use and switches. The player's log has the exact HP.
        if not view.finished or view.player_role != self.player_role:
            raise ValueError("Expected this seat's finished channel")
        self.read_lines(lines, self._events)
        # The view's party positions predate any last switch, so our own forms,
        # types, abilities and boosts come from the log just applied.
        self.active_pokemon = [self._slots.get(self.player_role + pos) for pos in "ab"]
        self.update_opponents(view)
        self.used_mega_evolve = view.used_mega_evolve
        self.opponent_used_mega_evolve = view.opponent_used_mega_evolve
        self.can_mega_evolve = [False, False]
        self.teampreview = False
        self.request = None
        self._finish()

    def _finish(self) -> None:
        self.wait = False
        # The terminal encoder uses the last switch list and any forced
        # move on the previous request, even after a final-turn switch.
        for i, active in enumerate(self.active_pokemon):
            if active and (called := self._sole_moves[i]) and called.id not in active.moves:
                active.moves = {called.id: called}
        self.decision = GAME_END_DECISION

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
                target = member.transformed
                if target and target.stats is not None:
                    # An ally's exact stats are known from our own request.
                    member.stats = {**target.stats, "hp": hp}
                elif target:
                    # Estimate the copied non-HP stats from the open sheet alone.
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
        # Showdown demands a revival only while a healthy reserve could switch in.
        can_decline = reviving and not any(
            not entry["active"] and not self.team[entry["ident"]].fainted for entry in party
        )
        slots = []
        self._sole_moves: list[Move | None] = [None, None]
        for i, active in enumerate(self.active_pokemon):
            data = request["active"][i] if "active" in request and active else {}
            # Commander leaves all four moves enabled in the request. The
            # private party flag is the evidence that only a pass is possible.
            commanding = bool(data) and party[i].get("commanding", False)
            moves = data.get("moves", [])
            if active and not active.is_transformed:
                active.moves = active.base_moves
                available = [m["id"] for m in moves if not m.get("disabled")]
                if len(available) == 1:
                    called = available[0]
                    if called not in active.moves:
                        active.moves = {called: Move.from_id(called)}
                    self._sole_moves[i] = active.moves[called]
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
            force_switch = request.get("forceSwitch", (False, False))[i]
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
                    force_switch=force_switch,
                    can_pass=can_decline and force_switch,
                    can_mega=self.can_mega_evolve[i],
                    forced_move=not commanding
                    and len(moves) == 1
                    and ("target" not in moves[0] or moves[0]["id"] == "struggle"),
                )
            )
        self.decision = DecisionView((slots[0], slots[1]), self.wait, self.teampreview, len(own))

"""Battle, team, and Pokémon views used by the battle engine and observation builder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from p0.battle.events import EventRecord
from p0.battle.legality import DecisionView


class NamedEffectView(Protocol):
    """Protocol for named effects like weather, status, and field conditions."""

    @property
    def name(self) -> str: ...


class MoveView(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def type(self) -> Any: ...

    @property
    def category(self) -> Any: ...

    @property
    def current_pp(self) -> int | None: ...

    @property
    def max_pp(self) -> int | None: ...


class PokemonView(Protocol):
    @property
    def species(self) -> str | None: ...

    @property
    def base_species(self) -> str: ...

    @property
    def ability(self) -> str | None: ...

    @property
    def item(self) -> str | None: ...

    @property
    def nature(self) -> str | None: ...

    @property
    def moves(self) -> Mapping[str, Any]: ...

    @property
    def type_1(self) -> Any: ...

    @property
    def type_2(self) -> Any: ...

    @property
    def status(self) -> Any: ...

    @property
    def base_stats(self) -> Mapping[str, int]: ...

    @property
    def stats(self) -> Mapping[str, int | None] | None: ...

    @property
    def stats_are_imputed(self) -> bool: ...

    @property
    def boosts(self) -> Mapping[str, int]: ...

    @property
    def current_hp_fraction(self) -> float: ...

    @property
    def protect_counter(self) -> int: ...

    @property
    def first_turn(self) -> bool: ...

    @property
    def weight(self) -> float: ...

    @property
    def fainted(self) -> bool: ...

    @property
    def revealed(self) -> bool: ...

    @property
    def selected_in_teampreview(self) -> bool | None: ...

    @property
    def effects(self) -> Mapping[Any, int]: ...

    @property
    def status_counter(self) -> int: ...

    @property
    def preparing(self) -> Any: ...

    @property
    def last_move(self) -> MoveView | None: ...

    @property
    def level(self) -> int | None: ...

    @property
    def types(self) -> Sequence[Any]: ...


class FieldView(Protocol):
    @property
    def weather(self) -> Mapping[Any, int]: ...

    @property
    def fields(self) -> Mapping[Any, int]: ...

    @property
    def side_conditions(self) -> Mapping[Any, int]: ...

    @property
    def opponent_side_conditions(self) -> Mapping[Any, int]: ...

    @property
    def turn(self) -> int: ...

    @property
    def used_mega_evolve(self) -> bool: ...

    @property
    def opponent_used_mega_evolve(self) -> bool: ...


class BattleView(FieldView, Protocol):
    @property
    def team(self) -> Mapping[str, Any]: ...

    @property
    def opponent_team(self) -> Mapping[str, Any]: ...

    @property
    def active_pokemon(self) -> Sequence[Any | None]: ...

    @property
    def opponent_active_pokemon(self) -> Sequence[Any | None]: ...

    @property
    def available_switches(self) -> Sequence[Sequence[Any]]: ...

    @property
    def can_mega_evolve(self) -> Sequence[bool]: ...

    @property
    def teampreview(self) -> bool: ...

    @property
    def player_role(self) -> str | None: ...

    @property
    def wait(self) -> bool: ...

    @property
    def decision(self) -> DecisionView: ...

    @property
    def stat_cache(self) -> dict[Any, Any]: ...

    @property
    def spatial_events(self) -> Sequence[EventRecord]: ...

    def last_move(self, pokemon: Any) -> str | None: ...

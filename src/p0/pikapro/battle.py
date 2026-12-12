"""One M-D game with open sheets and two independent player perspectives."""

import logging
from collections.abc import Sequence

import orjson
import pikapro
from poke_env.battle import DoubleBattle
from poke_env.teambuilder import Teambuilder

from p0.format_config import FORMAT
from p0.pikapro.actions import to_choice
from p0.runtime import poke_env_patches
from p0.runtime.live_event_capture import consume_events
from p0.runtime.poke_env_battle_adapter import PokeEnvBattleView, battle_view, current_battle_view

LOGGER = logging.getLogger(__name__)


class RetryChoice(ValueError):
    """An unavailable order revealed new information in this seat's request."""


class PikaproBattle:
    """Pikapro resolves orders. The existing parser tracks only each seat's visible log."""

    def __init__(
        self, teams: Sequence[str], seed: int | bytes, *, players: Sequence[str] | None = None
    ) -> None:
        """Start with two packed Showdown teams in seat order."""
        poke_env_patches.install(LOGGER)
        self.engine = pikapro.Battle(
            FORMAT.battle_format, teams, seed=seed, players=players, log=True
        )
        self._seats = [DoubleBattle("native", name, LOGGER, gen=9) for name in self.engine.players]
        self._cursor = 0
        # The single-game format offers OTS. Both players accept before choosing leads.
        sheets = self.engine.open_team_sheets()
        for side, seat in enumerate(self._seats):
            self._read_events(side, seat)
            _, _, role, packed = sheets[1 - side].split("|", 3)
            seat.apply_teambuilder_team(
                role, Teambuilder.parse_packed_team(packed), seat.teampreview_opponent_team
            )
            seat.apply_teambuilder_team(
                f"p{side + 1}", Teambuilder.parse_packed_team(teams[side]), seat.teampreview_team
            )
            self._read_request(side, seat)
        self._cursor = self.engine.event_count

    def _read_events(self, side: int, seat: DoubleBattle) -> None:
        for line in self.engine.log(side, start=self._cursor):
            parts = line.split("|")
            tag = parts[1]
            if tag in {"t:", "uhtml", "uhtmlchange"}:
                continue
            if tag == "win":
                seat.won_by(parts[2])
            elif tag == "tie":
                seat.tied()
            else:
                seat.parse_message(parts)

    def _read_request(self, side: int, seat: DoubleBattle) -> None:
        if not self.engine.over:
            seat.parse_request(orjson.loads(self.engine.request_json(side)))
        battle_view(seat)

    def acting_sides(self) -> tuple[int, ...]:
        if self.engine.over:
            return ()
        return tuple(side for side in (0, 1) if self.engine.request_kind(side) != "wait")

    def view(self, side: int) -> PokeEnvBattleView:
        if side not in (0, 1) or (not self.engine.over and side not in self.acting_sides()):
            raise ValueError(f"Seat {side} has no current decision")
        return self.observation_view(side)

    def observation_view(self, side: int) -> PokeEnvBattleView:
        """The fixed-width collector also encodes waiting seats and terminal views."""
        return current_battle_view(self._seats[side])

    def submit(self, side: int, actions: tuple[int, int]) -> pikapro.Choice:
        if side not in self.acting_sides():
            raise ValueError(f"Seat {side} has no pending choice")
        seat = self._seats[side]
        choice = to_choice(seat, actions)
        try:
            advanced = self.engine.submit(side, choice)
        except ValueError as exc:
            # A blind switch can reveal a trap. Retry only on a revised private
            # request. Invalid orders and engine discrepancies must stay visible.
            if not str(exc).startswith("[Unavailable choice]"):
                raise
            if orjson.loads(self.engine.request_json(side)) == seat.last_request:
                raise
            consume_events(seat)
            self._read_request(side, seat)
            raise RetryChoice(str(exc)) from exc
        # False means the engine accepted this choice and awaits the other seat.
        consume_events(seat)
        if advanced:
            for player, tracker in enumerate(self._seats):
                self._read_events(player, tracker)
                self._read_request(player, tracker)
            self._cursor = self.engine.event_count
        return choice

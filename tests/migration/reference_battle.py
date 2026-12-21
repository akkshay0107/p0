"""Exercise live channel tracking on each seat's private game stream."""

from collections.abc import Sequence

import orjson
import pikapro
from pikapro.showdown import BattleRoom, to_id

from p0.format_config import FORMAT
from p0.pikapro.actions import RetryChoice, to_choice
from p0.pikapro.live import LiveBattle
from p0.pikapro.seat import Seat


class ChannelBattle:
    """Drive the WebSocket adapter from log lines, without reading engine views."""

    def __init__(
        self, teams: Sequence[str], seed: int | bytes, *, players: Sequence[str] | None = None
    ):
        self.engine = pikapro.Battle(
            FORMAT.battle_format, teams, seed=seed, players=players, log=True
        )
        self._rooms = []
        self._channels = []
        sheets = self.engine.open_team_sheets()
        for side, name in enumerate(self.engine.players):
            room = BattleRoom(f"battle-{FORMAT.battle_format}-1", name)
            room.team = teams[side]
            self._rooms.append(room)
            self._channels.append(LiveBattle(room))
            self._feed(side, [*self.engine.log(side), *sheets])
        self._cursor = self.engine.event_count

    def _feed(self, side: int, lines: list[str]):
        room = self._rooms[side]
        if not self.engine.over:
            lines.append("|request|" + self.engine.request_json(side))
        user_id = to_id(room.username)
        for line in lines:
            room.observe(line, user_id)
        self._channels[side].feed(room, lines)

    def acting_sides(self) -> tuple[int, ...]:
        if self.engine.over:
            return ()
        return tuple(side for side in (0, 1) if self.engine.request_kind(side) != "wait")

    def view(self, side: int) -> Seat:
        if side not in (0, 1) or (not self.engine.over and side not in self.acting_sides()):
            raise ValueError(f"Seat {side} has no current decision")
        return self.observation_view(side)

    def observation_view(self, side: int) -> Seat:
        """The fixed-width collector also encodes waiting seats and terminal views."""
        seat = self._channels[side].seat
        assert seat is not None
        return seat

    def submit(self, side: int, actions: tuple[int, int]) -> pikapro.Choice:
        if side not in self.acting_sides():
            raise ValueError(f"Seat {side} has no pending choice")
        seat = self.observation_view(side)
        assert seat.request is not None
        choice = to_choice(seat, seat.request, actions)
        try:
            advanced = self.engine.submit(side, choice)
        except ValueError as exc:
            # A blind switch can reveal a trap. Retry only on a revised private
            # request. Invalid orders and engine discrepancies must stay visible.
            if not str(exc).startswith("[Unavailable choice]"):
                raise
            if orjson.loads(self.engine.request_json(side)) == seat.request:
                raise
            seat.consume()
            self._feed(side, [])
            raise RetryChoice(str(exc)) from exc
        # False means the engine accepted this choice and awaits the other seat.
        seat.consume()
        if advanced:
            for player in (0, 1):
                self._feed(player, self.engine.log(player, start=self._cursor))
            self._cursor = self.engine.event_count
        return choice

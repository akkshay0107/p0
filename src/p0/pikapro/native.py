"""Play one M-D game with Pikapro and p0-owned seat tracking."""

from collections.abc import Sequence

import orjson
import pikapro

from p0.format_config import FORMAT
from p0.pikapro.actions import RetryChoice, to_choice
from p0.pikapro.seat import Seat


class NativeBattle:
    """The host owns the engine. Each tracker receives only its player's inputs."""

    def __init__(
        self, teams: Sequence[str], seed: int | bytes, *, players: Sequence[str] | None = None
    ) -> None:
        self.engine = pikapro.Battle(
            FORMAT.battle_format, teams, seed=seed, players=players, log=True
        )
        sheets = self.engine.open_team_sheets()
        self._seats = [
            Seat(self.engine.view(s), orjson.loads(self.engine.request_json(s)), sheets[1 - s])
            for s in (0, 1)
        ]
        self._cursor = self.engine.event_count

    def acting_sides(self) -> tuple[int, ...]:
        if self.engine.over:
            return ()
        return tuple(s for s in (0, 1) if self.engine.request_kind(s) != "wait")

    def observation_view(self, side: int) -> Seat:
        if side not in (0, 1):
            raise ValueError(f"Unknown seat {side}")
        return self._seats[side]

    def view(self, side: int) -> Seat:
        if not self.engine.over and side not in self.acting_sides():
            raise ValueError(f"Seat {side} has no current decision")
        return self.observation_view(side)

    def submit(self, side: int, actions: tuple[int, int]) -> pikapro.Choice:
        if side not in self.acting_sides():
            raise ValueError(f"Seat {side} has no pending choice")
        seat = self._seats[side]
        request = seat.request
        if request is None:
            raise ValueError("Cannot choose after game end")
        choice = to_choice(seat, request, actions)
        try:
            advanced = self.engine.submit(side, choice)
        except ValueError as exc:
            if not str(exc).startswith("[Unavailable choice]"):
                raise
            revised = orjson.loads(self.engine.request_json(side))
            if revised == request:
                raise
            # A rejected switch can reveal a trap without advancing the game.
            # Reuse the visible event interval and leave the other seat alone.
            seat.consume()
            seat.refresh(self.engine.view(side), revised, [])
            raise RetryChoice(str(exc)) from exc

        seat.consume()
        if advanced:
            for s, tracker in enumerate(self._seats):
                pending = None if self.engine.over else orjson.loads(self.engine.request_json(s))
                tracker.refresh(
                    self.engine.view(s), pending, self.engine.log(s, start=self._cursor)
                )
            self._cursor = self.engine.event_count
        return choice

"""Synchronous PPO steps over two private Pikapro Showdown connections."""

import asyncio
import random
import uuid

import numpy as np
from pikapro.showdown import BattleHandler, BattleRoom, ServerConfig, ShowdownClient

from p0.battle.legality import action_mask
from p0.format_config import DECISION_STEP_LIMIT, FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.structured_observation import StructuredObservation
from p0.pikapro.actions import to_choice
from p0.pikapro.live import LiveBattle
from p0.pikapro.seat import Seat
from p0.runtime.showdown import local_websocket_url
from p0.teams.corpus import TeamCorpus

REQUEST_TIMEOUT = 60.0


class _Player(BattleHandler):
    """Hold a requested choice until the collector has scored this seat."""

    def __init__(self, username: str, server: ServerConfig, changed: asyncio.Event):
        self.username = username
        self.client = ShowdownClient(
            username,
            server=server,
            handler=self,
            reconnect=False,
            open_team_sheets=True,
            ping_interval=None,
        )
        self.changed = changed
        self.choice: asyncio.Future[str | None] | None = None
        self.waiting = False

    def open(self, room: BattleRoom) -> None:
        self.room = room
        self.game = LiveBattle(room)

    @property
    def seat(self) -> Seat:
        if self.game.seat is None:
            raise RuntimeError("Missing Showdown team preview")
        return self.game.seat

    def feed(self, room: BattleRoom, lines: list[str]) -> bool:
        previous = self.game.seat.request if self.game.seat else None
        ready = self.game.feed(room, lines)
        if room.request is not previous and room.request and room.request.get("wait"):
            self.waiting = True
            self.changed.set()
        if room.fallbacks or room.stale:
            raise RuntimeError("Showdown substituted or discarded a policy choice")
        return ready

    async def choose(self, rooms: list[BattleRoom]) -> list[str | None]:
        if len(rooms) != 1 or rooms[0] is not self.room or self.choice is not None:
            raise RuntimeError("Expected one pending decision for the current Showdown game")
        self.choice = asyncio.get_running_loop().create_future()
        self.changed.set()
        return [await self.choice]

    def submit(self, actions: dict[str, np.ndarray]) -> None:
        self.waiting = False
        if self.choice is None:
            return
        seat = self.seat
        request = seat.request
        if request is None or request is not self.room.request:
            raise RuntimeError("Stale Showdown request")
        first, second = actions[self.username]
        order = to_choice(seat, request, (int(first), int(second)))
        seat.consume()
        self.choice.set_result(str(order))
        self.choice = None

    def close(self, room: BattleRoom) -> None:
        # A forfeit can race a final request for the room being discarded.
        self.release()

    def release(self) -> None:
        if self.choice is not None and not self.choice.done():
            self.choice.set_result(None)
        self.choice = None
        self.waiting = False


class SimEnv:
    """Play individual Showdown games, sampling teams once per p0 Bo3 series."""

    def __init__(
        self,
        *,
        agent_name: str,
        opponent_name: str,
        server_port: int,
        observation_builder: ObservationBuilder,
        agent_team_source: TeamCorpus,
        opponent_team_source: TeamCorpus,
        agent_seed: int = 0,
        opponent_seed: int = 1,
    ):
        self._builder = observation_builder
        self._agent_source = agent_team_source
        self._opponent_source = opponent_team_source
        self._agent_rng = random.Random(agent_seed)
        self._opponent_rng = random.Random(opponent_seed)
        self._games = 0
        self.series_scores = [0, 0]
        self.series_id = ""
        # ThreadVecEnv serializes calls per environment but may change workers.
        # Run the clients only during those calls, never while PPO reads their seats.
        self._runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)
        self._changed = asyncio.Event()
        server = ServerConfig(local_websocket_url(server_port))
        self.agent1 = _Player(agent_name, server, self._changed)
        self.agent2 = _Player(opponent_name, server, self._changed)
        self._players = (self.agent1, self.agent2)
        self._game: asyncio.Task[int | None] | None = None

    @property
    def series_complete(self) -> bool:
        return max(self.series_scores) >= 2 or self._games >= 3

    @property
    def agent1_to_move(self) -> bool:
        return self.agent1.choice is not None

    @property
    def agent2_to_move(self) -> bool:
        return self.agent2.choice is not None

    @property
    def retrying(self) -> tuple[bool, bool]:
        return (
            self.agent1_to_move and self.agent1.seat.retry,
            self.agent2_to_move and self.agent2.seat.retry,
        )

    def set_observation_targets(
        self, first: StructuredObservation, second: StructuredObservation
    ) -> None:
        self._builder.validate_output(first)
        self._builder.validate_output(second)
        self._targets = (first, second)

    async def _play(self) -> int | None:
        """Return the winning seat index or None for a tie."""
        first, second = self._players
        results = await asyncio.gather(
            first.client.challenge(second.username, FORMAT.battle_format, self._teams[0]),
            second.client.accept_challenges(
                first.username, team=self._teams[1], format=FORMAT.battle_format
            ),
        )
        for player, (result,) in zip(self._players, results, strict=True):
            player.client.results.clear()
            if not result.finished or result.fallbacks or result.stale or result.reason:
                raise RuntimeError(f"Showdown game failed: {result}")

        outcomes = tuple(result.won for (result,) in results)
        if outcomes not in ((True, False), (False, True), (None, None)):
            raise RuntimeError(f"Conflicting Showdown results: {outcomes}")
        return outcomes.index(True) if True in outcomes else None

    async def _advance(self, actions: dict[str, np.ndarray] | None) -> bool:
        async with asyncio.timeout(REQUEST_TIMEOUT):
            if actions is None:
                if self._game is None:
                    await asyncio.gather(*(p.client.connect() for p in self._players))
                elif not self._game.done():
                    # A capped game has already supplied its bootstrap observations.
                    for player in self._players:
                        player.release()
                    if not self.agent1.client.send_room(self.agent1.room.id, "/forfeit"):
                        raise RuntimeError("Lost Showdown connection while retiring capped game")
                    await self._game
                self._game = asyncio.create_task(self._play())
                self._game.add_done_callback(lambda _: self._changed.set())
            else:
                for player in self._players:
                    player.submit(actions)
            assert self._game is not None
            while True:
                await self._changed.wait()
                self._changed.clear()
                if self._game.done():
                    return True
                # An unavailable choice revises only its own request. The accepted
                # opponent order stays in flight until the game advances.
                if any(self.retrying) or all(
                    p.waiting or p.choice is not None for p in self._players
                ):
                    return False

    def _observe(self):
        observations = {}
        for player, target in zip(self._players, self._targets, strict=True):
            seat = player.seat
            self._builder.build_into(seat, target)
            observations[player.username] = {
                "action_mask": action_mask(seat.decision).astype(np.int64)
            }
        return observations

    def reset(self, seed: int | None = None):
        if seed is not None:
            self._agent_rng.seed(seed)
            self._opponent_rng.seed(seed + 1)
        if not self._games or self.series_complete:
            self.series_scores = [0, 0]
            self._games = 0
            self.series_id = str(uuid.uuid4())
            self._teams = (
                self._agent_source.sample(self._agent_rng),
                self._opponent_source.sample(self._opponent_rng),
            )
        self._games += 1
        self._steps = 0
        if self._runner.run(self._advance(None)):
            assert self._game is not None
            self._game.result()
            raise RuntimeError("Showdown ended before team preview")
        return self._observe(), {}

    def step(self, actions: dict[str, np.ndarray]):
        if self._game is None or self._game.done() or self._steps >= DECISION_STEP_LIMIT:
            raise RuntimeError("Reset Showdown before stepping a new game")
        finished = self._runner.run(self._advance(actions))
        self._steps += 1
        capped = self._steps >= DECISION_STEP_LIMIT and not finished
        rewards = {p.username: 0.0 for p in self._players}
        if finished and (winner := self._game.result()) is not None:
            self.series_scores[winner] += 1
            rewards[self._players[winner].username] = 1.0
            rewards[self._players[1 - winner].username] = -1.0
        return (
            self._observe(),
            rewards,
            dict.fromkeys(rewards, finished),
            dict.fromkeys(rewards, capped),
            {},
        )

    async def _shutdown(self) -> None:
        for player in self._players:
            player.release()
        await asyncio.gather(*(p.client.close() for p in self._players))
        if self._game is not None:
            self._game.cancel()
            await asyncio.gather(self._game, return_exceptions=True)

    def close(self) -> None:
        try:
            self._runner.run(self._shutdown())
        finally:
            self._runner.close()

"""Authenticated Showdown play with disposable credentials on loopback."""

import asyncio
import logging
import random

import pytest
from pikapro.showdown import LoginError, SessionHandler, ShowdownClient

from p0.model.architecture_contract import SERIES_TOKENS_PER_GAME
from p0.pikapro.client import PasswordClient, play_series
from p0.rl_player import RLPlayer
from tests.team_fixtures import default_test_corpus

pytestmark = [pytest.mark.heavy, pytest.mark.integration, pytest.mark.asyncio]
PASSWORD = "test & password"


@pytest.mark.parametrize(
    ("name", "password", "message"),
    [
        ("wrong", "incorrect", "rejected authentication"),
        ("stale", PASSWORD, "stale"),
        ("mismatch", PASSWORD, "doesn't match"),
        ("invalid", PASSWORD, "invalid"),
        ("timeout", PASSWORD, "not logged in|login timeout"),
    ],
)
async def test_login_rejected(secure_server: tuple[str, str], name, password, message):
    client = PasswordClient(name, password, *secure_server, SessionHandler())
    if name == "timeout":
        client.login_timeout = 0.5
    with pytest.raises(LoginError, match=message):
        async with client:
            pytest.fail("Login unexpectedly succeeded")
    assert not client.connected


class _TracingPlayer(RLPlayer):
    """Record both histories; one seat also drives an invalid order and a split."""

    client: ShowdownClient

    def __init__(self, policy, drive):
        super().__init__(policy)
        self.drive = drive
        self.previews = []
        self.turns = []

    async def choose(self, rooms) -> list[str | None]:
        (room,) = rooms
        memory = self.memory_inputs(room)
        assert room.request is not None
        if room.request.get("teamPreview"):
            self.previews.append(
                (
                    room.id,
                    room.ots_open,
                    int(memory.history_mask.sum()),
                    int(memory.series_mask.sum()),
                )
            )
        choices = await super().choose(rooms)
        if room.turn:
            self.turns.append(
                (room.game, room.rqid, int(self.memory_inputs(room).history_mask.sum()))
            )
            if self.drive and len(self.turns) == 1:
                return ["move 99, move 99"]
            if self.drive and room.turn == 2 and room.game in (1, 2):
                winner = "LoginA" if room.game == 1 else "LoginB"
                await self.client.send(f"/forcewin {winner}", room.id)
                return [None]
        return choices


async def test_authenticated_series_and_fresh_login(
    secure_server: tuple[str, str], model_policy, caplog
):
    caplog.set_level(logging.DEBUG)
    a, b = (_TracingPlayer(model_policy, drive) for drive in (True, False))
    first = a.client = PasswordClient("LoginA", PASSWORD, *secure_server, a)
    second = b.client = PasswordClient("LoginB", PASSWORD, *secure_server, b)
    source = default_test_corpus()
    async with first:
        token = first._token
        assert first.connected and token
    async with first, second, asyncio.timeout(120):
        assert first.connected and second.connected
        assert token != first._token
        (_, left), (_, right) = await asyncio.gather(
            play_series(first, second.user_id, source, random.Random(17), challenge=True),
            play_series(second, first.user_id, source, random.Random(17)),
        )
        assert left.finished and right.finished and left.room == right.room
        assert left.winner == right.winner
        assert left.winner == left.games[2].winner
        assert left.invalid == 1 and right.invalid == 0
        assert left.fallbacks == right.fallbacks == 0
        assert [g.winner for g in left.games[:2]] == ["LoginA", "LoginB"]
        assert [g.room for g in left.games] == [g.room for g in right.games]
        for player, result in ((a, left), (b, right)):
            assert len(result.games) == 3
            assert all(g.finished and g.series == result.room for g in result.games)
            assert player.previews == [
                (g.room, True, 0, i * SERIES_TOKENS_PER_GAME) for i, g in enumerate(result.games)
            ]
            assert not player._battle_histories
        assert a.turns[0] == a.turns[1]
        assert a.turns[0][1] is not None and a.turns[0][2] == 2
    assert not first.connected and not second.connected
    for secret in (PASSWORD, token, first._token, second._token):
        assert secret and secret not in caplog.text
    assert "/trn " in caplog.text and "test+%26+password" not in caplog.text

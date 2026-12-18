"""Exercise both ends of the client lifecycle on a real server."""

import asyncio
import random

import pytest
from pikapro.showdown import ServerConfig, SessionHandler, ShowdownClient

from p0.format_config import FORMAT
from p0.pikapro.client import play_series
from p0.rl_player import RLPlayer
from tests.team_fixtures import default_test_corpus


@pytest.mark.heavy
@pytest.mark.integration
@pytest.mark.asyncio
async def test_local_rl_player_completes_bo3_against_random(showdown_server, model_policy):
    """Forfeit parent sets, rematch, and complete a Bo3 with clean memory and teams."""
    source = default_test_corpus()
    rng, expected_rng = random.Random(17), random.Random(17)
    server = ServerConfig(showdown_server.websocket_url)
    player = RLPlayer(model_policy)
    first = ShowdownClient("StressBo3RL", server=server, handler=player)
    second = ShowdownClient("StressBo3Random", server=server, handler=SessionHandler())
    opponent_team = source.sample(random.Random(19))
    async with first, second:
        for series_count in (1, 2, 3):
            expected_team = source.sample(expected_rng)
            async with asyncio.timeout(30 if series_count < 3 else 120):
                challenge = asyncio.gather(
                    play_series(first, second.user_id, source, rng, challenge=True),
                    second.accept_challenges(
                        first.user_id, team=opponent_team, format=FORMAT.bo3_format
                    ),
                )
                if series_count < 3:
                    while True:
                        room = next(iter(first.rooms.values()), None)
                        if (
                            room
                            and room.series
                            and room.state
                            and player.memory_inputs(room).history_mask.any()
                        ):
                            break
                        await asyncio.sleep(0.01)
                    assert room.team == expected_team
                    assert not player.memory_inputs(room).series_mask.any()
                    await second.send("/forfeit", room.series.id)
                (team, a), (b,) = await challenge
                assert team == expected_team
                assert a.room == b.room and a.finished and b.finished
                assert a.winner == b.winner
                assert len(first.series_results) == len(second.series_results) == series_count
                assert rng.getstate() == expected_rng.getstate()
                assert not first.rooms and not second.rooms
                assert not player._battle_histories
                if series_count < 3:
                    assert a.won and not b.won
                else:
                    assert 2 <= len(a.games) == len(b.games) <= 3
                    assert all(g.finished for g in a.games + b.games)
                    assert not a.fallbacks and not b.fallbacks
    assert not first.connected and not second.connected

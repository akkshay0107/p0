"""Drive recorded decisions through the same buffers and resets that PPO uses."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from p0.training.vector_env import ThreadVecEnv
from tests.migration.conftest import Game, capture_game
from tests.migration.helpers import GOTHITELLE, environment

pytestmark = pytest.mark.migration


def test_recorded_rollout(game: Game, monkeypatch, battle_type):
    # Substitute only the simulator seed. The environment samples the teams.
    monkeypatch.setattr(
        "p0.pikapro.env.NativeBattle", lambda teams, seed: battle_type(teams, game.seed)
    )
    env = environment(game.teams)
    vec = ThreadVecEnv([env])
    try:
        first, second, infos = vec.reset()
        series = env.series_id
        i = 0
        while True:
            acting = infos[0]["to_move"]
            assert isinstance(acting, tuple)
            sides = [s for s, ready in enumerate(acting) if ready]
            expected = game.decisions[i : i + len(sides)]
            assert sides and sorted(d.side for d in expected) == sides
            orders = {}
            for d in expected:
                obs = (vec.obs1_buffers, vec.obs2_buffers)[d.side][0]
                for actual, reference in zip(obs.tensors(), d.observation.tensors(), strict=True):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                np.testing.assert_array_equal((first, second)[d.side][0], d.mask)
                orders[f"p{d.side + 1}"] = np.array(d.actions)
            first, second, r1, r2, status, infos, finished = vec.step([orders])
            i += len(sides)
            assert infos[0]["retry"] == (False, False)
            if i == len(game.decisions):
                break
            assert status[0] == r1[0] == r2[0] == 0
            assert finished == [None]
        final = finished[0]
        assert final is not None and final.series_id == env.series_id == series
        assert status[0] == 1 and not final.series_complete
        assert r1[0] == -r2[0] == 1 - 2 * game.winner
        assert not final.observation1.unsqueeze(0).is_teampreview().item()
        assert vec.obs1_buffers.is_teampreview().item()
    finally:
        vec.shutdown()


@pytest.mark.usefixtures("env_tracker")
@pytest.mark.parametrize("game", [0], indirect=True)
def test_two_environments_retry_independently(game: Game):
    trapped = [game.teams[0], GOTHITELLE + "]" + game.teams[1].split("]", 1)[1]]
    envs = [environment(trapped), environment(game.teams, 2)]
    vec = ThreadVecEnv(envs)
    try:
        vec.reset()
        preview = {"p1": np.array([1, 15]), "p2": np.array([1, 15])}
        vec.step([preview, preview])
        rejected = {"p1": np.array([19, 3]), "p2": np.array([9, 20])}
        regular = {"p1": np.array([19, 24]), "p2": np.array([11, 14])}
        *_, infos, _ = vec.step([rejected, regular])
        assert infos[0]["retry"] == (True, False)
        assert infos[0]["to_move"] == (True, False)
        assert infos[1]["retry"] == (False, False)
        assert infos[1]["to_move"] == (True, True)
        *_, infos, _ = vec.step([{"p1": regular["p1"]}, regular])
        assert infos[0]["retry"] == (False, False)
        assert [env.battle.engine.turn for env in envs] == [2, 3]
    finally:
        vec.shutdown()


@pytest.mark.usefixtures("env_tracker")
@pytest.mark.parametrize("game", [0], indirect=True)
def test_step_cap_preserves_final_view_and_finishes_series_after_three_games(
    game: Game, monkeypatch
):
    monkeypatch.setattr("p0.pikapro.env.DECISION_STEP_LIMIT", 1)
    env = environment(game.teams)
    vec = ThreadVecEnv([env])
    try:
        vec.reset()
        original = env.series_id
        preview = {"p1": np.array([1, 15]), "p2": np.array([1, 15])}
        for i in range(3):
            _, _, r1, r2, status, _, finished = vec.step([preview])
            assert r1[0] == r2[0] == 0 and status[0] == 2
            final = finished[0]
            assert final is not None and final.series_id == original
            assert final.series_complete == (i == 2)
            assert (env.series_id != original) == (i == 2)
            assert not final.observation2.unsqueeze(0).is_teampreview().item()
            assert vec.obs2_buffers.is_teampreview().item()
    finally:
        vec.shutdown()


def test_reset_during_another_games_forced_replacement(showdown_streams, monkeypatch, battle_type):
    # At step 20 the fourth game ends as the first requests a one-sided switch.
    games = [capture_game(i, showdown_streams[i]) for i in (0, 3)]
    envs = [environment(game.teams) for game in games]
    seeds = {tuple(g.teams): g.seed for g in games}
    monkeypatch.setattr(
        "p0.pikapro.env.NativeBattle", lambda teams, seed: battle_type(teams, seeds[teams])
    )
    vec = ThreadVecEnv(envs)
    try:
        vec.reset()
        records = [iter(g.decisions) for g in games]
        for _ in range(20):
            actions = []
            for env, record in zip(envs, records, strict=True):
                decisions = [next(record) for _ in env.battle.acting_sides()]
                actions.append({f"p{d.side + 1}": np.array(d.actions) for d in decisions})
            vec.step(actions)
        infos, finished = vec.last_infos, vec.last_finished
        assert infos is not None and finished is not None
        assert finished[0] is None and finished[1] is not None
        assert infos[0]["to_move"] == (True, False)
        assert envs[0].battle.engine.request_kind(0) == "force_switch"
        assert infos[1]["to_move"] == (True, True)
        assert vec.obs1_buffers.is_teampreview().tolist() == [False, True]
        expected = next(records[0])
        assert expected.side == 0
        for observed, reference in zip(
            vec.obs1_buffers[0].tensors(), expected.observation.tensors(), strict=True
        ):
            torch.testing.assert_close(observed, reference, rtol=0, atol=0)
    finally:
        vec.shutdown()


@pytest.mark.usefixtures("env_tracker")
@pytest.mark.parametrize("game", [0], indirect=True)
def test_draw_counts_as_a_finished_game_without_awarding_a_win(game: Game, monkeypatch):
    # Simulate only the terminal outcome. This tests environment accounting,
    # independent of which mechanics produce a tie on the server.
    env = environment(game.teams)
    vec = ThreadVecEnv([env])
    try:
        vec.reset()
        series = env.series_id
        for i in range(3):
            battle = env.battle
            monkeypatch.setattr(battle, "engine", SimpleNamespace(over=True, winner=None))
            _, _, r1, r2, status, _, finished = vec.step([{}])
            assert status[0] == 1 and r1[0] == r2[0] == 0
            assert finished[0] is not None and finished[0].series_complete == (i == 2)
            assert (env.series_id != series) == (i == 2)
    finally:
        vec.shutdown()

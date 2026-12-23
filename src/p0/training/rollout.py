"""Self-play rollout collection with history memory."""

from collections.abc import Callable
from typing import NamedTuple, cast

import numpy as np
import torch

from p0.format_config import FORMAT
from p0.model.policy import MemoryInputs, PolicyNet, PreparedDecision
from p0.model.structured_observation import StructuredObservation
from p0.model.token_store import SeriesTokenStore
from p0.training.config import PPOConfig
from p0.training.series_history import SeriesHistoryStore, pad_game_histories
from p0.training.trajectory import (
    CollectedTrajectory,
    PreparedTrajectory,
    TrajectoryStorage,
    prepare_trajectory_batches,
)
from p0.training.utils import OptimizationPrecision, select_optimization_precision
from p0.training.vector_env import FinishedGame, ThreadVecEnv

ACT_SIZE = FORMAT.action_size
MAX_TRAJECTORY_STEPS = 200
HISTORY_REFRESH_BATCH_SIZE = 64

__all__ = ["RolloutCollector"]


def _terminal_action_mask(raw_mask: np.ndarray, device: torch.device) -> torch.Tensor:
    """Return one validated two-slot mask saved before a vector-env reset."""
    mask = torch.as_tensor(raw_mask, device=device, dtype=torch.bool)
    if mask.shape != (2, ACT_SIZE):
        raise ValueError(
            f"Expected a terminal action mask of shape (2, {ACT_SIZE}), got {tuple(mask.shape)}"
        )
    return mask


def _joint_request(info: dict[str, object]) -> bool:
    return info["to_move"] == (True, True) and info["retry"] == (False, False)


class _SeatRollout(NamedTuple):
    trajectories: TrajectoryStorage
    series_tokens: SeriesTokenStore
    series_history: SeriesHistoryStore


class RolloutCollector:
    """Collects self-play rollouts and manages episode history."""

    def __init__(
        self,
        vector_env: ThreadVecEnv,
        policy: PolicyNet,
        config: PPOConfig,
        *,
        max_trajectory_steps: int = MAX_TRAJECTORY_STEPS,
    ) -> None:
        if vector_env.n_envs != config.n_envs:
            raise ValueError("Rollout environment count does not match training configuration")
        self.vector_env = vector_env
        self.policy = policy
        self.config = config
        self.precision = select_optimization_precision(config.enable_optim, policy.device)
        self.game_lengths: list[int] = []
        self.fragments: list[CollectedTrajectory] = []
        self._seats = tuple(
            _SeatRollout(
                TrajectoryStorage.allocate(
                    config.n_envs,
                    max_trajectory_steps,
                    policy.d_model,
                    policy.device,
                ),
                SeriesTokenStore(policy.d_model),
                SeriesHistoryStore(policy.d_model),
            )
            for _ in range(2)
        )

    @torch.inference_mode()
    def refresh_memory(self) -> None:
        """Refresh active history and re-summarize saved prior-game local tokens."""
        infos = self.vector_env.last_infos
        if infos is None:
            raise RuntimeError("The vector environment must be reset before refreshing memory")

        policy = self.policy
        device = policy.device
        precision = self.precision
        positions = torch.arange(self._seats[0].trajectories.actions.size(1))
        # Completion archives the full prefix for the series, beyond the history window.
        for seat in self._seats:
            storage = seat.trajectories
            env_ids, steps = (positions < storage.step_counts[:, None]).nonzero(as_tuple=True)
            for start in range(0, env_ids.numel(), HISTORY_REFRESH_BATCH_SIZE):
                env_batch = env_ids[start : start + HISTORY_REFRESH_BATCH_SIZE]
                step_batch = steps[start : start + HISTORY_REFRESH_BATCH_SIZE]
                observations = storage.observations[env_batch, step_batch].to(device)
                masks = storage.action_masks[env_batch, step_batch].to(device)
                with precision.autocast_context(device):
                    tokens = policy.encode(observations, masks).local_history_token
                storage.history_tokens[env_batch.to(device), step_batch.to(device)] = tokens.to(
                    storage.history_tokens
                )

        series_ids = [str(info["series_id"]) for info in infos]
        games = [
            (seat.series_tokens, series_id, history)
            for seat in self._seats
            for series_id in series_ids
            for history in seat.series_history.snapshot(series_id)
        ]
        if not games:
            return
        histories, mask = pad_game_histories([history for _, _, history in games])
        with precision.autocast_context(device):
            summaries = policy.series(histories.to(device), mask.to(device))
        summaries = summaries.to(device="cpu", dtype=torch.float32)
        for seat in self._seats:
            seat.series_tokens.clear()
        for (store, series_id, _), summary in zip(games, summaries, strict=True):
            store.append(series_id, summary)

    @torch.no_grad()
    def collect_window(
        self, cancel_requested: Callable[[], bool] = lambda: False, *, finish_series: bool = False
    ) -> list[PreparedTrajectory]:
        """Play the same number of joint requests per worker, then value live games."""
        self.fragments.clear()
        self.game_lengths.clear()
        remaining = [self.config.rollout_steps] * self.vector_env.n_envs
        active = list(range(len(remaining)))
        while active:
            if cancel_requested():
                return []
            infos = self.vector_env.last_infos
            if infos is None:
                raise RuntimeError("Reset the vector environment before collection")
            for i in active:
                if _joint_request(infos[i]):
                    remaining[i] -= 1
            finished = self.step(active)
            pending = []
            for i, game in zip(active, finished, strict=True):
                # A one-sided replacement or retry belongs to the preceding round.
                boundary = _joint_request(infos[i])
                if finish_series:
                    boundary = game is not None and game.series_complete
                if remaining[i] > 0 or not boundary:
                    pending.append(i)
            active = pending

        live = self._seats[0].trajectories.step_counts.nonzero().flatten()
        if live.numel():
            prepared, _, series_ids = self._requests(live)
            with self.precision.autocast_context(self.policy.device):
                values = self.policy.critic(prepared.reduced.cls).float().cpu().chunk(2)
            for k, env_id in enumerate(live.tolist()):
                for seat, predictions in zip(self._seats, values, strict=True):
                    self.fragments.append(
                        seat.trajectories.complete(
                            env_id,
                            float(predictions[k]),
                            seat.series_history.snapshot(series_ids[k]),
                            window_cut=True,
                        )
                    )
        return prepare_trajectory_batches(
            self.fragments,
            self.policy.device,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )

    def _requests(self, ids: torch.Tensor) -> tuple[PreparedDecision, torch.Tensor, list[str]]:
        vec = self.vector_env
        device = self.policy.device
        if vec.last_infos is None or vec.last_masks1 is None or vec.last_masks2 is None:
            raise RuntimeError("Reset the vector environment before collection")
        series = [str(vec.last_infos[i]["series_id"]) for i in ids.tolist()]
        obs = StructuredObservation.cat([vec.obs1_buffers[ids], vec.obs2_buffers[ids]]).to(device)
        masks = torch.cat(
            [torch.from_numpy(m)[ids] for m in (vec.last_masks1, vec.last_masks2)]
        ).bool()
        memory = self._memory_inputs(ids, series, device)
        with self.precision.autocast_context(device):
            prepared = self.policy.prepare(self.policy.encode(obs, masks.to(device)), memory)
        return prepared, masks, series

    @torch.no_grad()
    def step(self, active: list[int]) -> list[FinishedGame | None]:
        """Advance one simulator request for each selected worker."""
        vec = self.vector_env
        ids = torch.tensor(active)
        prepared, masks, _ = self._requests(ids)
        infos = vec.last_infos
        assert infos is not None
        to_move = torch.tensor([cast(tuple[bool, bool], infos[i]["to_move"]) for i in active])
        with self.precision.autocast_context(self.policy.device):
            out = self.policy.act(prepared, masks.to(self.policy.device))

        actions = out.actions.cpu().chunk(2)
        log_probs = out.log_probs.float().cpu().chunk(2)
        values = out.value.float().cpu().chunk(2)
        tokens = out.history_token.chunk(2)
        observations = vec.obs1_buffers, vec.obs2_buffers
        for side, seat in enumerate(self._seats):
            acting = to_move[:, side]
            env_ids = ids[acting]
            seat.trajectories.record(
                env_ids,
                observations[side][env_ids],
                actions[side][acting],
                log_probs[side][acting],
                values[side][acting],
                masks.chunk(2)[side][acting],
                tokens[side][acting.to(tokens[side].device)],
            )
        orders = [
            {
                vec.envs[i].agent1.username: actions[0][k].numpy(),
                vec.envs[i].agent2.username: actions[1][k].numpy(),
            }
            for k, i in enumerate(active)
        ]
        _, _, r1, r2, status, results, finished = vec.step(orders, active)
        rejected = torch.tensor([cast(tuple[bool, bool], r["rejected"]) for r in results])
        if (rejected & ~to_move).any():
            raise RuntimeError("Simulator rejected a choice from a waiting seat")
        for side, (seat, rewards) in enumerate(zip(self._seats, (r1, r2), strict=True)):
            storage = seat.trajectories
            storage.step_counts[ids[rejected[:, side]]] -= 1
            # A result during a wait belongs to that player's last accepted choice.
            last = storage.step_counts[ids] - 1
            if (last < 0).any():
                raise RuntimeError("A player reached a game step without an accepted decision")
            storage.rewards[ids, last] = torch.from_numpy(rewards)
            storage.dones[ids, last] = torch.from_numpy((status == 1).astype(np.float32))
        for env_id, game in zip(active, finished, strict=True):
            if game is not None:
                self._finish_game(env_id, game, self.precision)
        return finished

    def _memory_inputs(
        self, env_ids: torch.Tensor, series_ids: list[str], device: torch.device
    ) -> MemoryInputs:
        """Stack both seats' series and battle-history memory, seat 1 rows first."""
        series_inputs = [seat.series_tokens.get_tokens(series_ids, device) for seat in self._seats]
        history_inputs = [
            seat.trajectories.history_inputs(env_ids, device, torch.float32) for seat in self._seats
        ]
        return MemoryInputs(
            series_tokens=torch.cat([value[0] for value in series_inputs]),
            series_mask=torch.cat([value[1] for value in series_inputs]),
            history_tokens=torch.cat([value[0] for value in history_inputs]),
            history_mask=torch.cat([value[1] for value in history_inputs]),
        )

    def _finish_game(
        self,
        env_id: int,
        game: FinishedGame,
        precision: OptimizationPrecision,
    ) -> None:
        """
        Complete both seat trajectories and retain context for the next game.

        Arguments:
            env_id: Environment index.
            game: The finished game, captured before the automatic reset.
            precision: Selected inference autocast precision.

        Returns:
            None.
        """
        policy = self.policy
        device = policy.device
        series_id = game.series_id
        done_status = game.done_status
        snapshots = tuple(seat.series_history.snapshot(series_id) for seat in self._seats)
        terminal_obs = StructuredObservation.cat(
            [
                observation.unsqueeze(0).to(device)
                for observation in (game.observation1, game.observation2)
            ]
        )
        terminal_mask = torch.stack(
            tuple(
                _terminal_action_mask(mask, device)
                for mask in (game.action_mask1, game.action_mask2)
            )
        )
        with precision.autocast_context(device):
            terminal_encoded = policy.encode(terminal_obs, terminal_mask)

        bootstrap_values = (0.0, 0.0)
        if done_status == 2:
            memory = self._memory_inputs(
                torch.tensor([env_id], dtype=torch.long), [series_id], device
            )
            with precision.autocast_context(device):
                prepared = policy.prepare(terminal_encoded, memory)
                values = policy.critic(prepared.reduced.cls)
            bootstrap_values = float(values[0].item()), float(values[1].item())

        histories = tuple(seat.trajectories.full_history(env_id) for seat in self._seats)
        if any(history is None for history in histories):
            raise RuntimeError("A completed game has no policy history")
        complete_histories = cast(tuple[torch.Tensor, ...], histories)
        if done_status == 1:
            # The final exchange arrives after the last decision; its board summary
            # joins the series history but is never a trajectory row.
            complete_histories = tuple(
                torch.cat((history, final.to(history).view(1, 1, -1)), dim=1)
                for history, final in zip(
                    complete_histories, terminal_encoded.local_history_token, strict=True
                )
            )

        if game.series_complete:
            for seat in self._seats:
                seat.series_tokens.drop(series_id)
                seat.series_history.drop(series_id)
        else:
            # Seats record different decision counts, so pad to a shared length.
            summary_tokens = policy.series(
                *pad_game_histories([history[0] for history in complete_histories])
            )
            for seat, history, summary in zip(
                self._seats, complete_histories, summary_tokens, strict=True
            ):
                seat.series_history.append(
                    series_id,
                    seat.series_history.next_game_number(series_id),
                    history[0],
                    is_series_end=False,
                )
                seat.series_tokens.append(series_id, summary)

        for seat, bootstrap, snapshot, ready in zip(
            self._seats, bootstrap_values, snapshots, game.to_move, strict=True
        ):
            self.game_lengths.append(int(seat.trajectories.step_counts[env_id]))
            self.fragments.append(
                seat.trajectories.complete(
                    env_id, bootstrap if done_status == 1 or ready else None, snapshot
                )
            )

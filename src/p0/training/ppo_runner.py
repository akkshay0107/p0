"""Application composition for PPO training."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch.optim as optim
from torch.amp import GradScaler

from p0.format_config import FORMAT
from p0.model.config import ModelConfig
from p0.model.factory import build_policy, compile_policy
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.paths import DEFAULT_PATHS
from p0.pikapro.env import PikaproEnv
from p0.teams.corpus import load_team_corpus
from p0.training.checkpoint import (
    DEFAULT_CHECKPOINT_STORE,
    CheckpointStore,
)
from p0.training.config import PPOConfig
from p0.training.files import training_run
from p0.training.magnet import Magnet
from p0.training.rollout import RolloutCollector
from p0.training.trainer import PPOTrainer
from p0.training.utils import (
    PPOScheduler,
    adamw_param_groups,
    default_device,
    seed_everything,
    select_optimization_precision,
)
from p0.training.vector_env import ThreadVecEnv

if TYPE_CHECKING:
    from p0.runtime.env import SimEnv

LOGGER = logging.getLogger(__name__)
PPO_WEIGHT_DECAY = 1e-4
ADAM_EPSILON = 1e-6


def _close_environments(envs: list[SimEnv | PikaproEnv]) -> None:
    """Close environments if setup failed before the vector took ownership."""
    for env in envs:
        try:
            env.close()
        except Exception:
            LOGGER.exception("Failed to close a simulation environment cleanly")


def _require_same_experiment(config: PPOConfig, path: Path, saved: Mapping[str, Any]) -> None:
    """Reject a resume that would change the simulator or team pools midway through a run."""
    for name in ("backend", "reduced_teams"):
        current = getattr(config, name)
        if saved.get(name) != current:
            raise ValueError(
                f"Checkpoint {path} was trained with ppo.{name}={saved.get(name)!r}, but the "
                f"config sets {current!r}. Restore the setting, or start a new run with "
                "ppo.initial_policy_checkpoint"
            )


def run_training(
    config: PPOConfig,
    *,
    resume: bool = False,
    policy_store: CheckpointStore = DEFAULT_CHECKPOINT_STORE,
    cancel_requested: Callable[[], bool] = lambda: False,
    teams_root: Path = DEFAULT_PATHS.teams_root,
) -> None:
    """
    Set up self-play environments and run PPO training.

    Arguments:
        config: Validated PPO training configuration.
        resume: Continue the checkpoint in config.output_dir. The initial policy is then unused.
        policy_store: Checkpoint persistence implementation.
        cancel_requested: Callback polled for cooperative cancellation.
        teams_root: Directory holding the built "all" and "reduced" team pools.

    Returns:
        None.
    """
    opponent_source = load_team_corpus(teams_root / "all", FORMAT.bo3_format)
    agent_source = (
        load_team_corpus(teams_root / "reduced", FORMAT.bo3_format)
        if config.reduced_teams
        else opponent_source
    )
    with training_run(
        policy_store,
        config.checkpoint_path,
        config.output_dir,
        trainer_kind="ppo",
        initial_policy=config.initial_policy_checkpoint,
        resume=resume,
    ) as files:
        if resume and files.source is not None:
            _require_same_experiment(
                config, files.source.path, policy_store.load_metadata(files.source)
            )
        seed_everything(config.seed)
        resources = default_runtime_resources()
        device = default_device()
        policy = (
            policy_store.load_policy(files.source, device, gamma=config.gamma)
            if files.source is not None
            else build_policy(ModelConfig.baseline(), resources).to(device)
        )
        optimizer = optim.AdamW(
            adamw_param_groups(policy, weight_decay=PPO_WEIGHT_DECAY),
            lr=config.lr,
            eps=ADAM_EPSILON,
        )
        precision = select_optimization_precision(config.enable_optim, device)
        scaler = GradScaler(device.type, enabled=precision.grad_scaler)
        magnet = Magnet(policy)
        scheduler = PPOScheduler(config)
        start = 0
        if resume and files.source is not None:
            start = policy_store.load_training(
                files.source,
                policy,
                trainer_kind="ppo",
                optimizer=optimizer,
                scaler=scaler,
                magnet=magnet,
            )
        policy = compile_policy(policy, enable=config.enable_optim and device.type == "cuda")

        files.start(start)
        if start >= config.num_episodes:
            return
        with ExitStack() as stack:
            envs: list[SimEnv | PikaproEnv] = []
            vector_env = None
            try:
                if config.backend == "pikapro":
                    for index in range(config.n_envs):
                        envs.append(
                            PikaproEnv(
                                agent_team_source=agent_source,
                                opponent_team_source=opponent_source,
                                observation_builder=ObservationBuilder(resources),
                                seed=config.seed + index * 2,
                            )
                        )
                else:
                    from p0.runtime.env import SimEnv
                    from p0.runtime.showdown import start_showdown_servers

                    servers = stack.enter_context(
                        start_showdown_servers(config.n_envs, log_dir=files.metrics_dir / "logs")
                    )
                    for index, server in enumerate(servers):
                        envs.append(
                            SimEnv(
                                agent_name=f"TrainAgent_{index}",
                                opponent_name=f"BestAgent_{index}",
                                server_port=server.port,
                                agent_team_source=agent_source,
                                opponent_team_source=opponent_source,
                                observation_builder=ObservationBuilder(resources=resources),
                                agent_seed=config.seed + index * 2,
                                opponent_seed=config.seed + index * 2 + 1,
                            )
                        )
                vector_env = ThreadVecEnv(envs)
                collector = RolloutCollector(
                    vector_env,
                    policy,
                    config,
                )
                trainer = PPOTrainer(
                    policy=policy,
                    files=files,
                    collector=collector,
                    optimizer=optimizer,
                    scaler=scaler,
                    magnet=magnet,
                    scheduler=scheduler,
                    training_config=config,
                    cancel_requested=cancel_requested,
                )
                trainer.run(start)
            finally:
                if vector_env is not None:
                    vector_env.shutdown()
                else:
                    _close_environments(envs)

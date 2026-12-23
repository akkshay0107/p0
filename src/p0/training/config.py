"""Typed, immutable application configuration loaded from YAML."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from p0.paths import DEFAULT_PATHS

LOGGER = logging.getLogger(__name__)


def _positive_ints(obj: object, *names: str) -> None:
    for name in names:
        val = getattr(obj, name)
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise ValueError(f"{type(obj).__name__}.{name} must be a positive integer")


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _positive(obj: object, *names: str) -> None:
    for name in names:
        val = getattr(obj, name)
        if not _is_finite_number(val) or val <= 0:
            raise ValueError(f"{type(obj).__name__}.{name} must be greater than zero")


def _non_negative(obj: object, *names: str) -> None:
    for name in names:
        val = getattr(obj, name)
        if not _is_finite_number(val) or val < 0:
            raise ValueError(f"{type(obj).__name__}.{name} must not be negative")


def _unit_interval(obj: object, *names: str) -> None:
    for name in names:
        val = getattr(obj, name)
        if not _is_finite_number(val) or not 0 <= val <= 1:
            raise ValueError(f"{type(obj).__name__}.{name} must be between 0 and 1")


# PPO continues training the value head that BC fitted, so both must discount alike.
GAMMA = 0.99

# Simulators that can host PPO self-play. Pikapro is experimental.
PPO_BACKENDS = ("showdown", "pikapro")

# Settings config.yaml may contain. Every other field below keeps its default in code.
SHARED_YAML_FIELDS = frozenset({"seed", "enable_optim"})
PPO_YAML_FIELDS = frozenset(
    {
        "output_dir",
        "backend",
        "reduced_teams",
        "initial_policy_checkpoint",
        "num_updates",
        "n_envs",
        "rollout_steps",
        "lr",
        "entropy_coef",
        "magnet_alpha",
    }
)
BC_YAML_FIELDS = frozenset(
    {
        "dataset_dir",
        "output_dir",
        "epochs",
        "batch_decisions",
        "lr",
        "num_workers",
    }
)
BOT_YAML_FIELDS = frozenset({"username", "websocket_url", "authentication_url"})


@dataclass(frozen=True, slots=True)
class PPOConfig:
    """Every value PPO training reads; config.yaml sets the PPO_YAML_FIELDS subset."""

    output_dir: Path = Path("artifacts/runs/ppo")
    backend: str = "showdown"
    reduced_teams: bool = False
    initial_policy_checkpoint: Path | None = None
    num_updates: int = 2000
    n_envs: int = 8
    rollout_steps: int = 320
    # Fragments per running KL check. Every optimizer step still uses the whole window.
    batch_size: int = 128
    minibatch_size: int = 32
    gamma: float = GAMMA
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    magnet_alpha: float = 0.03
    magnet_refresh_interval: int = 20
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.01
    ppo_epochs: int = 10
    enable_optim: bool = True
    seed: int = 0
    ramp_up_phase: float = 0.1

    @property
    def checkpoint_path(self) -> Path:
        """Return the training checkpoint written inside the output directory."""
        return self.output_dir / "ppo_checkpoint.pt"

    def __post_init__(self) -> None:
        if self.backend not in PPO_BACKENDS:
            raise ValueError(f"ppo.backend must be one of {', '.join(PPO_BACKENDS)}")
        if not isinstance(self.reduced_teams, bool):
            raise ValueError("ppo.reduced_teams must be true or false")

        _positive_ints(
            self,
            "num_updates",
            "n_envs",
            "rollout_steps",
            "batch_size",
            "minibatch_size",
            "ppo_epochs",
            "magnet_refresh_interval",
        )
        _unit_interval(self, "gamma", "gae_lambda", "ramp_up_phase")
        if self.gamma >= 1.0:
            raise ValueError("gamma must be less than 1")

        _non_negative(
            self,
            "clip_range",
            "value_coef",
            "magnet_alpha",
            "entropy_coef",
            "target_kl",
        )
        _positive(self, "lr", "max_grad_norm")

        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not 0.0 < self.ramp_up_phase < 1.0:
            raise ValueError("PPOConfig.ramp_up_phase must be strictly between 0 and 1")

        ramp_end = int(self.ramp_up_phase * self.num_updates)
        if not 0 < ramp_end < self.num_updates - 1:
            raise ValueError(
                f"ppo.num_updates={self.num_updates} is too short for the learning-rate "
                f"warmup, which takes {self.ramp_up_phase:.0%} of the run"
            )


@dataclass(frozen=True, slots=True)
class BotConfig:
    username: str = "Bot"
    websocket_url: str | None = None
    authentication_url: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.username, str) or not self.username.strip():
            raise ValueError("bot.username must be a non-empty name")
        if (self.websocket_url is None) != (self.authentication_url is None):
            raise ValueError(
                "bot.websocket_url and bot.authentication_url must be configured together"
            )
        for name, url in (
            ("websocket_url", self.websocket_url),
            ("authentication_url", self.authentication_url),
        ):
            if url is not None and not url.strip():
                raise ValueError(f"bot.{name} must not be empty")


@dataclass(frozen=True, slots=True)
class BCConfig:
    """Every value BC training reads; config.yaml sets the BC_YAML_FIELDS subset."""

    dataset_dir: Path = Path("artifacts/datasets")
    output_dir: Path = Path("artifacts/checkpoints/bc")
    epochs: int = 1
    batch_decisions: int = 256
    max_chunk_size: int = 1024
    lr: float = 3e-4
    gamma: float = GAMMA
    value_coef: float = 0.5
    num_workers: int = 0
    prefetch_factor: int = 2
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 0
    enable_optim: bool = True

    def __post_init__(self) -> None:
        _positive_ints(self, "batch_decisions", "max_chunk_size", "epochs")
        if self.num_workers < 0:
            raise ValueError("bc.num_workers must be non-negative")
        if self.prefetch_factor <= 0:
            raise ValueError("BCConfig.prefetch_factor must be positive")

        _positive(self, "lr", "max_grad_norm")
        _unit_interval(self, "gamma")
        if self.gamma >= 1.0:
            raise ValueError("gamma must be less than 1")
        _non_negative(self, "value_coef", "weight_decay")

        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")


class GlobalConfig(NamedTuple):
    ppo: PPOConfig = PPOConfig()
    bc: BCConfig = BCConfig()
    bot: BotConfig = BotConfig()


def _resolve_fields(section: Any, path_field_names: set[str]) -> Any:
    """Return the config section with its set path fields resolved against the repository root."""
    updates = {
        name: (DEFAULT_PATHS.repository_root / Path(value).expanduser()).resolve()
        for name in path_field_names
        if (value := getattr(section, name)) is not None
    }
    return replace(section, **updates)


def _section(values: Mapping[str, Any], name: str, allowed: frozenset[str]) -> dict[str, Any]:
    """Return one YAML section after rejecting settings the file may not contain."""
    section = values.get(name)
    if section is None:
        section = {}
    if not isinstance(section, Mapping):
        raise ValueError(f"{name} must be a mapping")

    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"unknown {name} setting(s): {', '.join(sorted(unknown))}")
    return dict(section)


def load_config(config_path: str | Path | None = None) -> GlobalConfig:
    """
    Load the application settings; any the file omits keep their defaults.

    Without config_path, a missing config.yaml means every default. A missing file
    that was named explicitly is an error.
    """
    path = DEFAULT_PATHS.repository_root / (config_path or "config.yaml")
    use_defaults = config_path is None and not path.exists()
    if use_defaults:
        LOGGER.info("No config.yaml found; using the default settings")
    elif not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    try:
        values = {} if use_defaults else OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        if not isinstance(values, Mapping):
            raise ValueError("configuration root must be a mapping")

        unknown = set(values) - SHARED_YAML_FIELDS - {"ppo", "bc", "bot"}
        if unknown:
            names = ", ".join(sorted(str(name) for name in unknown))
            raise ValueError(f"unknown root setting(s): {names}")

        # The shared settings are written once and given to both trainers.
        shared = {name: values[name] for name in SHARED_YAML_FIELDS if name in values}
        ppo = PPOConfig(**_section(values, "ppo", PPO_YAML_FIELDS), **shared)
        bc = BCConfig(**_section(values, "bc", BC_YAML_FIELDS), **shared)
        bot = BotConfig(**_section(values, "bot", BOT_YAML_FIELDS))
        return GlobalConfig(
            ppo=_resolve_fields(ppo, {"output_dir", "initial_policy_checkpoint"}),
            bc=_resolve_fields(bc, {"dataset_dir", "output_dir"}),
            bot=bot,
        )
    except (OSError, OmegaConfBaseException, TypeError, ValueError) as exc:
        raise ValueError(f"Could not load configuration from {path}: {exc}") from exc

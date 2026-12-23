import torch

from p0.format_config import FORMAT
from p0.model.observation_builder import ObservationBuilder
from p0.model.resources import default_runtime_resources
from p0.pikapro.env import PikaproEnv
from p0.teams.corpus import TeamCorpus

GOTHITELLE = (
    "Gothitelle||Leftovers|ShadowTag|protect,psychic,helpinghand,trickroom|Bold|32,,17,,17,|F|||50|"
)


def correct_indeedee_history(categorical: torch.Tensor, numerical: torch.Tensor) -> None:
    """Check the historical disguise row before correcting a copy of the reference."""
    assert categorical[0] == 183 and categorical[2] == 129
    assert numerical[19] == numerical[22] == 1
    categorical[2] = 0
    # One Follow Me and two Psychics, the second into Corviknight's Pressure.
    numerical[19] = 19 / 20
    numerical[22] = 9 / 12


def environment(teams: list[str], seed: int = 0) -> PikaproEnv:
    first, second = teams
    return PikaproEnv(
        agent_team_source=TeamCorpus(FORMAT.battle_format, ((first,),)),
        opponent_team_source=TeamCorpus(FORMAT.battle_format, ((second,),)),
        observation_builder=ObservationBuilder(default_runtime_resources()),
        seed=seed,
    )

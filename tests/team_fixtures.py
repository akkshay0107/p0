"""Plain team value fixtures shared by unit and integration tests."""

from __future__ import annotations

from collections.abc import Sequence

from p0.format_config import FORMAT
from p0.teams.corpus import TeamCorpus, pack_showdown_team
from p0.teams.stat_points import StatPoints
from p0.teams.team import CanonicalTeam, TeamMember, TeamRecord

# Legal packed teams whose games reach Commander, Revival Blessing, hidden trapping,
# disabled and locked moves, Struggle, two Megas and simultaneous faints.
RARE_TEAMS = (
    "Dondozo||Leftovers|Unaware|protect,wavecrash,earthquake,orderup|Bold|32,,17,,17,|M|||50|]"
    "Tatsugiri||ChoiceScarf|Commander|muddywater,dracometeor,icywind,protect|Bold|32,,17,,17,|M|||50|]"
    "Pawmot||FocusSash|IronFist|closecombat,fakeout,revivalblessing,protect|Jolly|32,32,,,,2||||50|]"
    "Gengar||Gengarite|CursedBody|protect,shadowball,disable,selfdestruct|Timid|32,,,32,,2||||50|]"
    "Salamence||Salamencite|Intimidate|outrage,fly,hypervoice,protect|Timid|32,,,32,,2||||50|]"
    "Milotic||AssaultVest|Competitive|protect,haze|Calm|32,,,32,,2||||50|",
    "Garchomp||Garchompite|RoughSkin|outrage,earthquake,dig,dragonclaw|Adamant|32,32,,,,2||||50|]"
    "Gengar||Gengarite|CursedBody|protect,shadowball,imprison,sludgebomb|Timid|32,,,32,,2||||50|]"
    "Whimsicott||FocusSash|Prankster|taunt,encore,moonblast,helpinghand|Timid|32,,,2,,32||||50|]"
    "Alcremie||SitrusBerry|AromaVeil|mistyexplosion,decorate,acidarmor,aromaticmist|Bold|32,,17,,17,|F|||50|]"
    "Pawmot||ChoiceScarf|IronFist|closecombat,doubleshock,revivalblessing,coaching|Jolly|32,32,,,,2||||50|]"
    "Milotic||Leftovers|Competitive|hyperbeam,icywind,scald,protect|Modest|32,,,32,,2||||50|",
)


def default_test_corpus() -> TeamCorpus:
    """Build a one-team corpus holding the standard test team."""
    return TeamCorpus(
        format_id=FORMAT.battle_format,
        teams=((pack_showdown_team(DEFAULT_TEST_TEAM),),),
    )


def team_variant(
    species: str = "Pikachu",
    item: str = "Light Ball",
    move: str = "Fake Out",
    members: Sequence[TeamMember] | None = None,
    spreads: tuple[StatPoints, ...] | None = None,
) -> TeamRecord:
    """Build a valid six-member team record for corpus and validation tests."""
    if members is None:
        members = (
            TeamMember(
                species=species,
                item=item,
                ability="Static",
                moves=(move, "Protect", "Thunderbolt", "Electroweb"),
                nature="Jolly",
            ),
            TeamMember(
                species="Charizard",
                item="Charizardite Y",
                ability="Blaze",
                moves=("Heat Wave", "Solar Beam", "Protect", "Weather Ball"),
                nature="Modest",
            ),
            TeamMember(
                species="Whimsicott",
                item="Focus Sash",
                ability="Prankster",
                moves=("Moonblast", "Tailwind", "Encore", "Protect"),
                nature="Timid",
            ),
            TeamMember(
                species="Garchomp",
                item="Sitrus Berry",
                ability="Rough Skin",
                moves=("Earthquake", "Dragon Claw", "Rock Slide", "Protect"),
                nature="Jolly",
            ),
            TeamMember(
                species="Kingambit",
                item="Black Glasses",
                ability="Defiant",
                moves=("Kowtow Cleave", "Sucker Punch", "Protect", "Low Kick"),
                nature="Adamant",
            ),
            TeamMember(
                species="Glimmora",
                item="Shuca Berry",
                ability="Toxic Debris",
                moves=("Power Gem", "Sludge Bomb", "Earth Power", "Protect"),
                nature="Modest",
            ),
        )

    if spreads is None:
        spreads = tuple(StatPoints(hp=2, spa=32, spe=32) for _ in members)
    return TeamRecord(team=CanonicalTeam(tuple(members)), spreads=spreads)


def sample_vocabulary() -> dict[str, dict[str, int]]:
    """Standard test vocabulary covering standard fixture species, items, abilities, and moves."""
    return {
        "species": {
            "pikachu": 1,
            "charizard": 2,
            "whimsicott": 3,
            "garchomp": 4,
            "kingambit": 5,
            "glimmora": 6,
            "raichu": 7,
        },
        "items": {
            "lightball": 1,
            "charizarditey": 2,
            "focussash": 3,
            "sitrusberry": 4,
            "blackglasses": 5,
            "shucaberry": 6,
            "lifeorb": 7,
        },
        "abilities": {
            "static": 1,
            "blaze": 2,
            "prankster": 3,
            "roughskin": 4,
            "defiant": 5,
            "toxicdebris": 6,
        },
        "moves": {
            "fakeout": 1,
            "protect": 2,
            "thunderbolt": 3,
            "electroweb": 4,
            "heatwave": 5,
            "solarbeam": 6,
            "weatherball": 7,
            "moonblast": 8,
            "tailwind": 9,
            "encore": 10,
            "earthquake": 11,
            "dragonclaw": 12,
            "rockslide": 13,
            "kowtowcleave": 14,
            "suckerpunch": 15,
            "lowkick": 16,
            "powergem": 17,
            "sludgebomb": 18,
            "earthpower": 19,
        },
    }


# Standard Pikachu/Charizard test team used across integration and unit tests
DEFAULT_TEST_TEAM = """
Pikachu @ Light Ball
Ability: Static
Level: 50
Jolly Nature
- Fake Out
- Protect
- Thunderbolt
- Electroweb

Charizard @ Charizardite Y
Ability: Blaze
Level: 50
Modest Nature
- Heat Wave
- Solar Beam
- Protect
- Weather Ball

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
Timid Nature
- Moonblast
- Tailwind
- Encore
- Protect

Garchomp @ Sitrus Berry
Ability: Rough Skin
Level: 50
Jolly Nature
- Earthquake
- Dragon Claw
- Rock Slide
- Protect

Kingambit @ Black Glasses
Ability: Defiant
Level: 50
Adamant Nature
- Kowtow Cleave
- Sucker Punch
- Protect
- Low Kick

Glimmora @ Shuca Berry
Ability: Corrosion
Level: 50
Modest Nature
- Power Gem
- Sludge Bomb
- Earth Power
- Protect
"""

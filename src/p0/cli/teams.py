"""Build a team pool from Showdown exports."""

from __future__ import annotations

import json
import logging
import random
import subprocess
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

from p0.format_config import FORMAT
from p0.model.tokenizer import PokemonTokenizer
from p0.paths import DEFAULT_PATHS
from p0.teams.corpus import TEAM_SIZE
from p0.teams.corpus_build import build_corpus, write_corpus_manifest
from p0.teams.spread_usage import load_spread_table_file
from p0.teams.stat_points import StatPoints
from p0.teams.team import CanonicalTeam, TeamMember, TeamRecord, normalize_id
from p0.teams.validation import validate_many

LOGGER = logging.getLogger(__name__)

# Fixed so repeated corpus builds from the same export are byte-identical.
CORPUS_SPREAD_SEED = 0

# Last resort when a member has neither a usage prior nor enough moves to fall back.
DEFAULT_SPREAD = StatPoints(hp=2, spa=32, spe=32)


def _parse_export(text: str) -> list[dict[str, Any]]:
    """Read one or more six-member teams with the pinned Showdown parser."""
    clean_text = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("===")
    )

    blocks = [b.strip() for b in clean_text.split("\n\n") if b.strip()]
    if len(blocks) % TEAM_SIZE != 0:
        raise ValueError(
            f"Showdown text contains {len(blocks)} blocks, not a multiple of {TEAM_SIZE}"
        )

    if not blocks:
        raise ValueError("Empty Showdown export")
    # Parse the whole export in one pass before sampling spreads. Legality
    # belongs to the pinned validator after imputation, not the text parser.
    parsed = subprocess.run(
        ["node", "pokemon-showdown", "json-team", "--skip-build"],
        cwd=DEFAULT_PATHS.showdown_root,
        input="\n\n".join(blocks),
        text=True,
        capture_output=True,
        timeout=60,
        check=True,
    )
    members = json.loads(parsed.stdout)
    if len(members) != len(blocks):
        raise ValueError(
            f"Showdown text parsed into {len(members)} members, expected {len(blocks)}"
        )
    return members


def _variants_from_showdown(
    text: str, dex: Mapping[str, Any] | None = None
) -> tuple[TeamRecord, ...]:
    """
    Parse a showdown text export into canonical team records.

    Arguments:
        text: Showdown export containing one or more six-member teams.
        dex: Optional dex data used for stat-spread imputation.

    Returns:
        One deduplicated team record per canonical team key.
    """
    members = _parse_export(text)
    # Only move categories are needed from the dex now: spreads come from the usage
    # table as Stat Points, so base stats are never converted into stats here.
    move_categories = (
        {
            normalize_id(str(entry.get("id", entry.get("name", "")))).casefold(): str(
                entry.get("category", "")
            )
            for entry in dex.get("moves", ())
            if isinstance(entry, Mapping)
        }
        if isinstance(dex, Mapping)
        else {}
    )

    canonical_teams: dict[str, CanonicalTeam] = {}
    for i in range(0, len(members), TEAM_SIZE):
        team_members = tuple(
            TeamMember(
                species=m["species"],
                item=m["item"],
                ability=m["ability"],
                moves=tuple(m["moves"]),
                nature=m["nature"] or "serious",
                gender=m["gender"],
                level=m["level"],
            )
            for m in members[i : i + TEAM_SIZE]
        )
        team = CanonicalTeam(team_members)
        canonical_teams.setdefault(team.team_key, team)

    # Corpus teams sample the usage priors rather than taking the argmax, so generated
    # teams carry the meta's real spread variety. Seeded so builds stay reproducible.
    rng = random.Random(CORPUS_SPREAD_SEED)
    table = load_spread_table_file()

    variants: list[TeamRecord] = []
    for team in canonical_teams.values():
        spreads_list: list[StatPoints] = []
        for m in team.members:
            categories = tuple(
                move_categories.get(normalize_id(move).casefold(), "") for move in m.moves
            )
            estimate = table.sample(m.species, m.nature, categories, rng)
            if estimate is None:
                # Every team member must carry a playable spread, so unlike the
                # observation path this cannot resolve to UNKNOWN. Reached only when
                # an export lists fewer than two moves of any one category.
                LOGGER.warning(
                    "No spread prior or fallback for %s; using the default spread", m.species
                )
                spreads_list.append(DEFAULT_SPREAD)
                continue
            spreads_list.append(estimate.points)

        variants.append(TeamRecord(team=team, spreads=tuple(spreads_list)))

    return tuple(variants)


def _load_variants(pool_dir: Path, dex: Mapping[str, Any]) -> tuple[TeamRecord, ...]:
    """Load every showdown export under a pool directory."""
    texts = [
        text
        for path in sorted(pool_dir.rglob("*"))
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix in {".txt", ""}
        and (text := path.read_text(encoding="utf-8").strip())
    ]
    if not texts:
        raise ValueError(f"No team exports (.txt) in {pool_dir}")
    return _variants_from_showdown("\n\n".join(texts), dex=dex)


def build_pool(name: str) -> dict[str, Any]:
    """Validate the exports in teams/<name>, write the pool there and return its audit."""
    pool_dir = DEFAULT_PATHS.teams_root / name
    dex_path = DEFAULT_PATHS.data_root / "champions_dex.json"
    corpus, audit = build_corpus(
        _load_variants(pool_dir, json.loads(dex_path.read_text(encoding="utf-8"))),
        tokenizer=PokemonTokenizer.from_file(),
        validator=partial(validate_many, format_id=FORMAT.battle_format),
        format_id=FORMAT.battle_format,
    )
    write_corpus_manifest(corpus, pool_dir)
    return audit

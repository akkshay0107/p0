"""Integration tests for Showdown-backed corpus CLI operations."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from p0.cli import teams
from p0.cli.main import main
from p0.format_config import FORMAT
from p0.paths import DEFAULT_PATHS
from p0.teams.corpus import load_team_corpus
from tests.team_fixtures import DEFAULT_TEST_TEAM


@pytest.mark.heavy
@pytest.mark.integration
class TestTeamsCLI:
    def test_builds_the_named_pool_in_place(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        showdown_assets: None,
    ) -> None:
        del showdown_assets
        monkeypatch.setattr(teams, "DEFAULT_PATHS", replace(DEFAULT_PATHS, teams_root=tmp_path))
        pool = tmp_path / "reduced"
        pool.mkdir()
        with pytest.raises(ValueError, match="No team exports"):
            main(["teams", "build", "reduced"])

        team_text_2 = DEFAULT_TEST_TEAM.replace("Pikachu @ Light Ball", "Raichu @ Light Ball", 1)
        (pool / "v1.txt").write_text(DEFAULT_TEST_TEAM, encoding="utf-8")
        (pool / "v2.txt").write_text(team_text_2, encoding="utf-8")

        for _ in range(2):  # The written manifest must not be read back as an export.
            assert main(["teams", "build", "reduced"]) == 0
            audit = json.loads(capsys.readouterr().out)
            assert audit["admitted_count"] == 2
            assert audit["rejected_count"] == 0
            assert len(load_team_corpus(pool, FORMAT.bo3_format).teams) == 2
        assert not (tmp_path / "all").exists()


@pytest.mark.integration
def test_export_headers_nicknames_defaults_and_duplicate_teams(showdown_assets):
    first = DEFAULT_TEST_TEAM.strip()
    second = first.replace("Pikachu @ Light Ball", "Sparky (Raichu) (F)", 1).replace(
        "Level: 50\nJolly Nature\n", "", 1
    )
    export = "\n\n".join(
        f"=== [gen9] Team {i} ===\n\n{team}" for i, team in enumerate((first, second, first))
    )
    original, alternate = teams._variants_from_showdown(export.replace("\n", "\r\n"))
    lead, *others = original.team.members
    changed, *rest = alternate.team.members
    assert (lead.species, lead.item, lead.level, lead.nature) == (
        "Pikachu",
        "Light Ball",
        50,
        "Jolly",
    )
    assert (changed.species, changed.item, changed.gender) == ("Raichu", "", "F")
    assert (changed.level, changed.nature) == (100, "serious")
    assert changed.ability == lead.ability == "Static"
    assert changed.moves == lead.moves == ("Fake Out", "Protect", "Thunderbolt", "Electroweb")
    assert rest == others

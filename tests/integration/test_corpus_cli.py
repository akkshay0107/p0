"""Integration tests for Showdown-backed corpus CLI operations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from p0.cli.corpus import _variants_from_showdown
from p0.cli.corpus import main as corpus_main
from tests.team_fixtures import DEFAULT_TEST_TEAM


@pytest.mark.heavy
@pytest.mark.integration
class TestCorpusCLI:
    def test_cli_build_and_audit(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], showdown_assets: None
    ) -> None:
        del showdown_assets
        input_dir = tmp_path / "inputs"
        input_dir.mkdir()
        team_text_1 = DEFAULT_TEST_TEAM
        team_text_2 = DEFAULT_TEST_TEAM.replace("Pikachu @ Light Ball", "Raichu @ Light Ball", 1)
        (input_dir / "v1.txt").write_text(team_text_1, encoding="utf-8")
        (input_dir / "v2.txt").write_text(team_text_2, encoding="utf-8")

        all_dir = tmp_path / "pools" / "all"

        corpus_main(
            [
                "build",
                "--input",
                str(input_dir),
                "--output-dir",
                str(all_dir),
            ]
        )

        assert (all_dir / "corpus_manifest.json").is_file()

        captured = capsys.readouterr()
        audit_data = json.loads(captured.out.split("\n")[-2]) if captured.out.strip() else {}
        assert audit_data["admitted_count"] == 2
        assert audit_data["rejected_count"] == 0

        corpus_main(["audit", "--path", str(all_dir)])
        audit_captured = capsys.readouterr()
        re_audit_data = (
            json.loads(audit_captured.out.split("\n")[-2]) if audit_captured.out.strip() else {}
        )
        assert re_audit_data["admitted_count"] == 2


@pytest.mark.integration
def test_export_headers_nicknames_defaults_and_duplicate_teams(showdown_assets):
    first = DEFAULT_TEST_TEAM.strip()
    second = first.replace("Pikachu @ Light Ball", "Sparky (Raichu) (F)", 1).replace(
        "Level: 50\nJolly Nature\n", "", 1
    )
    export = "\n\n".join(
        f"=== [gen9] Team {i} ===\n\n{team}" for i, team in enumerate((first, second, first))
    )
    original, alternate = _variants_from_showdown(export.replace("\n", "\r\n"))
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

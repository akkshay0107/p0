"""Spread generation reads selected dex metadata and reuses month-specific bytes."""

import json
from pathlib import Path

from p0.teams import build_spreads
from p0.teams.build_spreads import (
    DEFAULT_CUTOFF,
    DEFAULT_DEX,
    MAX_SPREADS_PER_BUCKET,
    MIN_NATURE_SHARE,
    build,
)


class TestBuildSpreads:
    def test_build_does_not_modify_cached_exports(self, tmp_path: Path) -> None:
        month = "2026-12"
        cache = tmp_path / month
        cache.mkdir()
        dex_source = json.loads(DEFAULT_DEX.read_text())["source"]
        bo1 = cache / f"{dex_source['battleFormat']}-{DEFAULT_CUTOFF}.json"
        bo3 = cache / f"{dex_source['bo3Format']}-{DEFAULT_CUTOFF}.json"
        export = {"data": {"Incineroar": {"Spreads": {"Impish:32/0/32/0/0/2": 1.0}}}}
        for path in (bo1, bo3):
            path.write_text(json.dumps(export))
        before = {
            path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in cache.iterdir()
        }
        output = tmp_path / "spreads.json"
        generated = build(
            bo1,
            bo3,
            DEFAULT_DEX,
            output,
            MAX_SPREADS_PER_BUCKET,
            MIN_NATURE_SHARE,
            month,
        )
        assert generated["source"] == {"month": month, "exports": [bo1.name, bo3.name]}
        assert generated["format_id"] == dex_source["battleFormat"]
        after = {
            path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in cache.iterdir()
        }
        assert after == before

    def test_month_choice_downloads_only_missing_exports_and_is_reused(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        source = json.loads(DEFAULT_DEX.read_text())["source"]
        formats = [source["battleFormat"], source["bo3Format"]]
        output = tmp_path / "spreads.json"
        usage = tmp_path / "usage"
        monkeypatch.setattr(build_spreads, "DEFAULT_OUTPUT", output)
        monkeypatch.setattr(build_spreads, "DEFAULT_USAGE_DIR", usage)
        export = json.dumps({"data": {"Incineroar": {"Spreads": {"Impish:32/0/32/0/0/2": 1.0}}}})
        fetched = []

        def fetch(month, format_id, cutoff, destination):
            fetched.append((month, format_id))
            destination.mkdir(parents=True, exist_ok=True)
            path = destination / f"{format_id}-{cutoff}.json"
            path.write_text(export)
            return path

        monkeypatch.setattr(build_spreads, "fetch_usage_export", fetch)

        def built_source():
            return json.loads(output.read_text())["source"]

        # Another format's exports and an incomplete month cannot supply the table.
        for month, names in (("2027-02", ["gen9ou", "gen9oubo3"]), ("2027-01", formats[:1])):
            (usage / month).mkdir(parents=True)
            for name in names:
                (usage / month / f"{name}-{DEFAULT_CUTOFF}.json").write_text(export)
        build_spreads.main([])
        assert built_source() == {"exports": []}
        assert fetched == []

        build_spreads.main(["--month", "2026-11"])
        build_spreads.main(["--month", "2026-10"])
        assert fetched == [(m, f) for m in ("2026-11", "2026-10") for f in formats]
        assert built_source()["month"] == "2026-10"
        build_spreads.main([])
        assert built_source()["month"] == "2026-11"
        build_spreads.main(["--month", "2027-01"])
        assert fetched[4:] == [("2027-01", formats[1])]

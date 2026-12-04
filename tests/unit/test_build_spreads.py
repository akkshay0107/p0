"""Spread generation reads selected dex metadata and reuses month-specific bytes."""

import json
from pathlib import Path

from p0.cli.build_spreads import (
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

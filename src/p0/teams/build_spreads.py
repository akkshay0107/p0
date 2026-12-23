"""
Build Stat Point spread priors from Showdown usage exports, as a step of init-data.sh.

Raw exports are cached by month. A chosen month downloads only its missing exports.
Without one, the newest month cached for the current format is used, or else an empty
table that leaves every spread to the move-category estimate.
"""

from __future__ import annotations

import argparse
import gzip
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import orjson

from p0.paths import DEFAULT_PATHS
from p0.persistence import atomic_json_save
from p0.teams.spread_usage import (
    MAX_SPREADS_PER_BUCKET,
    MIN_NATURE_SHARE,
    build_spread_table,
    load_spread_table,
)

ROOT = DEFAULT_PATHS.repository_root
DEFAULT_USAGE_DIR = ROOT / "data" / "raw" / "usage"
DEFAULT_DEX = ROOT / "data" / "champions_dex.json"
DEFAULT_OUTPUT = ROOT / "data" / "spread_usage.json"
DEFAULT_CUTOFF = 1760

USAGE_URL = "https://www.smogon.com/stats/{month}/chaos/{format_id}-{cutoff}.json.gz"


def fetch_usage_export(month: str, format_id: str, cutoff: int, destination: Path) -> Path:
    """
    Download and decompress one chaos export, returning the written path.

    Arguments:
        month: Usage month in YYYY-MM form.
        format_id: Showdown format the export covers.
        cutoff: Rating cutoff the export was computed at.
        destination: Directory to write the decompressed JSON into.

    Returns:
        The path of the decompressed export.
    """
    url = USAGE_URL.format(month=month, format_id=format_id, cutoff=cutoff)
    request = Request(url, headers={"User-Agent": "p0-usage-acquirer/1"})
    try:
        with urlopen(request, timeout=120) as response:
            payload = gzip.decompress(response.read())
    except (HTTPError, URLError, OSError, gzip.BadGzipFile) as exc:
        raise RuntimeError(f"Failed to download usage export: {url}") from exc

    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{format_id}-{cutoff}.json"
    path.write_bytes(payload)
    return path


def _read_json(path: Path, kind: str, missing_hint: str) -> dict[str, Any]:
    try:
        return orjson.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{kind} not found: {path}. {missing_hint}") from exc
    except (OSError, orjson.JSONDecodeError) as exc:
        raise ValueError(f"Malformed {kind.lower()}: {path}") from exc


def _read_dex(path: Path) -> dict[str, Any]:
    return _read_json(path, "Champions dex", "Run 'bash scripts/init-data.sh'.")


def _read_chaos(path: Path) -> dict[str, Any]:
    return _read_json(
        path, "Usage export", "Run 'bash scripts/init-data.sh --usage-month YYYY-MM'."
    )


def _write_table(path: Path, payload: dict[str, Any]) -> None:
    load_spread_table(payload)
    atomic_json_save(path, payload)


def build(
    bo1_path: Path,
    bo3_path: Path,
    dex_path: Path,
    output_path: Path,
    max_spreads: int,
    min_nature_share: float,
    month: str,
) -> dict[str, Any]:
    """Blend both usage exports into the spread-prior artifact and write it."""
    dex = _read_dex(dex_path)
    payload = build_spread_table(
        _read_chaos(bo1_path),
        _read_chaos(bo3_path),
        format_id=dex["source"]["battleFormat"],
        dex=dex,
        max_spreads=max_spreads,
        min_nature_share=min_nature_share,
    )

    # Record the usage month and downloaded export names.
    payload["source"] = {
        "month": month,
        "exports": [bo1_path.name, bo3_path.name],
    }

    _write_table(output_path, payload)
    return payload


def _export_paths(usage_dir: Path, month: str, source: Mapping[str, Any]) -> tuple[Path, Path]:
    """Return where one month's Bo1 and Bo3 exports are cached."""
    bo1, bo3 = (
        usage_dir / month / f"{source[name]}-{DEFAULT_CUTOFF}.json"
        for name in ("battleFormat", "bo3Format")
    )
    return bo1, bo3


def newest_cached_month(usage_dir: Path, source: Mapping[str, Any]) -> str | None:
    """Return the latest month that holds both exports for the dex's formats."""
    months = (path.name for path in usage_dir.glob("[0-9][0-9][0-9][0-9]-[0-9][0-9]"))
    complete = (
        month
        for month in months
        if all(path.is_file() for path in _export_paths(usage_dir, month, source))
    )
    return max(complete, default=None)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the Stat Point spread table.")
    parser.add_argument("--month", help="usage month to download, as YYYY-MM")
    month = parser.parse_args(argv).month

    dex = _read_dex(DEFAULT_DEX)
    source = dex["source"]
    if month is not None:
        date.fromisoformat(f"{month}-01")
        for format_id, path in zip(
            (source["battleFormat"], source["bo3Format"]),
            _export_paths(DEFAULT_USAGE_DIR, month, source),
            strict=True,
        ):
            if not path.is_file():
                written = fetch_usage_export(month, format_id, DEFAULT_CUTOFF, path.parent)
                print(f"Fetched {written.name} ({written.stat().st_size / 1024:.0f} KiB)")
    else:
        month = newest_cached_month(DEFAULT_USAGE_DIR, source)

    if month is None:
        empty = {"data": {}}
        payload = build_spread_table(empty, empty, format_id=source["battleFormat"], dex=dex)
        payload["source"] = {"exports": []}
        _write_table(DEFAULT_OUTPUT, payload)
        print(f"Wrote empty spread table to {DEFAULT_OUTPUT}")
        return

    payload = build(
        *_export_paths(DEFAULT_USAGE_DIR, month, source),
        DEFAULT_DEX,
        DEFAULT_OUTPUT,
        MAX_SPREADS_PER_BUCKET,
        MIN_NATURE_SHARE,
        month,
    )
    buckets = sum(len(by_nature) for by_nature in payload["spreads"].values())
    print(
        f"Wrote {DEFAULT_OUTPUT} from {month}: {len(payload['spreads'])} species, "
        f"{buckets} buckets, {DEFAULT_OUTPUT.stat().st_size / 1024:.0f} KiB"
    )


if __name__ == "__main__":
    main()

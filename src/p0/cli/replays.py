"""Fetch replays and compile them into behaviour-cloning datasets."""

from __future__ import annotations

import logging
from collections.abc import Sequence, Set
from pathlib import Path
from typing import Any

from p0.format_config import FORMAT
from p0.paths import DEFAULT_PATHS
from p0.replays.compile import compile_to_shards
from p0.replays.group import group_replays
from p0.replays.identity import extract_parent_room
from p0.replays.protocol import ReplayDocument, ReplayInputContractError, parse_replay_payload
from p0.replays.schema import FetchIndexEntry
from p0.replays.scrape import (
    ReplayFetcher,
    ScrapeConfig,
    load_raw_replay,
    read_fetch_index,
    select_replays,
)

REPLAY_CACHE = DEFAULT_PATHS.artifacts_root / "replays"
DATASETS = DEFAULT_PATHS.artifacts_root / "datasets"
LOGGER = logging.getLogger(__name__)


def fetch_replays(limit: int, *, cache_dir: Path = REPLAY_CACHE) -> dict[str, Any]:
    """Download up to limit new games, completing the last linked series."""
    fetcher = ReplayFetcher(
        ScrapeConfig(format_id=FORMAT.bo3_format, cache_dir=cache_dir, limit_games=limit)
    )
    entries = fetcher.acquire()
    return {"index_path": str(fetcher.index_path.resolve()), "cached_games": len(entries)}


def find_replays(
    *,
    min_rating: int | None = None,
    max_rating: int | None = None,
    after: str | None = None,
    before: str | None = None,
    player: str | None = None,
    cache_dir: Path = REPLAY_CACHE,
) -> tuple[tuple[FetchIndexEntry, ...], tuple[FetchIndexEntry, ...]]:
    """Return every downloaded replay and the ones that match the filters."""
    catalog = read_fetch_index(cache_dir / FORMAT.bo3_format / "index.jsonl")
    selected = select_replays(
        catalog,
        format_id=FORMAT.bo3_format,
        min_rating=min_rating,
        max_rating=max_rating,
        after=after,
        before=before,
        player=player,
    )
    return catalog, selected


def select_series_documents(
    entries: Sequence[FetchIndexEntry],
    raw_root: Path,
    selected_ids: Set[str],
    *,
    format_id: str,
) -> tuple[list[ReplayDocument], list[str]]:
    """Load selected replays with their cached series siblings and record rejected IDs."""
    selected_parents = {
        entry.parent_room
        for entry in entries
        if entry.replay_id in selected_ids and entry.parent_room
    }
    documents: list[ReplayDocument] = []
    failed: list[tuple[str, str]] = []
    for entry in entries:
        raw: bytes | None = None
        document: ReplayDocument | None = None
        try:
            raw = load_raw_replay(raw_root / entry.raw_path)
            document = parse_replay_payload(
                raw,
                replay_id=entry.replay_id,
                format_id=format_id,
            )
            if any(not sheet.is_complete for sheet in document.ots):
                raise ReplayInputContractError("Replay requires complete six-member OTS")
            if document.outcome.terminal_line_index is None:
                raise ReplayInputContractError("Replay has no terminal protocol line")
            documents.append(document)
            if entry.replay_id in selected_ids and document.metadata.parent_room:
                selected_parents.add(document.metadata.parent_room)
        except (OSError, TypeError, ValueError) as exc:
            LOGGER.warning("Skipping unusable replay %s: %s", entry.replay_id, exc)
            if document is not None:
                parent = document.metadata.parent_room or entry.parent_room
            elif raw is not None:
                parent = extract_parent_room(raw) or entry.parent_room
            else:
                parent = entry.parent_room
            if entry.replay_id in selected_ids and parent:
                selected_parents.add(parent)
            failed.append((entry.replay_id, parent))
    rejected_ids: set[str] = set()
    rejected_parents: set[str] = set()
    for failed_id, failed_parent in failed:
        if failed_id in selected_ids or (failed_parent and failed_parent in selected_parents):
            rejected_ids.add(failed_id)
            if failed_parent:
                rejected_parents.add(failed_parent)
    # Selecting one game selects its complete cached series, preserving BC history.
    groups = group_replays(documents, format_id=format_id).series
    selected: list[ReplayDocument] = []
    for group in groups:
        parent = group.games[0].metadata.parent_room
        if selected_ids.isdisjoint(group.record.game_replay_ids) and (
            not parent or parent not in selected_parents
        ):
            continue
        if parent and parent in rejected_parents:
            rejected_ids.update(group.record.game_replay_ids)
        else:
            selected.extend(group.games)
    return selected, sorted(rejected_ids)


def build_dataset(
    catalog: Sequence[FetchIndexEntry],
    selected_ids: Set[str],
    *,
    rebuild: bool = False,
    cache_dir: Path = REPLAY_CACHE,
    output_dir: Path = DATASETS,
) -> dict[str, Any]:
    """Compile the selected replays with their series siblings and publish a dataset."""
    documents, rejected_ids = select_series_documents(
        catalog, cache_dir / FORMAT.bo3_format, selected_ids, format_id=FORMAT.bo3_format
    )
    built = compile_to_shards(
        documents,
        output_dir,
        format_id=FORMAT.bo3_format,
        force_reconstruct=rebuild,
        external_rejections=rejected_ids,
    )
    return {
        "manifest_path": str(built.manifest_path.resolve()),
        "dataset_id": built.manifest.dataset_id,
        "source_games": built.manifest.source_games,
        "accepted_games": built.manifest.accepted_games,
        "rejected_games": built.manifest.rejected_games,
    }

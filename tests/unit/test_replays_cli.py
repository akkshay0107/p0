"""Replay catalog selection through the public CLI."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from p0.cli.replays import main, select_series_documents
from p0.format_config import FORMAT
from p0.replays.dataset import LazyReplayDataset
from p0.replays.schema import FetchIndexEntry
from p0.replays.scrape import write_fetch_index
from tests.unit.replay_fixtures import sample_replay_payload


def _write_cached_entry(
    root: Path,
    replay_id: str,
    *,
    parent: str = "",
    number: int | None = 1,
    rating: int = 1500,
    failure: str | None = None,
) -> FetchIndexEntry:
    path = f"raw/{replay_id}.json.gz"
    if failure != "missing_file":
        body = sample_replay_payload(replay_id, parent=parent, game_number=number)
        if failure == "incomplete_ots":
            lines = str(body["log"]).splitlines()
            for index, line in enumerate(lines):
                if line.startswith("|showteam|p1|"):
                    head, _, team_json = line.rpartition("|")
                    lines[index] = f"{head}|{json.dumps(json.loads(team_json)[:5])}"
            body["log"] = "\n".join(lines)
        elif failure == "missing_terminal":
            lines = str(body["log"]).splitlines()
            body["log"] = "\n".join(line for line in lines if not line.startswith("|win|"))
        elif failure is not None:
            raise AssertionError(f"Unknown failure mode: {failure}")
        (root / path).write_bytes(gzip.compress(json.dumps(body).encode()))
    return FetchIndexEntry(
        replay_id,
        FORMAT.bo3_format,
        f"https://example.com/{replay_id}",
        "2026-01-01T00:00:00Z",
        200,
        path,
        "2026-01-01T00:00:00Z",
        rating,
        ("Alice", "Bob"),
        parent,
    )


class TestReplaySelection:
    def test_selects_complete_linked_series_and_ignores_unselected(self, tmp_path: Path) -> None:
        root = tmp_path / "replays" / FORMAT.bo3_format
        (root / "raw").mkdir(parents=True)
        entries = (
            _write_cached_entry(root, "a1", parent="a", number=1),
            _write_cached_entry(root, "a2", parent="a", number=2),
            _write_cached_entry(root, "b1", parent="b", number=1),
            _write_cached_entry(root, "b2", parent="b", number=2),
        )

        selected, rejected = select_series_documents(
            entries,
            root,
            frozenset({"a2"}),
            format_id=FORMAT.bo3_format,
        )

        assert [doc.metadata.replay_id for doc in selected] == ["a1", "a2"]
        assert rejected == []

    @pytest.mark.parametrize("failing_id", ["a1", "a2"])
    @pytest.mark.parametrize("failure", ["missing_file", "incomplete_ots", "missing_terminal"])
    def test_unusable_selected_or_sibling_rejects_whole_series(
        self, tmp_path: Path, failing_id: str, failure: str
    ) -> None:
        root = tmp_path / "replays" / FORMAT.bo3_format
        (root / "raw").mkdir(parents=True)
        entries = (
            _write_cached_entry(
                root,
                "a1",
                parent="a",
                number=1,
                failure=failure if failing_id == "a1" else None,
            ),
            _write_cached_entry(
                root,
                "a2",
                parent="a",
                number=2,
                failure=failure if failing_id == "a2" else None,
            ),
            _write_cached_entry(root, "b1", parent="b", number=1),
            _write_cached_entry(root, "c1", parent="c", number=1, failure="missing_file"),
        )

        selected, rejected = select_series_documents(
            entries,
            root,
            {"a1", "b1"},
            format_id=FORMAT.bo3_format,
        )

        assert [doc.metadata.replay_id for doc in selected] == ["b1"]
        assert rejected == ["a1", "a2"]

    def test_unlinked_games_do_not_reject_each_other(self, tmp_path: Path) -> None:
        root = tmp_path / "replays" / FORMAT.bo3_format
        (root / "raw").mkdir(parents=True)
        entries = (
            _write_cached_entry(root, "s1", parent="", number=None, failure="incomplete_ots"),
            _write_cached_entry(root, "s2", parent="", number=None),
            _write_cached_entry(root, "s3", parent="", number=None, failure="missing_file"),
        )

        selected, rejected = select_series_documents(
            entries,
            root,
            {"s1", "s2"},
            format_id=FORMAT.bo3_format,
        )

        assert [doc.metadata.replay_id for doc in selected] == ["s2"]
        assert rejected == ["s1"]


class TestReplayCLI:
    def test_filtered_build_includes_siblings_and_reuses_snapshot(
        self, tmp_path: Path, capsys
    ) -> None:
        root = tmp_path / "replays" / FORMAT.bo3_format
        (root / "raw").mkdir(parents=True)
        rows = []
        for replay_id, parent, number, rating in (
            ("a1", "a", 1, 1800),
            ("a2", "a", 2, 1400),
            ("b1", "b", 1, 1200),
        ):
            body = sample_replay_payload(replay_id, parent=parent, game_number=number)
            path = f"raw/{replay_id}.json.gz"
            (root / path).write_bytes(gzip.compress(json.dumps(body).encode()))
            rows.append(
                FetchIndexEntry(
                    replay_id,
                    FORMAT.bo3_format,
                    f"https://example.com/{replay_id}",
                    "2026-01-01T00:00:00Z",
                    200,
                    path,
                    "2026-01-01T00:00:00Z",
                    rating,
                    ("Alice", "Bob"),
                    parent,
                )
            )
        write_fetch_index(root / "index.jsonl", rows)
        args = [
            "build-shards",
            "--cache-dir",
            str(tmp_path / "replays"),
            "--output-dir",
            str(tmp_path / "tensors"),
            "--min-elo",
            "1700",
        ]
        main(args)
        first = json.loads(capsys.readouterr().out)
        dataset = LazyReplayDataset(first["manifest_path"])
        assert dataset.manifest.accepted_games == 2
        assert dataset.manifest.shards[0].replay_ids == ("a1", "a2")
        assert len(list(dataset)) == 4
        assert (Path(first["manifest_path"]).parent / "splits.json").is_file()
        main(args)
        second = json.loads(capsys.readouterr().out)
        assert second["dataset_id"] == first["dataset_id"]

    def test_filtered_build_rejects_series_with_unusable_sibling(
        self, tmp_path: Path, capsys
    ) -> None:
        root = tmp_path / "replays" / FORMAT.bo3_format
        (root / "raw").mkdir(parents=True)
        rows = [
            _write_cached_entry(root, "a1", parent="a", number=1, rating=1800),
            _write_cached_entry(
                root, "a2", parent="a", number=2, rating=1400, failure="incomplete_ots"
            ),
            _write_cached_entry(root, "b1", parent="b", number=1, rating=1800),
            _write_cached_entry(root, "b2", parent="b", number=2, rating=1400),
            _write_cached_entry(
                root, "c1", parent="c", number=1, rating=1200, failure="missing_file"
            ),
        ]
        write_fetch_index(root / "index.jsonl", rows)

        main(
            [
                "build-shards",
                "--cache-dir",
                str(tmp_path / "replays"),
                "--output-dir",
                str(tmp_path / "tensors"),
                "--min-elo",
                "1700",
            ]
        )

        report = json.loads(capsys.readouterr().out)
        assert report["source_games"] == 4
        assert report["accepted_games"] == 2
        assert report["rejected_games"] == 2
        manifest = LazyReplayDataset(report["manifest_path"]).manifest
        assert [shard.replay_ids for shard in manifest.shards] == [("b1", "b2")]
        rejected_series = {
            series_id: replay_ids
            for series_id, replay_ids in manifest.source_series.items()
            if series_id.startswith("rejected:")
        }
        assert rejected_series == {"rejected:a1": ("a1",), "rejected:a2": ("a2",)}

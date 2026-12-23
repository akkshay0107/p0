"""Tests for replay compilation and shard production."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from p0.replays.compile import (
    compile_payloads,
    compile_to_shards,
    write_tensor_shards,
)
from p0.replays.dataset import LazyReplayDataset
from p0.replays.protocol import ReplayInputContractError
from tests.unit.replay_fixtures import (
    golden_replay_payload,
    payload_with_ots_natures,
    sample_replay_payload,
    write_dataset_replay_dataset,
)


class TestReplayCompiler:
    def test_preview_timeout_rejects_only_its_linked_series(self, tmp_path: Path) -> None:
        first = sample_replay_payload("first", game_number=1)
        timeout = sample_replay_payload("timeout", game_number=2)
        preview = str(timeout["log"]).split("\n|\n", 1)[0].removeprefix("|start\n")
        timeout["log"] = f"{preview}\n|-message|Bob lost due to inactivity.\n|\n|win|Alice"
        other = sample_replay_payload("other", parent="other-series", game_number=1)

        compiled = compile_payloads((first, timeout, other))
        built = write_tensor_shards(compiled, tmp_path)

        assert built.manifest.rejected_games == 2
        assert built.manifest.diagnostics["rejected_reconstruction_NO_DECISIONS"] == 1
        assert [entry.replay_ids for entry in built.manifest.shards] == [("other",)]

    def test_canonical_player_identity_survives_replay_side_swap(self, tmp_path: Path) -> None:
        """Verify canonical player IDs track original human players even when Showdown swaps p1/p2 sides between games."""
        first = sample_replay_payload("game-1")
        first["game_number"] = 1
        second = sample_replay_payload("game-2")
        second["game_number"] = 2
        second["p1"] = "Bob"
        second["p2"] = "Alice"
        second["log"] = (
            str(second["log"]).replace("p1", "TMP").replace("p2", "p1").replace("TMP", "p2")
        )

        built = write_dataset_replay_dataset(tmp_path, (first, second))
        chunks = list(LazyReplayDataset(built.manifest_path))

        # Game 2 swaps sides (p1=Bob, p2=Alice), so canonical_player maps (p1->1, p2->0)
        assert [(chunk.game_number, chunk.player, chunk.canonical_player) for chunk in chunks] == [
            (1, 0, 0),
            (1, 1, 1),
            (2, 0, 1),
            (2, 1, 0),
        ]

    def test_series_missing_its_first_game_is_rejected_without_blocking_publication(
        self,
        tmp_path: Path,
    ) -> None:
        """A series without game 1 cannot seed series memory, so only that series is dropped."""
        second = sample_replay_payload("game-2", parent="missing-first", game_number=2)
        third = sample_replay_payload("game-3", parent="missing-first", game_number=3)
        complete = sample_replay_payload("game-1", parent="complete", game_number=1)

        compiled = compile_payloads((third, second, complete))
        built = write_tensor_shards(compiled, tmp_path, created_at="2026-01-01T00:00:00Z")

        assert compiled.metrics.counters["accepted_games"] == 1
        assert compiled.metrics.counters["rejected_games"] == 2
        assert compiled.metrics.counters["decisions"] == 4
        assert compiled.metrics.counters["rejected_non_contiguous_game_numbers"] == 1
        assert built.manifest.accepted_games == 1
        assert built.manifest.rejected_games == 2
        assert built.manifest.diagnostics["rejected_non_contiguous_game_numbers"] == 1
        chunks = list(LazyReplayDataset(built.manifest_path))
        assert {chunk.game_number for chunk in chunks} == {1}

    def test_compiled_series_rejects_missing_or_reordered_members(self) -> None:
        first = sample_replay_payload("member-1", parent="members", game_number=1)
        second = sample_replay_payload("member-2", parent="members", game_number=2)
        accepted = compile_payloads((second, first)).accepted_series[0]

        with pytest.raises(ValueError, match="every source game"):
            replace(accepted, games=accepted.games[:1])
        with pytest.raises(ValueError, match="source membership in order"):
            replace(accepted, games=tuple(reversed(accepted.games)))

    def test_each_shard_contains_one_whole_series(self, tmp_path: Path) -> None:
        single = sample_replay_payload("single-1", parent="single", game_number=1)
        first = sample_replay_payload("valid-1", parent="valid", game_number=1)
        second = sample_replay_payload("valid-2", parent="valid", game_number=2)
        result = compile_payloads((first, second, single))

        built = write_tensor_shards(
            result,
            tmp_path,
            created_at="2026-01-01T00:00:00Z",
        )

        assert built.manifest.accepted_games == 3
        assert sorted(shard.decisions for shard in built.manifest.shards) == [4, 8]

    def test_source_series_preserves_game_number_order(self, tmp_path: Path) -> None:
        first = sample_replay_payload("z-game", game_number=1)
        second = sample_replay_payload("a-game", game_number=2)

        built = write_dataset_replay_dataset(tmp_path, (second, first))
        chunks = list(LazyReplayDataset(built.manifest_path))

        series_id = chunks[0].series_id
        assert built.manifest.source_series[series_id] == ("z-game", "a-game")
        assert [chunk.game_number for chunk in chunks] == [1, 1, 2, 2]

    def test_compiler_retains_exact_partial_unknown_and_rejected_labels(self) -> None:
        """Verify compiler tracks counters for exact, partial, and unknown labels based on evidence."""
        exact = golden_replay_payload("exact", series_id="label-series")
        exact["log"] = str(exact["log"]).replace(
            '["Tackle","Helping Hand"]', '["Protect","Tackle"]'
        )
        exact["log"] = str(exact["log"]).replace(
            "|move|p1b: Eevee|Tackle|p2b: Charmander", "|move|p1b: Eevee|Protect"
        )
        exact["log"] = str(exact["log"]).replace(
            "|move|p2b: Charmander|Tackle|p1b: Eevee", "|move|p2b: Charmander|Protect"
        )
        partial = golden_replay_payload(
            "partial", series_id="label-series-2", first_move_target=None
        )
        partial["log"] = str(partial["log"]).replace(
            "|move|p1a: Pikachu|Protect\n", "|move|p1a: Pikachu|Tackle\n"
        )
        result = compile_payloads((exact, partial), format_id=exact["formatid"])
        counters = result.metrics.counters
        assert counters["accepted_games"] == 2
        assert counters["label_exact"] == 2
        assert counters["label_partial"] == 6
        assert counters["label_unknown"] == 0

        capped = compile_payloads((partial,), format_id=partial["formatid"], max_candidates=1)
        assert capped.metrics.counters["label_partial"] == 0
        assert capped.metrics.counters["label_exact"] == 0
        assert capped.metrics.counters["label_unknown"] == 4

    @pytest.mark.heavy
    def test_compilation_is_input_order_invariant_and_candidates_hold_executed_orders(
        self,
    ) -> None:
        """Verify compile order does not change results and each executed order is a candidate."""
        first = sample_replay_payload("g1")
        second = sample_replay_payload("g2", winner="Bob")

        result = compile_payloads((first, second))

        assert result.to_dict() == compile_payloads((second, first)).to_dict()
        left, right = result.accepted_series[0].games[0].perspectives
        assert (9, 11) in left.decisions[1].evidence.candidates
        assert (9, 11) in right.decisions[1].evidence.candidates
        assert left.snapshots[1].pre_line_index < left.snapshots[1].post_line_index

    def test_reconstructed_views_carry_open_team_sheet_nature(self) -> None:
        """Verify open team sheet natures match literal sheet values for both projected sides."""
        payload = payload_with_ots_natures("ots-nature")
        result = compile_payloads((payload,))
        assert result.accepted_series

        expected_team_0 = {
            "Pikachu": "Jolly",
            "Eevee": "Adamant",
            "Raichu": "Serious",
            "Jolteon": "Serious",
            "Vaporeon": "Serious",
            "Flareon": "Serious",
        }
        expected_team_1 = {
            "Bulbasaur": "Bold",
            "Charmander": "Timid",
            "Squirtle": "Serious",
            "Ivysaur": "Serious",
            "Charmeleon": "Serious",
            "Wartortle": "Serious",
        }
        for game in result.accepted_series[0].games:
            for perspective in game.perspectives:
                expected_own = expected_team_0 if perspective.player == 0 else expected_team_1
                expected_opp = expected_team_1 if perspective.player == 0 else expected_team_0
                for snapshot in perspective.snapshots:
                    assert {
                        mon.species: mon.nature for mon in snapshot.view.team.values()
                    } == expected_own
                    assert {
                        mon.species: mon.nature for mon in snapshot.view.opponent_team.values()
                    } == expected_opp

    def test_external_rejections_keep_raw_identity_and_do_not_enter_dataset(
        self,
        tmp_path: Path,
    ) -> None:
        payload = golden_replay_payload("accepted", series_id="accepted-series")
        result = compile_payloads((payload,))
        built = write_tensor_shards(
            result,
            tmp_path,
            created_at="2026-01-01T00:00:00Z",
            external_rejections=("malformed",),
        )
        dataset = LazyReplayDataset(built.manifest_path)

        assert built.manifest.source_games == 2
        assert built.manifest.accepted_games == 1
        assert built.manifest.rejected_games == 1
        assert set(
            replay for members in built.manifest.source_series.values() for replay in members
        ) == {"accepted", "malformed"}
        chunks = tuple(dataset)
        assert len(chunks) == 2
        assert {chunk.series_id for chunk in chunks} == {
            entry.series_id for entry in built.manifest.shards
        }

    def test_cached_dataset_reuses_tensors_and_force_reconstructs(self, tmp_path: Path) -> None:
        payload = golden_replay_payload("legacy-report", series_id="legacy-series")
        result = compile_payloads((payload,))
        first = write_tensor_shards(
            result,
            tmp_path,
            created_at="2026-01-01T00:00:00Z",
        )

        document = result.series[0].games[0]
        second = compile_to_shards(iter((document,)), tmp_path)

        assert second.manifest_path == first.manifest_path
        with pytest.raises(ValueError, match="max_candidates must be positive"):
            write_tensor_shards(result, tmp_path, max_candidates=0)
        with pytest.raises(ValueError, match="max_candidates must be positive"):
            compile_to_shards((document,), tmp_path, max_candidates=0)
        with pytest.raises(ReplayInputContractError, match="duplicate"):
            compile_to_shards((document, document), tmp_path)
        invalid = replace(document, outcome=replace(document.outcome, terminal_line_index=None))
        with pytest.raises(ReplayInputContractError, match="terminal"):
            compile_to_shards((invalid,), tmp_path)
        forced = compile_to_shards((document,), tmp_path, force_reconstruct=True)
        assert forced.manifest.dataset_id != first.manifest.dataset_id
        assert forced.manifest.shards[0].shard_id != first.manifest.shards[0].shard_id
        assert len(list(LazyReplayDataset(first.manifest_path))) == 2
        assert len(list(LazyReplayDataset(forced.manifest_path))) == 2

    def test_build_over_an_older_manifest_layout_publishes_a_new_dataset(
        self, tmp_path: Path
    ) -> None:
        """A manifest with another field set must not stop a build from rebuilding."""
        payload = golden_replay_payload("older-layout", series_id="older-layout-series")
        result = compile_payloads((payload,))
        first = write_tensor_shards(result, tmp_path, created_at="2026-01-01T00:00:00Z")
        older = json.loads(first.manifest_path.read_text(encoding="utf-8"))
        older["artifact_schema"] = "p0.replay_shard.v2"
        first.manifest_path.write_text(json.dumps(older), encoding="utf-8")

        rebuilt = compile_to_shards(iter((result.series[0].games[0],)), tmp_path)

        assert rebuilt.manifest.dataset_id != first.manifest.dataset_id
        # The compiled tensor is reused; only the dataset index is written again.
        assert rebuilt.manifest.shards[0].shard_id == first.manifest.shards[0].shard_id
        assert len(list(LazyReplayDataset(rebuilt.manifest_path))) == 2

    def test_extra_game_after_series_won_rejected(self) -> None:
        """Verify that a 2-0 series followed by a 3rd game is rejected under precision-first policy."""
        games = tuple(
            sample_replay_payload(f"g{i}", game_number=i, winner="Alice") for i in (1, 2, 3)
        )
        result = compile_payloads(games)
        assert not result.accepted_series
        assert result.metrics.counters["accepted_games"] == 0
        assert result.metrics.counters["rejected_games"] == 3
        assert result.metrics.counters["rejected_game_after_series_won"] == 1
        assert result.series[0].record.game_replay_ids == ("g1", "g2", "g3")

    def test_four_game_series_accounting(self, tmp_path: Path) -> None:
        """Verify four same-parent inputs retain all four replay identities in source accounting while being rejected."""
        valid = [
            sample_replay_payload(f"v{i}", parent="p-valid", game_number=i, winner="Alice")
            for i in (1, 2)
        ]
        four = [
            sample_replay_payload(f"f{i}", parent="p-four", game_number=i, winner="Alice")
            for i in (1, 2, 3, 4)
        ]
        result = compile_payloads((*valid, *four))

        assert result.metrics.counters["accepted_games"] == 2
        assert result.metrics.counters["rejected_games"] == 4
        assert result.metrics.counters["rejected_too_many_games"] >= 1
        assert {game.replay_id for game in result.accepted_series[0].games} == {"v1", "v2"}

        built = write_tensor_shards(result, tmp_path / "shards")
        assert built.manifest.source_games == 6
        assert built.manifest.accepted_games == 2
        assert built.manifest.rejected_games == 4
        assert {"f1", "f2", "f3", "f4"} <= {
            replay for members in built.manifest.source_series.values() for replay in members
        }


class TestCompilationCache:
    def test_cached_legacy_observation_layout_requires_reconstruction(self, tmp_path: Path) -> None:
        from p0.replays.protocol import parse_replay_payload

        document = parse_replay_payload(sample_replay_payload("cached-legacy-layout"))
        first = compile_to_shards((document,), tmp_path)
        entry = first.manifest.shards[0]
        cached_path = tmp_path / "tensors" / entry.filename
        cached = torch.load(cached_path, weights_only=True, map_location="cpu")
        tensors = cached["tensors"]
        tensors["numerical"] = torch.cat(
            (tensors["numerical"], torch.zeros((*tensors["numerical"].shape[:-1], 3))),
            dim=-1,
        )
        tensors["final_numerical"] = torch.cat(
            (
                tensors["final_numerical"],
                torch.zeros((*tensors["final_numerical"].shape[:-1], 3)),
            ),
            dim=-1,
        )
        tensors["token_type_ids"] = torch.zeros((tensors["loss_mask"].shape[0], 15))
        torch.save(cached, cached_path)
        stale_bytes = cached_path.read_bytes()
        manifest_bytes = first.manifest_path.read_bytes()

        with pytest.raises(
            ValueError, match="Cached observation layout.*p0 replays build --rebuild"
        ):
            compile_to_shards((document,), tmp_path)

        assert cached_path.read_bytes() == stale_bytes
        assert first.manifest_path.read_bytes() == manifest_bytes
        assert (
            torch.load(cached_path, weights_only=True)["runtime_major"]
            == first.manifest.runtime_major
        )

        rebuilt = compile_to_shards((document,), tmp_path, force_reconstruct=True)

        assert rebuilt.manifest.runtime_major == first.manifest.runtime_major
        assert rebuilt.manifest.shards[0].shard_id != entry.shard_id
        chunks = tuple(LazyReplayDataset(rebuilt.manifest_path))
        assert len(chunks) == 2
        for chunk in chunks:
            chunk.observations.validate(batch_rank=1)
            assert chunk.observations.numerical.shape[1:] == (15, 113)

    def test_new_series_reuses_existing_tensor_and_membership_change_rebuilds_only_that_series(
        self, tmp_path: Path
    ) -> None:
        from p0.replays.protocol import parse_replay_payload

        first_game = parse_replay_payload(sample_replay_payload("a1", parent="a", game_number=1))
        unrelated_game = parse_replay_payload(
            sample_replay_payload("b1", parent="b", game_number=1)
        )
        second_game = parse_replay_payload(sample_replay_payload("a2", parent="a", game_number=2))
        first = compile_to_shards((first_game,), tmp_path)
        expanded = compile_to_shards((first_game, unrelated_game), tmp_path)
        assert first.manifest.shards[0] in expanded.manifest.shards
        changed = compile_to_shards((first_game, second_game, unrelated_game), tmp_path)
        existing = {entry.replay_ids: entry.shard_id for entry in expanded.manifest.shards}
        updated = {entry.replay_ids: entry.shard_id for entry in changed.manifest.shards}
        assert updated[("b1",)] == existing[("b1",)]
        assert updated[("a1", "a2")] != existing[("a1",)]
        assert changed.manifest.accepted_games == 3
        assert len(list(LazyReplayDataset(first.manifest_path))) == 2

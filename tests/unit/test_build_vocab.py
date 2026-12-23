"""Tests for vocabulary generation from the pinned dex."""

import hashlib
import json
from pathlib import Path

import pytest

from p0.model.build_vocab import build

ROOT = Path(__file__).resolve().parents[2]


class TestBuildVocab:
    def test_generation_is_deterministic_and_nonlegal_effects_are_reported(
        self, tmp_path: Path
    ) -> None:
        """Verify build_vocab execution is bitwise deterministic and unsupported nonlegal effects are logged in coverage audit."""
        dex = json.loads((ROOT / "data/champions_dex.json").read_text())
        dex["protocolEffects"].append("nonlegaltesteffect")
        dex_path = tmp_path / "dex.json"
        dex_path.write_text(json.dumps(dex), encoding="utf-8")
        outputs = []
        for suffix in ("a", "b"):
            vocab = tmp_path / f"vocab-{suffix}.json"
            coverage = tmp_path / f"coverage-{suffix}.json"
            build(dex_path, vocab, coverage)
            outputs.append((vocab.read_bytes(), coverage.read_bytes()))
        assert outputs[0] == outputs[1]
        report = json.loads(outputs[0][1])
        assert "condition:nonlegaltesteffect" in report["unsupportedNonlegalEffects"]

    def test_unknown_legal_effect_namespace_fails_generation(self, tmp_path: Path) -> None:
        """Verify build_vocab fails with ValueError if an unknown effect namespace is introduced into legal effects."""
        dex = json.loads((ROOT / "data/champions_dex.json").read_text())
        dex["legalProtocolEffects"]["unmapped_family"] = ["reachableeffect"]
        dex_path = tmp_path / "dex.json"
        dex_path.write_text(json.dumps(dex), encoding="utf-8")
        with pytest.raises(ValueError, match="Unknown legal protocol-effect namespace"):
            build(
                dex_path,
                tmp_path / "vocab.json",
                tmp_path / "coverage.json",
            )

    def test_checkpoint_vocabulary_matches_pre_migration_bytes(self, tmp_path: Path) -> None:
        output = tmp_path / "vocab.json"
        build(ROOT / "data/champions_dex.json", output)
        vocab = json.loads(output.read_bytes())
        assert vocab["abilities"]["slowstart"] == 171
        assert vocab["volatiles"]["slowstart"] == 173
        assert hashlib.sha256(output.read_bytes()).hexdigest() == (
            "79cbaa8f375a56548d6ec83ff9a5bbb57448dfa8382ea1ef6d8b49974ffd9356"
        )

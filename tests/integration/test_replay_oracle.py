from __future__ import annotations

import json
import subprocess

import pytest

from p0.format_config import FORMAT
from p0.model.resources import default_runtime_resources
from p0.paths import DEFAULT_PATHS
from p0.replays.protocol import parse_replay_payload
from p0.replays.reconstruction.resolution import resolve_replay_events
from p0.replays.reconstruction.state import reduce_replay_state
from tests.integration.helpers import public_channel


def _run_pinned_showdown_oracle() -> tuple[str, ...]:
    """Play the scripted battle on the pinned simulator and return its protocol lines."""
    root = DEFAULT_PATHS.repository_root
    result = subprocess.run(
        ["node", str(root / "scripts" / "showdown_battlestream_oracle.js")],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
        timeout=10.0,
    )
    payload = json.loads(result.stdout)
    assert payload["commit"] == default_runtime_resources().dex["source"]["commit"]
    return tuple(str(line) for line in payload["protocol"])


@pytest.mark.heavy
class TestReplayOracleIntegration:
    @pytest.mark.integration
    def test_reconstruction_matches_independent_public_oracle_after_each_line(self) -> None:
        protocol_values: list[str] = []
        for line in _run_pinned_showdown_oracle():
            if line.startswith(("|split|", "|uhtml")):
                continue
            if line.startswith("|switch|") and protocol_values:
                previous = protocol_values[-1]
                if (
                    previous.startswith("|switch|")
                    and previous.split("|", 3)[2] == line.split("|", 3)[2]
                ):
                    protocol_values[-1] = line
                    continue
            if not protocol_values or line != protocol_values[-1]:
                protocol_values.append(line)
        protocol = tuple(protocol_values)
        assert protocol
        assert protocol[0].startswith("|t:|")
        assert "|gametype|doubles" in protocol
        assert any(line.startswith("|move|") for line in protocol)
        assert "|win|Alice" in protocol
        names = ("Pikachu", "Eevee", "Raichu", "Jolteon", "Vaporeon", "Flareon")
        abilities = ("Static", "Run Away", "Static", "Volt Absorb", "Water Absorb", "Flash Fire")

        def ots() -> list[dict[str, object]]:
            return [
                {"name": name, "species": name, "ability": ability, "moves": ["Protect", "Tackle"]}
                for name, ability in zip(names, abilities, strict=True)
            ]

        payload = {
            "id": "phase5-oracle",
            "formatid": FORMAT.battle_format,
            "p1": "Alice",
            "p2": "Bob",
            "uploadtime": 1_750_000_000,
            "roomid": "phase5-oracle",
            "log": "\n".join(
                [
                    "|showteam|p1|" + json.dumps(ots()),
                    "|showteam|p2|" + json.dumps(ots()),
                    *protocol,
                ]
            ),
        }
        document = parse_replay_payload(payload)
        resolved = resolve_replay_events(document)
        assert not resolved.diagnostics
        state = reduce_replay_state(
            document.metadata.replay_id,
            document.ots,
            resolved.require_accepted(),
        )
        assert not state.diagnostics
        snapshots = {snapshot.line_index: snapshot for snapshot in state.snapshots}
        assert snapshots
        compared_snapshots = 0
        compared_members = 0
        oracle = public_channel(document, 0)
        for line in document.protocol_lines:
            if line.parts[1] in {"", "t:", "showteam", "win", "tie", "upkeep"}:
                continue
            if line.parts[1] not in {"poke", "teampreview"}:
                oracle.feed(line.raw)
            snapshot = snapshots.get(line.index)
            if snapshot is None or snapshot.turn == 0:
                continue
            compared_snapshots += 1
            active = oracle.view.opponent_active_pokemon
            assert isinstance(active, list) and len(active) == 2
            for slot, live in enumerate(active):
                projected_id = snapshot.sides[0].active[slot]
                projected = snapshot.member(projected_id) if projected_id is not None else None
                assert (live is None) == (projected is None)
                if live is None or projected is None:
                    continue
                compared_members += 1
                assert live.species.casefold() == projected.current_form.casefold()
                assert live.status == projected.status
                assert live.current_hp_fraction == pytest.approx(projected.hp_fraction, abs=0.02)
                assert dict(live.boosts) == dict(projected.boosts)

        assert compared_snapshots > 0
        assert compared_members >= 2

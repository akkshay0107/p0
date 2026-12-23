# Commander targeting in Champions M-D

Pikapro `bd86e07` and Showdown `992df22` disagree while Tatsugiri is
commanding Dondozo. This blocks making Pikapro the training default.
Both players can see the difference. In one seeded game with Icy Wind,
Dondozo's next private HP reading also diverged (47/257 versus 50/257).

## Reproduce in one turn

Run from the repository root with the locked environment and built Showdown.
Dondozo targets its ally and Garchomp uses a spread attack. Showdown records
a miss on Tatsugiri for each attack. Pikapro omits the
Earthquake miss and reports no target and a failure for Wave Crash.
The final assertion fails on the current pin. Keep the same orders when
checking a candidate engine revision.

```bash
uv run --locked python - <<'PY'
import pikapro
from p0.format_config import FORMAT
from tests.migration.conftest import PLAYERS, replay_showdown
from tests.migration.test_mechanics import CHOMP, GOLD, team
from tests.migration.test_requests import COMMANDER

teams = [team(*COMMANDER.split("]")), team(GOLD, CHOMP)]
orders = ["p1 team 1234", "p2 team 1234", "p1 move 2 -2, pass", "p2 move 3, move 2"]
game = dict(seed="sodium," + "00" * 16, orders=orders, partial=True, turns=2, validateTeams=True)
(streams,) = replay_showdown(dict(teams=teams, games=[game]))
engine = pikapro.Battle(FORMAT.battle_format, teams, seed=bytes(32), players=PLAYERS, log=True)
engine.open_team_sheets()
for order in orders:
    engine.submit(int(order[1]) - 1, order[3:])

differences = []
for side, lines in enumerate(streams):
    ref = [line for line in lines[lines.index("|start"):] if not line.startswith("|request|")]
    assert any("|ability: Commander|" in line for line in ref)
    for source in ("p1a: Dondozo", "p2b: Garchomp"):
        assert f"|-miss|{source}|p1b: Tatsugiri" in ref
    log = engine.log(side)
    actual = [
        line for line in log[log.index("|start"):]
        if not line.startswith(("|t:|", "|uhtmlchange|otsrequest|"))
    ]
    if actual != ref:
        differences.append(side)
        for name, events in (("Showdown", ref), ("Pikapro", actual)):
            print(side, name, [e for e in events if e.startswith(("|move|", "|-miss|", "|-fail|"))])
assert not differences, differences
PY
```

## Where to look

The pinned [Champions targeting rules](../../../pokemon-showdown/data/mods/champions/scripts.ts)
exclude a commanding Pokémon from random targeting. A selected ally can
still be returned. [Move target expansion](../../../pokemon-showdown/sim/pokemon.ts)
includes adjacent Pokémon for spread moves. Invulnerability then produces
the visible miss. In [Pikapro target expansion](https://github.com/spedr/pikapro-engine/blob/bd86e0728a719207e564e6a3e05baf08c35d5f27/crates/pikapro/src/resolve/targeting.rs#L212-L280),
`commanding_skipped` also filters the expanded targets. Check both paths.
Rewriting events in the adapter would leave the underlying damage discrepancy.

## Candidate engine change

The [candidate patch](commander.patch) targets Pikapro `bd86e07`. It keeps
random targeting intact and lets the invulnerability check handle commanding
Tatsugiri during move resolution. p0 does not apply this patch at install time.

In a temporary Rust build, the unmodified engine reproduced the discrepancies
in three seeded M-D games. Changing only the selected ally check fixed one.
Including spread targets as well matched both players' requests, battle events
and winners in all three games. This was a Rust replay experiment. Verify a
candidate Python build with this reproducer, the full migration suite and
fresh games before considering a default change.

# Flash Fire in Champions M-D

The Pikapro 0.3.0 release wheel follows an older Champions rule. Two symptoms affect p0.
Both players miss the activation announcement, and damage can be wrong
after the holder loses the ability. [Upstream PR #3](https://github.com/spedr/pikapro-engine/pull/3)
implements the correction. p0 pins that upstream commit directly.

**Verified December 12, 2026.** All 12 affected tests failed again with
the installed 0.3.0 wheel. With the isolated upstream build, all 291
migration tests passed, including all 12 regressions. This verifies the
tested revision against the existing suite. It does not qualify a future
wheel, prove all mechanics or establish training performance.

## What happens in battle

There are two pieces of state. **The ability** lets Houndoom absorb an
incoming Fire move. **The boost** is a temporary effect attached to that
individual Pokémon once it absorbs the move. Champions keeps the boost
when the ability changes. The holder loses it when it leaves the field.
The boost multiplies Attack or Special Attack by 1.5 for Fire moves.
It does not transfer to the Pokémon that takes the ability.

1. Arcanine uses Flamethrower on Houndoom. Houndoom takes no damage.
   Both players should see `|-start|p1a: Houndoom|ability: Flash Fire`
   immediately after the move. Houndoom uses Nasty Plot.
2. On turn two Arcanine helps Alakazam. In the control, Alakazam uses
   Calm Mind. In the other game Alakazam uses Skill Swap on Houndoom,
   giving it Magic Guard and taking Flash Fire. Houndoom stays on the field.
3. Houndoom uses Flamethrower on **Arcanine** in both games. The seed gives
   the same critical hit. Alakazam's own stat changes cannot affect
   Arcanine's Special Defense. Both hits should deal 147 HP.

| Implementation | Start events per player | Arcanine HP after Calm Mind | Arcanine HP after Skill Swap |
| --- | --- | --- | --- |
| [Pinned Showdown](https://github.com/smogon/pokemon-showdown/tree/992df22beea6b6338e2a3f939b4e1f00c7625109) | 1 | 50/197 | 50/197 |
| [Pikapro 0.3.0](https://github.com/spedr/pikapro-engine/tree/eacb6751f8cf4152b9c514e62d3d9cf97112d72b) | 0 | 50/197 | 98/197 |
| [Pikapro bd86e07](https://github.com/spedr/pikapro-engine/commit/bd86e0728a719207e564e6a3e05baf08c35d5f27) | 1 | 50/197 | 50/197 |

HP comes from Arcanine's own player log. The opponent sees 25/100 for
the reference hit. The 48 HP discrepancy is real. A 1.5 multiplier on
an attacking stat need not produce an exact 1.5 ratio in final damage.

## Why the implementation diverged

[Showdown's December 2 change](https://github.com/smogon/pokemon-showdown/commit/412331b93fce9a8d4d1678a7eca0279de6df6661)
restored inheritance from the [base condition](../../../pokemon-showdown/data/abilities.ts#L1342)
and changed the [Champions override](../../../pokemon-showdown/data/mods/champions/abilities.ts#L39).
The released Pikapro port predates that rules update in its reference history.

| Path in Pikapro 0.3.0 | Old behavior | Upstream correction |
| --- | --- | --- |
| [try_hit](https://github.com/spedr/pikapro-engine/blob/v0.3.0/crates/pikapro/src/resolve/abilities/reactive/immunity.rs#L59) | Sets the effect, then returns early in Champions before emitting the event. | Emit the start on first activation. Subsequent absorbed hits report immunity without stacking. |
| [flash_fire_end](https://github.com/spedr/pikapro-engine/blob/v0.3.0/crates/pikapro/src/resolve/abilities/reactive/immunity.rs#L368) | Clears the effect on ability loss unless the holder is Mega in Champions. | In Champions leave the effect in place through ability loss. Preserve normal switch cleanup. |
| [flash_fire_modify and handler registration](https://github.com/spedr/pikapro-engine/blob/v0.3.0/crates/pikapro/src/resolve/abilities/reactive.rs#L176) | Requires the ability or a Champions Mega and uses modifier priority 0 in Champions. | While the effect is active in Champions, boost Fire moves regardless of current ability. Restore inherited modifier priority 5 for both attacking stats. |

The [original adapter](../reference_battle.py) feeds each seat's log
to its own parser. Without the start event, two categorical entries in the
next observation differ in the control. A policy can therefore see a different
state before damage diverges. Synthesizing an event in Python would leave
the simulator's damage, subsequent requests and potentially training rewards
wrong. Changing the parser or checkpoint encoding would also affect other paths.

## Standalone reproduction

Run this with the Pikapro Python package alone. The two games use the same
teams, lead selection and seed as [the p0 regression](../test_mechanics.py).
Each row prints Alakazam's order, the two start counts and the defender's
damage line. This bypasses p0, poke-env, the policy and the Showdown server.

```python
import pikapro

def member(species, ability, moves):
    return f"{species}|||{ability}|{moves}|Hardy|32,,17,,17,||||50|"

bench = [
    member(name, ability, "protect,substitute,endure,rest")
    for name, ability in [
        ("Abomasnow", "snowwarning"), ("Bastiodon", "sturdy"),
        ("Beartic", "snowcloak"), ("Skarmory", "keeneye"),
    ]
]
teams = [
    "]".join([
        member("Houndoom", "flashfire", "nastyplot,flamethrower,protect,substitute"),
        member("Lucario", "steadfast", "protect,substitute,endure,rest"),
        *bench,
    ]),
    "]".join([
        member("Arcanine", "justified", "flamethrower,helpinghand,protect,substitute"),
        member("Alakazam", "magicguard", "protect,skillswap,calmmind,psychic"),
        *bench,
    ]),
]

for action in ("move 3", "move 2 1"):  # Calm Mind, then Skill Swap in a fresh battle
    battle = pikapro.Battle("gen9championsvgc2026regmd", teams, seed=bytes(32), log=True)
    battle.open_team_sheets()
    for left, right in [
        ("team 1234", "team 1234"),
        ("move 1, move 1", "move 1 1, move 1"),
        ("move 2 1, move 1", "move 2 -2, " + action),
    ]:
        battle.submit(0, left)
        battle.submit(1, right)
    start = "|-start|p1a: Houndoom|ability: Flash Fire"
    counts = [battle.log(side).count(start) for side in (0, 1)]
    damage = [line for line in battle.log(1) if line.startswith("|-damage|p2a: Arcanine|")]
    print(action, counts, damage)
```

## Verify the installed package

The original comparison used the released wheel and an isolated Rust build
of upstream `bd86e07` against the same M-D resources and Showdown `992df22`.
Both packages report version 0.3.0. Check the installed Git revision from
the project root after the README setup.

```bash
uv run --locked python - <<'PYTHON'
import json
from importlib.metadata import distribution

source = json.loads(distribution("pikapro").read_text("direct_url.json"))
assert source["vcs_info"]["commit_id"] == "bd86e0728a719207e564e6a3e05baf08c35d5f27"
PYTHON
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --locked pytest -q -m migration tests/migration/test_mechanics.py \
    -k 'flash or 13021 or 13024 or 13027 or 13055 or 13065 or 13070 or 13084 or 13093'
uv run --locked pytest -q -m migration
```

The focused run must pass two activation scripts, both games above and
[eight complete games](README.md#flash-fire-discrepancy). Only the Skill
Swap case establishes incorrect damage here. The missing announcement
alone breaks observation parity.

The [upstream changes](https://github.com/spedr/pikapro-engine/blob/bd86e0728a719207e564e6a3e05baf08c35d5f27/crates/pikapro-py/CHANGELOG.md)
also affect Commander, Order Up, team generation and validation. Before
moving back to a release wheel, repeat the unchanged parity checks and
the README checks on that wheel. Include the [Commander targeting
comparison](commander.md) before switching training defaults.

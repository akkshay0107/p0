The first three games are Showdown evaluation records. The next four are accepted
orders from full-sized checkpoint self-play. Only the fourth game overrides the
shared teams. The seed and accepted orders drive both simulators.

`decisions.npz` holds per-game arrays in order of submission. To reproduce with
the pinned Showdown build and initialized M-D resources, run the following from
the project root. Compare the arrays before considering any baseline change.

```bash
ref=$(mktemp -d)
git archive 5166934 src | tar -x -C "$ref"
PYTHONPATH="$ref/src:$PWD" uv run python - "$ref" <<'PY'
import json, pathlib, sys
import numpy as np
import p0
from tests.migration.conftest import ROOT, capture_game, decision_arrays, replay_showdown

assert pathlib.Path(p0.__file__).is_relative_to(pathlib.Path(sys.argv[1]) / "src")
streams = replay_showdown(json.loads((ROOT / "fixtures/showdown.json").read_text()))
with np.load(ROOT / "fixtures/decisions.npz") as frozen:
    for i, stream in enumerate(streams):
        for field, rows in decision_arrays(capture_game(i, stream)).items():
            np.testing.assert_array_equal(frozen[f"{i}_{field}"], rows, strict=True)
PY
rm -r -- "$ref"
```

## Independent seat tracking

[The seat comparison](../test_seat.py) gives each tracker its own Pikapro
player view, request and visible log, plus the opponent's open sheet. The
preview roster fixes row identity even after the request drops two members.
The sheet supplies the opponent's moves and nature for stat estimation.
The log supplies intermediate HP, event order, field start turns and counters
that a snapshot alone cannot recover.

For each recorded order, compare all four observation tensors exactly with
the frozen reference. Waiting and terminal views have no rows in the archive.
Compare those tensors and both players' pending events with the existing
tracker on the same game. In particular, checkpoint-0 ends during a switch.
The terminal encoder still infers roster presence from the last request's
switch list, even though there is no longer a legal decision.

The [battle tests](../test_battle.py) run each game through the patched
[poke-env reference](../reference_battle.py) and [NativeBattle](../../../src/p0/pikapro/native.py),
the tracker used by Pikapro training.
Both use p0's action codec with their own player view and private request.
Check both masks and the submitted order against the reference. Also enumerate
the legal pairs at each recorded decision and require exactly one pair to
produce the recorded order, with the frozen action IDs. Run both adapters on
the [special requests](../test_requests.py) and every preview pair.

To repeat these comparisons with the seven Showdown reference checks, run

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked pytest -q -m migration \
  tests/migration/test_seat.py tests/migration/test_battle.py \
  tests/migration/test_requests.py tests/migration/test_showdown.py \
  tests/migration/test_mechanics.py::test_every_preview_pair_selects_exactly_four_distinct_roster_slots_or_is_rejected
```

## Native PPO

Run the collector and optimizer checks from the repository root with

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --locked pytest -q -m migration \
  tests/migration/test_env.py tests/migration/test_self_play.py tests/migration/test_training.py
```

Both trackers exercise recorded rollouts, independent retries, mixed waits and
resets, series history, truncation, terminal rewards and a controlled draw.
New checkpoint orders replay in pinned Showdown. The two-environment test
checks both team pools, changed weights and optimizer steps across resume.
A separate process blocks poke-env before importing p0, runs the native CLI
on CPU and checks that all ten episodes updated the policy. These small runs
check the training workflow. They do not measure playing strength or speed.

## Mechanics coverage

[The mechanics tests](../test_mechanics.py) validate their teams with the pinned
M-D validator. Each script checks specific consequences as well as both private
request sequences, battle events from game start, and the action IDs, masks and
tensors at submitted decisions. Only timestamps and the single-game open-sheet
prompt are excluded from battle events. Run each script on two Pikapro games
with the same seed and orders. After each step, compare both seats' requests,
pending events, decisions and four tensors, including waits and game end.
The trackers share p0's encoder and action codec. The seven frozen games
above guard against changes in that shared code.

| Interaction | Required observation |
| --- | --- |
| [Pressure](../../../pokemon-showdown/test/sim/abilities/pressure.js), Wide Guard and Leppa Berry | A blocked spread move costs three PP against two Pressure users. PP goes from 8 to 5 to 2 to 8, with one berry consumed and no damage or stat drop. |
| [Champions Eject Button](../../../pokemon-showdown/data/mods/champions/items.ts) and Flip Turn | Both seats replace the affected slot. The pending Psychic hits the incoming Pokémon once. The departing defender never acts. |
| [Rage Powder](../../../pokemon-showdown/test/sim/moves/ragepowder.js) | Two attacks target Milotic. Only the non-Grass attacker redirects. After the KO only the defender replaces. |
| Psychic Terrain and Fake Out | The grounded target can act. The airborne target takes damage and flinches when targeted. |
| [Prankster](../../../pokemon-showdown/test/sim/abilities/prankster.js) and Taunt | The Dark target is immune. Taunting its partner instead prevents Life Dew and changes the next available moves. |
| Intimidate, Competitive and [Defiant](../../../pokemon-showdown/test/sim/abilities/defiant.js) | Both opponents lose Attack. One gains Special Attack and the other gains Attack in the correct order. |
| Tailwind and [Trick Room](../../../pokemon-showdown/test/sim/moves/trickroom.js) | Tailwind changes the current turn's order relative to a control. Two Trick Rooms start and end the field effect within one turn. |

Preview checks exhaust the 49 × 49 action pairs for a six-member roster.
The 360 ordered selections of four distinct members must submit exactly as
selected. All other pairs must fail without consuming the decision.

The 100 complete games exercise each ordered pairing of five development teams
five times with seeds 13000–13099. Choices depend on the available masks.
Retain the first failing orders when investigating a divergence. Exclude these
development games from blind comparisons.

### Interaction catalog

The original 149 targeted cases include 11 scripts, 134 single-turn scenarios in
[mechanics.json](mechanics.json) and four multi-turn cases in Python. Controls
count as cases. Seven further scripts cover Recharge, Illusion across a pivot,
Imposter through a switch, Commander release, simultaneous last faints and
two privacy comparisons. Different exact HP values after damage and healing
must give identical opponent inputs when the displayed fractions agree.
A disguised lead must match the real lead until Fake Out breaks Illusion.

The [Champions research thread](https://www.smogon.com/forums/threads/champions-battle-mechanics-research.3780372/),
including DaWoblefet's findings, and the
[Showdown regression suite](../../../pokemon-showdown/test/sim/champions.js)
supply hypotheses. Check each against the pinned M-D simulator. Historical
reports can describe behavior from a different patch.

| Family | Examples of what must match |
| --- | --- |
| Forced moves | After Disable and Encore, Tinkaton uses Gigaton Hammer twice, sees only Struggle, then returns from the bench with 6 of 8 PP. |
| [Stalwart and Encore](https://www.smogon.com/forums/threads/champions-battle-mechanics-research.3780372/page-9) | Selecting Snarl and being forced into Dragon Pulse hits only Umbreon. Separate cases check Substitute, Light Screen and Follow Me. |
| Redirection and field positions | Commander redirects Dragon Claw from Tatsugiri to Dondozo. Check Ally Switch, Storm Drain, Lightning Rod, Snipe Shot and powder immunity. |
| Stat changes | Resolve Intimidate against Mirror Armor, Guard Dog, Contrary, Rattled, herbs and immunity abilities. Check allied versus opposing drops and multi-hit triggers. |
| Priority and blocking | Check both sides of Armor Tail, status versus damage into Sucker Punch, Feint, Quash, After You and Mega Golurk through Protect. |
| Contact and items | Check Rough Skin with Helmet, Pickpocket, Knock Off into a Mega Stone and Eject Button consumption on a Sheer Force hit. |
| Immunities and form changes | Check Mold Breaker against Levitate and Disguise, Balloon versus Iron Ball, Mega activation, Stance Change and the second hit through broken Disguise. |
| Weather and terrain | Check charge turns, Cloud Nine, competing setters, seed consumption, Ice Spinner and a Focus Sash survivor fainting to sand that turn. |
| Status and recovery | Check Lum Berry and Synchronize, orbs against immunities, Poison Heal, Ripen, Cheek Pouch and Unnerve at the Sitrus threshold. |

Each JSON key names one scenario. Resolve the four lead set keys in seat and
slot order, append the shared reserves to each side and select 1234. The p0
action pairs must emit the recorded orders. The seed, orders and turn drive
[the independent replay](../showdown.cjs) with team validation enabled.
The frozen events came from pinned Showdown's first player stream after the
four opening switch-ins, excluding requests, timestamps, turn markers,
upkeep markers and separators. The live comparison still checks both players'
full battle sequences and requests. Never refresh expectations from Pikapro.

### Seat regressions

Run the following 18 seeded regressions with the same prerequisites.

```bash
uv run --locked pytest -q -m migration tests/migration/test_mechanics.py -k seat_regression
```

[These inputs](seat-regressions.json) came from generated M-D games and
local team comparisons. They contain packed teams, ordered matchups and
seeds. Each game draws a 16-byte battle seed followed by legal action pairs
from the same Python random stream. The pinned Showdown replay supplies
independent requests and events for both sides. For a trapped switch, verify
the rejected order, error position, revised request and both decisions.
Keep these games out of future blind sets.

### Flash Fire discrepancy

See the [root cause, standalone reproducer and upstream fix](flash-fire.md)
for the comparison with Pikapro PR #3.

Run the focused cases with the following command.

```bash
uv run pytest -q -m migration tests/migration/test_mechanics.py -k 'flash or 13021'
```

The [Champions Flash Fire change](https://github.com/smogon/pokemon-showdown/commit/412331b93fce9a8d4d1678a7eca0279de6df6661)
matters in two ways at Showdown `992df22` versus Pikapro 0.3.0.

* Single-target and spread attacks trigger a visible Flash Fire start event
  missing in the 0.3.0 release wheel. Seeds 13021, 13024, 13027, 13055, 13065, 13070, 13084
  and 13093 diverge in the next categorical observation.
* After Arcanine activates Houndoom's Flash Fire, Alakazam uses Calm Mind
  or Skill Swap before Houndoom attacks. The same critical Flamethrower leaves
  Arcanine at 50/197 HP in both Showdown runs. The release wheel leaves 50/197 with
  Calm Mind and 98/197 with Skill Swap. Check exact defender HP before the
  earlier observation divergence can mask this failure.

The pinned upstream revision passes these regressions. Keep the same checks when upgrading.
Further cases to investigate include Illusion breaking during a pivot,
Transform copying a changed moveset, Commander releasing Tatsugiri mid-turn
and a natural simultaneous final KO.

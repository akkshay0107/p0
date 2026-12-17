# Public replay reference

The eight [M-D logs](../../fixtures/replays/series/) are spectator channels from pinned
Showdown 992df22. The parent, game number, IDs and upload times are local fixture
metadata. They group consecutive games to two wins with unchanged teams. These
are development fixtures, separate from any evaluation holdout.

Use the team builder and random order selection in [test_mechanics.py](../test_mechanics.py).
Use ZOROARK from test_requests.py. In each row the first pair starts team one
and the second pair starts team two. Replay the orders with the Sodium seed
from the first 16 bytes drawn by Python random.Random(seed), validation enabled
and spectator output requested in [showdown.cjs](../showdown.cjs). Capture only the
third stream. Two native tracking discrepancies on local-1 are regression tests.

| Parent | Team one | Team two | Seeds in game order |
| --- | --- | --- | --- |
| local-0 | GOLD, CHOMP | ZOROARK, GIRAFFE | 13121401–02 |
| local-1 | ZOROARK, INDEEDEE | MILO, BIRD | 13121411–13 |
| local-2 | GRASS, INCIN | TEA, FISH | 13121421–23 |

[replay.npz](replay.npz) contains every tensor from the three shards written by
p0 5166934 with the M-D resources and empty usage priors. Each key is the first
replay ID in the series, an underscore and the tensor name. To inspect the
reference, use that revision's src on PYTHONPATH in a fresh process, verify
p0.__file__, call compile_payloads on the sorted JSON bodies, then write_tensor_shards
in a temporary directory. Load each manifest entry with torch.load(weights_only=True)
and compare its tensors. Keep the reference fixed. Check the first differing seat,
decision and field, including final views used for subsequent games.

In local-1 game 3, the second Zoroark reveal restored an obsolete Indeedee-F
display in 5166934. The comparison checks the historical values before applying
the public evidence to an in-memory copy at p2's turn 10 decision (58, row 8)
and final view (5, row 7). Psychic Seed was consumed on turn 2. Follow Me has
19/20 PP and Psychic has 9/12 after two uses, one into Pressure. Native fallback
stats retain the preview estimate because Zoroark's Flamethrower does not belong
to Indeedee-F. The frozen archive and the replay stat comparisons are unchanged.

The three complete series contain 155 decisions, including 36 exact, 117 partial
and two unknown labels. Seed 0 assigns local-1 to train, local-2 to validation
and local-0 to test. These examples test compatibility and chronology. They do
not measure playing strength or coverage of remote replay formats.

## Paired protocol cases

[public-games.json](public-games.json) stores teams, seeds and accepted orders
for five complete games. Showdown validates the teams and produces the two
private streams and a spectator stream. Only the spectator stream enters
reconstruction. The private requests establish submitted orders, including
orders hidden by flinches and KOs. The [mechanics tests](../test_replay_mechanics.py)
check these cases through the end of the game.

- Two identical observed leads diverge when Fake Out breaks Illusion in one
  game. The owner's preview labels differ, while the earlier opponent inputs
  must match. A third disguise pivots out, returns and loses Illusion.
- Ditto copies Farigiraf, uses its second move and switches out. Both seats
  must see the copied moves and PP, then Ditto's own moves again.
- Commander forces a pass. A KO interrupts the next submission. A replacement
  precedes Tatsugiri's return to choosing moves. Both opposing attacks on the
  opening turn allow three submitted targets each. Nine candidates fit a cap of
  nine, while a cap of eight produces an empty candidate list and no policy loss.
  A separate synthetic missing-target case has 319 joint possibilities and
  exercises the production default of 256.

[public-decisions.json.gz](public-decisions.json.gz) is gzip-compressed JSON from
p0 5166934. Keys 0–6 address [showdown.json](showdown.json) in file order. The
other keys name the five scripted games. For each game, request spectator output,
compile that public log alone under the M-D Bo3 format with players Alice and Bob,
and compare each seat's ordered DecisionRecord.to_dict() values. Across 345
decisions the reference has 102 exact, 236 partial and seven unknown labels.
The test also checks confidence, tags, candidate order and both line boundaries.
Agreement establishes compatibility. The separate checks against submitted
choices and controlled alternatives test whether the evidence is justified.

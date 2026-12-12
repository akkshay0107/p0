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

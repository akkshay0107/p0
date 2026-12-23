#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

FORMAT=gen9championsvgc2026regmd

# Pass the month to the spread step only when one was given.
MONTH=()
if [[ $# -eq 2 && $1 == --usage-month && $2 =~ ^[0-9]{4}-(0[1-9]|1[0-2])$ ]]; then
    MONTH=(--month "$2")
elif (( $# )); then
    printf 'Usage: bash scripts/init-data.sh [--usage-month YYYY-MM]\n' >&2
    exit 2
fi

EXPECTED=$(git ls-tree HEAD pokemon-showdown | awk '$1 == "160000" {print $3}')
if [[ -z "$EXPECTED" || ! -f pokemon-showdown/.git ]]; then
    echo "Initialize the pinned submodule: git submodule update --init --recursive" >&2
    exit 1
fi
REVISION=$(git -C pokemon-showdown rev-parse HEAD)
if [[ "$REVISION" != "$EXPECTED" ]] || [[ -n "$(git -C pokemon-showdown status --porcelain --untracked-files=no)" ]]; then
    echo "Showdown must be a clean checkout at the committed gitlink $EXPECTED." >&2
    exit 1
fi

npm --prefix pokemon-showdown ci --include=dev --no-audit --no-fund
npm --prefix pokemon-showdown run build
node scripts/dump_champions_dex.js "$FORMAT" "$REVISION" --check

mkdir -p data
node scripts/dump_champions_dex.js "$FORMAT" "$REVISION"
uv run python -m p0.model.build_vocab
uv run python -m p0.teams.build_spreads ${MONTH[@]+"${MONTH[@]}"}
node scripts/generate_showdown_raw_inventory.js
uv run python scripts/generate_replay_protocol_contract.py
uv run python scripts/validate_resources.py
printf 'Resource initialization complete.\n'

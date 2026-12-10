#!/bin/bash
# Crash appendix (out-of-sample test, 2026-10-13 -> fetch date), after jobs/reproduce_fullhistory.sh.
#
# 1. Data to date (needs The Graph key, as jobs/fetch_universe.py):
#      python jobs/fetch_universe.py --start 2023-01-27 --out-dir data/AAVE_full_<fetchtag>
# 2. Secondary row: re-fit INCLUDING the crash, on the full panel 2023-01-28 -> fetch date, with the
#    headline pipeline (calibrate_btc_eth.py --merged + build_benchmark_params.py) in a temp copy,
#    so results/ is not touched. The frozen (pre-crash) fit is the test; the re-fit is reported only
#    as a secondary row.
# 3. jobs/crash_oos.py on the frozen full-history fit, with the re-fit attached.
#
# Usage: bash jobs/crash_oos.sh [FH_TAG=20261204] [FETCH_TAG=20261203]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FH_TAG="${1:-20261204}"; FETCH_TAG="${2:-20261203}"
PY=(${PYTHON:-$ROOT/.venv/bin/python})
DATA="$ROOT/data/AAVE_full_$FETCH_TAG"
FH="$ROOT/results/fullhistory_$FH_TAG"
PANEL="$DATA/merged_wbtc_weth_4h_to$FETCH_TAG.parquet"
END="$("${PY[@]}" -c "import pandas as pd; h=pd.read_parquet('$DATA/hourly_wbtc.parquet'); print(h.index[-1].tz_convert(None).floor('4h'))")"
"${PY[@]}" "$ROOT/jobs/build_full_4h.py" --data-dir "$DATA" --end "$END" --out "$PANEL"

W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
cp -R "$ROOT/optimal_long_short" "$ROOT/jobs" "$ROOT/results" "$W/"
mkdir -p "$W/latex" "$W/data/AAVE"
for f in "$ROOT"/data/AAVE/*; do ln -s "$f" "$W/data/AAVE/$(basename "$f")"; done
rm -f "$W/data/AAVE/merged_wbtc_weth_4h.parquet"; ln -s "$PANEL" "$W/data/AAVE/merged_wbtc_weth_4h.parquet"
ln -s "$ROOT/data/AAVE_full" "$W/data/AAVE_full"
(cd "$W" && PYTHONPATH="$W" "${PY[@]}" jobs/calibrate_btc_eth.py --merged > "$FH/logs/refit_to$FETCH_TAG.log" 2>&1 &&
 PYTHONPATH="$W" "${PY[@]}" jobs/build_benchmark_params.py >> "$FH/logs/refit_to$FETCH_TAG.log" 2>&1)
cp "$W/results/params_WBTC_WETH_headline.json" "$FH/params_refit_to${FETCH_TAG}_fit.json"
cp "$W/results/params_WBTC_WETH_benchmark.json" "$FH/params_refit_to${FETCH_TAG}_benchmark.json"

"${PY[@]}" "$ROOT/jobs/crash_oos.py" --fh-dir "$FH" --data-dir "$DATA" \
  --refit "$FH/params_refit_to${FETCH_TAG}_benchmark.json" | tee "$FH/logs/crash_oos.log"

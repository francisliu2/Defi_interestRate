#!/bin/bash
# Full-history re-run of every headline-dependent table and figure (stage 1 of the headline swap,
# requested 3 Dec 2026): the headline calibration window 2026-03-17 -> 2026-08-04 (140 days) is
# replaced by the full Aave v3 history 2023-01-28 -> 2026-10-13 (3.7 years, 4-hour bars,
# stale-aware panel from jobs/build_full_4h.py).
#
# Runs in a copy of the repository (like jobs/run_merged_benchmark.sh) in which
#   data/AAVE/merged_wbtc_weth_4h.parquet -> the full-history panel, and
#   data/AAVE/hourly_*.parquet            -> data/AAVE_full/hourly_*.parquet,
# so nothing in results/ or latex/ is overwritten. Outputs are collected into
# results/fullhistory_<tag>/ (figures in results/fullhistory_<tag>/figures/).
#
# Jobs whose outputs do NOT depend on the headline window are not re-run; their stored results
# already use the full history: realised replay and pooled test (Table 8, §8.5), rolling
# out-of-sample backtests (Tables 12, 15), Chainlink validation and Brier decomposition (App. C),
# the daily-full and 2024-onward calibrations (Table 11; only the headline rows are recomputed
# by jobs/horizon_headline_rows.py), the model-free break-even (nonparametric_benchmarks.json).
#
# Usage: bash jobs/reproduce_fullhistory.sh [TAG] [BOOT_B] [BOOT_STARTS]
#   defaults TAG=20261204, BOOT_B=200, BOOT_STARTS=8;  BOOT_B=0 skips the bootstrap.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-20261204}"; BOOT_B="${2:-200}"; BOOT_STARTS="${3:-8}"
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then PYTHON="$ROOT/.venv/bin/python"
  else PYTHON="uv run --project $ROOT python"; fi
fi
export PYTHON
PY=($PYTHON)
OUT="$ROOT/results/fullhistory_$TAG"
W="${A3_RUN_DIR:-$(mktemp -d)}"
mkdir -p "$W" "$OUT/figures" "$OUT/logs"
echo "run copy: $W -> outputs: $OUT"

"${PY[@]}" "$ROOT/jobs/build_full_4h.py"     # data/AAVE_full/merged_wbtc_weth_4h_full.parquet

rm -rf "$W/optimal_long_short" "$W/jobs" "$W/results" "$W/latex" "$W/data"
cp -R "$ROOT/optimal_long_short" "$ROOT/jobs" "$ROOT/results" "$W/"
mkdir -p "$W/latex" "$W/data/AAVE"
cp "$ROOT"/latex/*.pdf "$W/latex/" 2>/dev/null || true
for d in "$ROOT"/data/*; do [[ "$(basename "$d")" == AAVE ]] || ln -s "$d" "$W/data/$(basename "$d")"; done
for f in "$ROOT"/data/AAVE/*; do ln -s "$f" "$W/data/AAVE/$(basename "$f")"; done
rm -f "$W/data/AAVE/merged_wbtc_weth_4h.parquet" "$W"/data/AAVE/hourly_*.parquet
ln -s "$ROOT/data/AAVE_full/merged_wbtc_weth_4h_full.parquet" "$W/data/AAVE/merged_wbtc_weth_4h.parquet"
for f in "$ROOT"/data/AAVE_full/hourly_*.parquet; do ln -s "$f" "$W/data/AAVE/$(basename "$f")"; done
[[ -f "$ROOT/.env" ]] && ln -sf "$ROOT/.env" "$W/.env"

cd "$W"
export PYTHONPATH="$W"
touch "$W/.stamp"
export A3_REGIME_WINDOW="2023-01-28 00:00:00,2026-10-13 08:00:00"
run() { local j="$1"; shift; echo "== $j $* ($(date +%H:%M))"; "${PY[@]}" -u "jobs/$j.py" "$@" > "$OUT/logs/$j.log" 2>&1; }

run calibrate_btc_eth --merged           # Table 1 fit
run build_benchmark_params               # Table 1 drifts
run horizon_headline_rows                # Table 11 headline rows, tail risk, crossing
bash jobs/run_merged_benchmark.sh > "$OUT/logs/run_merged_benchmark.log" 2>&1   # Tables 3-5, 17, Fig 1
run breakeven_drift                      # Table 7, Figure 2
run merged_table_extras                  # Tables 3, 4, 6 extra columns
run talbot_root_check
run decision_rules                       # Table 6
run threshold_sensitivity                # Table 18
run partial_liquidation_gap              # Remark 1
run kappa_stress                         # Table 10
run common_jumps_calibration             # Tables 13-14
run common_jumps_tables
run rebalancing_policies                 # §8.3, Figure 3
run fig_slides_merged                    # slide figures
run model_comparison || true             # GBM/Merton/Kou spread comparison (not in the paper's tables)
if [[ "$BOOT_B" != "0" ]]; then run bootstrap_se "$BOOT_B" "$BOOT_STARTS" 7; fi   # Table 9

# collect every file the run changed
cd "$W/results"
find . -type f -newer "$W/.stamp" ! -path './fullhistory_*' -print0 |
  while IFS= read -r -d '' f; do mkdir -p "$OUT/$(dirname "$f")"; cp "$f" "$OUT/$f"; done
find "$W/latex" -name '*.pdf' -newer "$W/.stamp" -exec cp {} "$OUT/figures/" \;
echo "done: $OUT"

#!/bin/bash
# Regenerate every table and figure of latex/optimal_long_short_merged.tex, then compile it.
#
# Inputs: data/AAVE (headline window) and data/AAVE_full (full history). Fetch them first with
#   uv run python jobs/fetch_universe.py --start 2023-01-27 --out-dir data/AAVE_full
# (needs a The Graph API key; see README "Data provenance"). Network access is also needed
# once for the reserve-parameter history (public Ethereum RPC).
#
# Usage: bash jobs/reproduce_merged_paper.sh [--skip-bootstrap]     (several hours in total)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# the uv-locked environment (uv sync --locked) unless PYTHON is set
if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x .venv/bin/python ]]; then PYTHON=.venv/bin/python
  elif command -v uv >/dev/null; then PYTHON="uv run python"
  else echo "no .venv and no uv: run 'uv sync --locked' or set PYTHON" >&2; exit 1; fi
fi
case "$PYTHON" in /*|uv\ *) ;; *) PYTHON="$ROOT/$PYTHON" ;; esac   # absolute, for sub-scripts
export PYTHON
PY=($PYTHON)
run() { echo "== $*"; "${PY[@]}" "$@"; }

run jobs/build_merged_4h.py
run jobs/calibrate_btc_eth.py --merged                 # Table 2 fit -> results/params_WBTC_WETH_headline.json
run jobs/build_benchmark_params.py                     # Table 2 drifts
bash jobs/run_merged_benchmark.sh                      # Tables 3-5, 13, Figure 1, log-wealth check
run jobs/merged_table_extras.py                        # added columns of Tables 3, 5, 6
run jobs/talbot_root_check.py                          # §5 root classification check
run jobs/breakeven_drift.py                            # Table 7, Figure 2
run jobs/decision_rules.py                             # Table 6
run jobs/fetch_reserve_config_history.py               # on-chain reserve parameters
run jobs/realised_backtest.py                          # Table 8
run jobs/realised_backtest.py --params current         # §8.4 comparison
run jobs/realised_pooled_test.py                       # §8.5 pooled test, CE counts
run jobs/fig_realised_backtest.py                      # Figure 3
run jobs/threshold_sensitivity.py                      # Table 14
run jobs/partial_liquidation_gap.py                    # Remark on the liquidation convention
if [[ "${1:-}" != "--skip-bootstrap" ]]; then
  run jobs/bootstrap_se.py                             # Table 9 (slow)
fi
run jobs/horizon_analysis.py                           # Tables 10, 12
run jobs/rolling_backtest.py                           # Table 11
run jobs/backtest_bias.py
run jobs/rolling_backtest_monitoring.py               # Appendix C monitoring split
run jobs/fetch_chainlink_history.py                    # Chainlink feeds Aave liquidates on (network)
run jobs/chainlink_validation.py                       # Appendix C oracle validation
run jobs/fetch_cex_stress.py                           # crash-window exchange data (network)
run jobs/kappa_stress.py                               # anchor and moment-penalty sensitivity, crash windows
run jobs/common_jumps_calibration.py                   # Appendix D: fits without the moment penalty, common jumps
run jobs/rolling_backtest_common.py                    # out-of-sample test of those fits
run jobs/brier_decomposition.py                        # Brier decomposition, reliability diagram
run jobs/nonparametric_benchmarks.py                    # model-free break-even CI; block-bootstrap predictor
run jobs/rebalancing_policies.py                       # §8.3, Figure 3 (rebalanced books)
run jobs/fig_slides_merged.py                          # slide figures

cd latex
for doc in optimal_long_short_merged optimal_long_short_merged_slides; do
  pdflatex -interaction=nonstopmode "$doc.tex" >/dev/null
  bibtex "$doc" >/dev/null || true
  pdflatex -interaction=nonstopmode "$doc.tex" >/dev/null
  pdflatex -interaction=nonstopmode "$doc.tex" >/dev/null
  echo "compiled $doc.pdf"
done

# Results: which file backs which number

The current paper is `latex/optimal_long_short_merged.tex`. Its tables and figures come
from the files below. `bash jobs/reproduce_merged_paper.sh` regenerates all of them.

| Paper item | File | Produced by |
|---|---|---|
| Remark 1 (full vs partial liquidation) | `partial_liquidation_gap.json` | `jobs/partial_liquidation_gap.py` |
| Table 1 (benchmark parameters, §3.2) | `params_WBTC_WETH_headline.json` (fit), `params_WBTC_WETH_benchmark.json` (sample drifts) | `jobs/calibrate_btc_eth.py --merged`, `jobs/build_benchmark_params.py` |
| §5 root classification on the Talbot contour | `talbot_root_check.json` | `jobs/talbot_root_check.py` |
| Table 3 (overshoot) | `merged/revision_moderate.json`; conditional column in `merged/table_extras.json` | `jobs/run_merged_benchmark.sh`; `jobs/merged_table_extras.py` |
| §6.5 log-wealth check | `merged/kelly.log` | `jobs/run_merged_benchmark.sh` |
| Table 4 (Laplace vs MC; unconditional wealth) | `merged/a1_results_row.json`, `merged/numerical.log`; `merged/table_extras.json` | `jobs/run_merged_benchmark.sh`; `jobs/merged_table_extras.py` |
| Table 5 (MC convergence) | `merged/mc_convergence.json` | `jobs/run_merged_benchmark.sh` |
| Figure 1 (sensitivity) | `../latex/fig_sensitivity_merged.pdf` | `jobs/sensitivity_analysis.py` |
| Table 6 (decision rules) | `decision_rules.json`, `breakeven_drift.json`, `merged/table_extras.json` | `jobs/decision_rules.py`, `jobs/breakeven_drift.py`, `jobs/merged_table_extras.py` |
| Table 7, Figure 2 (break-even drift, posteriors) | `breakeven_drift.json` | `jobs/breakeven_drift.py` |
| Section 8.3, Figure 3 (rebalanced books) | `rebalancing_policies.json`, `../latex/fig_rebalancing.pdf` | `jobs/rebalancing_policies.py` |
| Table 8, Figure 4 (realised backtest) | `realised_backtest.json`, `realised_backtest_pairs.csv`; reserve parameters `reserve_config_history.csv` | `jobs/fetch_reserve_config_history.py`, `jobs/realised_backtest.py`, `jobs/fig_realised_backtest.py` |
| §8.5 pooled (Driscoll–Kraay, block bootstrap) test and CE counts | `realised_pooled_test.json` | `jobs/realised_pooled_test.py` |
| §8.5 comparison with today's constant parameters | `realised_backtest_current_params*.{json,csv}` | `jobs/realised_backtest.py --params current` |
| Table 9 (bootstrap) | `bootstrap_se.json` | `jobs/bootstrap_se.py` |
| Table 10 (anchor and moment-penalty sensitivity, crash windows) | `kappa_stress.json`; data `data/cex_stress/` | `jobs/fetch_cex_stress.py`, `jobs/kappa_stress.py` |
| Table 11 (full-history calibrations) | `horizon_analysis.json` | `jobs/horizon_analysis.py` |
| Appendix C Chainlink validation | `chainlink_validation.json`; data `data/chainlink/` | `jobs/fetch_chainlink_history.py`, `jobs/chainlink_validation.py` |
| Table 12 (out-of-sample liquidation backtest) | `rolling_backtest.json`, `rolling_backtest_bias.json`; monitoring split `rolling_backtest_monitoring.json` | `jobs/rolling_backtest.py`, `jobs/backtest_bias.py`, `jobs/rolling_backtest_monitoring.py` |
| Appendix C Brier decomposition; reliability diagram (slides) | `brier_decomposition.json`, `../latex/fig_reliability.pdf` | `jobs/brier_decomposition.py` |
| Tables 13–14 (the moment penalty and common jumps: ECF-only vs paper vs common-jump fits; Tables 6–7 under them) | `common_jumps.json`, `common_jumps_tables.json` | `jobs/common_jumps_calibration.py`, `jobs/common_jumps_tables.py` |
| Table 15 (out of sample: ECF-only and common-jump predictors against the paper's) | `rolling_backtest_common.json` | `jobs/rolling_backtest_common.py` |
| Section 8.2 model-free break-even (bootstrap CI, by year); Table 15 block-bootstrap row | `nonparametric_benchmarks.json` | `jobs/nonparametric_benchmarks.py` |
| Table 16 (cross-section) | `pair_cross_section_daily.csv` | `jobs/horizon_analysis.py` |
| Table 17 (regime switching) | `merged/regime_calibrated.json` | `jobs/run_merged_benchmark.sh` |
| Table 18 (threshold changes) | `threshold_sensitivity.json` | `jobs/threshold_sensitivity.py` |

Numbering is that of the compiled paper (38 pages); Table 2 holds definitions only.

Since 2026-11-11 the paper's estimator (`calibrate_ecf`) carries a second-moment penalty
(`moment_weight=1`, Appendix B). In `common_jumps*.json` and `rolling_backtest_common.json`,
`paper_independent` / `paper` is that fit, `ecf_independent` is the same fit without the penalty
(the Appendix D diagnostic), and `ecf_common` / `moments_common` add common jumps without / with it.

## Files that do not back the merged paper

- `a1_results_row.json`, `mc_convergence.json`, `revision_moderate.json`, `regime_calibrated.json`,
  `kelly.json` at this level: the same jobs run on the headline calibration's ECF drift
  normalizers. They back the earlier draft `latex/optimal_long_short_local.tex`; the merged
  paper's versions are in `merged/`.
- `task4_numbers.json`, `recalib_extended*.json`: superseded capped-grid sizing of the earlier draft.
- `params_WBTC_WETH.json`, `params_empirical_showcase.json` and the other calibration files from
  `jobs/calibrate_eth_btc.py`: the coauthor's calibration (Feb–May 2026, EWM drift construction),
  used by `latex/optimal_long_short.tex` and notebooks 01–04.

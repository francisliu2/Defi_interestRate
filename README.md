# DeFi Long-Short Liquidation Risk

This repository studies leveraged long-short positions on AAVE using a
bivariate Kou jump-diffusion model.  The current empirical workflow calibrates
WETH/WBTC dynamics from AAVE v3 Ethereum on-chain data, evaluates both possible
role assignments with the applicable AAVE carry, and uses the assignment with
the larger positive empirical-mu spread.  It then uses a
Laplace-resolvent method to compute liquidation probabilities, killed payoff
moments, and conditional surviving-path moments over admissible initial health
factors.

The primary contribution is the evaluation engine: survival probabilities and
killed payoff moments under a ratio barrier. Initial health-buffer sizing is a
stylized, objective-specific application of those outputs, not a universal
optimal-leverage rule or a protocol-level trading strategy.

## Merged paper (current)

`latex/optimal_long_short_merged.tex` (slides: `latex/optimal_long_short_merged_slides.tex`)
merges the killed-moment paper (`latex/optimal_long_short.tex`, Sections 2-5 and
Appendix A) with liquidation recovery, the overshoot law and bad debt, expected log wealth,
decision rules, the break-even drift and a realised 37-pair backtest. The earlier extended
version is kept as `latex/optimal_long_short_local.tex`.

The merged paper's calibration is `results/params_WBTC_WETH_headline.json` (penalised ECF,
840 four-hour WBTC/WETH returns, `jobs/calibrate_btc_eth.py --merged` with
`jobs/build_merged_4h.py`). Its benchmark keeps the drift outside the fit:
`jobs/build_benchmark_params.py` writes `results/params_WBTC_WETH_benchmark.json` (fitted
shape parameters, sample drifts including Aave rates).

```bash
uv run bash jobs/run_merged_benchmark.sh      # Sections 6-7, Table 17; outputs in results/merged/ (~50 min)
uv run python jobs/decision_rules.py          # Table 6
uv run python jobs/breakeven_drift.py         # Table 7, Figure 2, posteriors
uv run python jobs/fetch_reserve_config_history.py   # on-chain LT/LTV/bonus history -> results/reserve_config_history.csv
uv run python jobs/realised_backtest.py       # Table 8, historical reserve parameters (needs data/AAVE_full)
uv run python jobs/threshold_sensitivity.py   # Appendix E.5, Table 18 (governance changes of the threshold)
uv run python jobs/rebalancing_policies.py   # Section 8.3, Figure 3 (rebalanced books)
uv run python jobs/fig_realised_backtest.py   # Figure 4
uv run python jobs/horizon_analysis.py        # Appendix C (full history)
uv run python jobs/rolling_backtest.py && uv run python jobs/backtest_bias.py   # Table 12
uv run python jobs/bootstrap_se.py            # Table 9
```

`data/AAVE_full/` (full Aave v3 history, not committed) is fetched with
`uv run python jobs/fetch_universe.py --start 2023-01-27 --out-dir data/AAVE_full`
(needs a The Graph API key). Notebooks 05-06 follow the merged paper.

### Data provenance

| Folder | Content | Source | Pulled |
|---|---|---|---|
| `data/AAVE/` | hourly reserve snapshots, 12 reserves, 2025-01-01 to 2026-08-20; `merged_wbtc_weth_4h.parquet` (840 four-hour WBTC/WETH returns, 2026-03-17 to 2026-08-04) | Messari-schema Aave v3 Ethereum subgraph `JCNWRypm7FYwV8fx5HhzZPSFaMxgkPuw4TnR3Gpi81zk`, entity `marketHourlySnapshots`, via `optimal_long_short/aave_hourly.py`; panel built by `jobs/build_merged_4h.py` | 2026-08-04 (panel), 2026-08-20 (snapshots) |
| `data/AAVE_full/` | the same 12 reserves, 2023-01-27 to 2026-10-13, with `n_snapshots` (0 = hour forward-filled, no market activity) | same subgraph, `jobs/fetch_universe.py --start 2023-01-27 --out-dir data/AAVE_full` | 2026-10-13 |
| `data/*/reserve_configs_v3_eth.csv` | current LTV, liquidation threshold, bonus, rate-curve parameters | official Aave v3 subgraph `Cd2gEDVeqnjBn1hSeqFMitw8Q1iiyV9FYUZkLNRcL87g` | with the snapshots |
| `results/reserve_config_history.csv` | every `CollateralConfigurationChanged` event (LTV, threshold, bonus) since deployment | on-chain logs of the PoolConfigurator resolved from PoolAddressesProvider `0x2f39d218133afab8f2b819b1066c7e434ad94e9e`, public archive RPC | 2026-10-19 |

Prices are oracle-implied: `TVL_USD / (token_balance / 10**decimals)` per reserve and hour, i.e.
the protocol's own USD valuation of the reserve. Hours without a snapshot carry the last real
price (`optimal_long_short/full_history.py` marks them stale). The subgraph needs a The Graph API
key in `.env` (`GRAPH_API_KEY`); the raw data are not committed (about 40 MB).

The environment is pinned by `uv.lock` and `.python-version` (Python 3.12):
`uv sync --locked`, then `bash jobs/reproduce_merged_paper.sh` regenerates every table and figure
and compiles the paper and slides. `results/README.md` maps each table and figure to its file.

The project has two main parts:

- `aave-ts/`: TypeScript data fetcher for AAVE v3 Ethereum market/history data.
- `optimal_long_short/`: Python model, calibration, moments, simulation, and job runners.

The `jobs/` directory contains thin entry-point scripts only. Implementation
lives in the responsibility-specific subpackages under `optimal_long_short/`.

## Repository Layout

```text
.
|-- aave-ts/                       # AAVE v3 Ethereum data fetcher
|   |-- src/run.ts                 # TypeScript CLI entry point
|   `-- data/AAVE/                 # Parquet history files and manifest.csv
|-- jobs/                          # Current paper result-generation scripts
|   `-- legacy_jobs/               # Jobs unused by the current paper and note
|-- optimal_long_short/            # Core Python package
|   |-- calibration/               # Reusable ECF calibration and bootstrap services
|   |-- laplace/                   # Inversion, roots, resolvents, and diagnostics
|   |-- model/                     # Parameters, dynamics, drift service, strategy, sizing, moments, and reports
|   |-- monte_carlo/               # Simulation engine
|   |-- strategy/                  # Colleague research assets
|   |-- utils/helpers.py           # Shared serialization and analysis helpers
|   |-- recovery.py, overshoot_recovery.py   # Liquidation recovery, exact jump overshoot
|   |-- kelly.py                   # Overshoot law, bad debt, semi-analytic E[log W_T]
|   |-- carry.py, rate_curve.py, regime_switching.py, screen.py   # Carry, rate regimes, cross-section
|   |-- drift_bayes.py, barbell.py # Sizing grid (legacy) and barbell legs
|   |-- full_history.py            # Stale-aware pair panels from the full hourly history
|   `-- aave_hourly.py             # Aave v3 hourly reserve fetcher (The Graph)
|-- latex/                         # Paper and generated figures
|-- results/                       # Calibrated parameter JSON and reports
|-- pyproject.toml                 # Package metadata and dependency declarations
`-- uv.lock                        # Reproducible Python dependency lock
```

## Setup

Install [uv](https://docs.astral.sh/uv/) and create the locked development
environment from the repository root:

```bash
uv sync --locked
```

uv creates and manages `.venv` automatically. Run Python, tests, and jobs
through `uv run`; no manual activation is required:

```bash
uv run python -m jobs.<job_name>
uv run pytest
```

When dependencies change, use `uv add <package>` for runtime dependencies or
`uv add --dev <package>` for development tools, then commit both
`pyproject.toml` and `uv.lock`. CI and reproducible local runs should use
`uv sync --locked`; a runtime-only environment can use
`uv sync --locked --no-dev`.

AAVE TypeScript fetcher:

```bash
cd aave-ts
cp .env.example .env   # set RPC_URL
npm install
```

See [aave-ts/README.md](aave-ts/README.md) for the full fetcher CLI, persistence
schema, supported frequencies, and RPC notes.

## Data Workflow

Fetch aligned AAVE history first.  For free-tier RPC endpoints, keep
concurrency low and use moderate history frequency:

```bash
cd aave-ts
npm run run -- --mode=history --assets=WETH,WBTC --days=90 --frequency=6h
```

History fetches are persisted by default to:

```text
aave-ts/data/AAVE/hist_<id>.parquet
aave-ts/data/AAVE/manifest.csv
```

The manifest records fetch parameters, realized block/date ranges, frequency,
asset, chain, RPC host hash, and the parquet ID.  When multiple assets are
passed in a single history fetch, the TypeScript fetcher uses the same target
block schedule across assets, so WETH/WBTC rows can be aligned by block.

## Empirical Calibration

The main empirical calibration selects the long/short orientation between WETH
and WBTC from the empirical price-growth exponents:

```bash
uv run ols-calibrate
```

This reads the latest WBTC and WETH rows from `aave-ts/data/AAVE/manifest.csv`,
merges their parquet data by block, and computes log returns. It estimates a
causal exponentially weighted mean (EWM) with a one-month half-life and
subtracts the lagged EWM mean once from each observed log-return increment. The
resulting residual increments are passed directly to a shape-only empirical
characteristic function (ECF) fit for the bivariate Kou diffusion, jump, and
dependence parameters; no additional sample demeaning is applied. The residual
expected log-return drifts are fixed at zero as a population model restriction.

For each asset, a carry-free empirical price-growth exponent combines the
endpoint EWM log-return trend with the shape-implied residual price-growth
correction.  Because financing depends on the assigned role, the workflow then
evaluates both ordered role assignments after adding the applicable AAVE supply
rate to the candidate long leg and borrowing rate to the candidate short leg.
It selects the assignment with the larger positive long-minus-short empirical
mu spread.

Outputs:

```text
results/params_empirical_showcase.json
results/params_<LONG>_<SHORT>.json
latex/fig_ecf_empirical.pdf
latex/fig_price_ewm_overlay.pdf
```

The saved JSON includes:

- the selected long/short orientation and its selection inputs
- final empirical parameters in long-then-short order for downstream analysis
- shape-only residual parameters before EWM trends and AAVE carry are added
- the selected collateral asset's terminal-block constraints (`b`, maximum LTV,
  `h0_min`, `H0_min`)
- last aligned prices in the selected asset order
- EWM preprocessing and drift-component diagnostics

## Drift Convention

`KouParams.mu1` and `KouParams.mu2` are annualized price-growth normalizers:

```text
E[exp(X_i(t))] = exp(mu_i * t)
```

The characteristic function, moment calculations, Laplace-resolvent machinery,
and Monte Carlo simulation use the derived log-process drift:

```text
muX_i = mu_i - 0.5 * sigma_i^2 - lambda_i * E[exp(J_i) - 1]
```

User views should usually be applied to `mu_i` as price-growth views.  Use
`optimal_long_short.model.drift_service.with_muX_drift_view` only when the view is explicitly
stated as a log-process drift.

The showcase does not estimate `mu_i` freely in the high-frequency ECF fit.
Instead, it fixes each residual expected log-return drift at zero and constructs
the final `mu_i` from the endpoint EWM trend, the residual diffusion/jump
correction required by the convention above, and role-specific AAVE carry.  The
EWM trend is a horizon-matched empirical scenario input, not a structural
out-of-sample expected-return estimate.

For the empirical section, define
`g_i = endpoint EWM log mean + role-specific annual carry`.  The downstream
log-price coefficient is `muX_i = g_i - lambda_i E[J_i]`; the diffusion term is
not subtracted from `g_i`.  It has already been included when the stored
price-growth `mu_i` is converted to `muX_i`.

## Paper Result-Generation Jobs

Run from the repository root.

```bash
# Calibrate the data-selected WETH/WBTC orientation from AAVE history
uv run ols-calibrate

# Synthetic shape-only ECF diagnostic used in the calibration note
uv run ols-calibrate-kou

# Semi-analytical / seeded Monte Carlo comparison table
uv run ols-compare-methods

# Health-buffer evaluation-map figure
uv run ols-health-map

# Section 6 log-return-mean spread sensitivity CSV and figure
uv run ols-mean-spread

# Compare explicitly parameterized initial-buffer decision rules
uv run ols-objective-comparison
```

The objective-comparison defaults reproduce
`results/sizing_objective_comparison.csv` on a 200-point health-factor grid.
`health_buffer_evaluation_map.py` loads
`results/params_empirical_showcase.json` by default, including the selected
asset order, calibrated parameters, AAVE constraints, initial prices, and
one-month horizon used in the empirical paper section. Optional drift views can
be passed to the evaluation-map job with `--mu1`, `--mu2`, `--delta-mu1`, and
`--delta-mu2`; asset 1 is the selected long leg and asset 2 the selected short
leg.

Jobs not used to produce a table or figure in the current main paper or
calibration note are retained under `jobs/legacy_jobs/`. The colleague-provided
research assets under `optimal_long_short/strategy/` are intentionally outside
this classification and remain untouched.

Both TeX documents define `\showresultscriptpathsfalse` near the top. Change it
to `\showresultscriptpathstrue` to print the generating script beneath each
numerical table or figure; switch it back to hide those paths for distribution.

## Illustration Notebooks

The executed notebooks in `notebooks/` provide focused package walkthroughs:

- health factor, holdings, and leverage
- survival probability and integer-order moments
- sizing maps, objectives, and drift views
- Kou calibration and spread-direction ECF diagnostics

See `notebooks/README.md` for the notebook index and rerun command.

## Paper

The main paper is:

```text
latex/optimal_long_short.tex
```

Its title is *Optimal Sizing of Leveraged Crypto Long--Short Positions under
Kou Jump-Diffusion via Killed Moments*; DeFi health-buffer sizing is the
application section.

Build it with:

```bash
cd latex
latexmk -pdf -interaction=nonstopmode -halt-on-error optimal_long_short.tex
```

Generated figures used by the paper include:

```text
latex/fig_ecf_empirical.pdf
latex/fig_price_ewm_overlay.pdf
latex/fig_ecf_fit.pdf
latex/fig_sensitivity.pdf
latex/fig_health_buffer_evaluation_map.pdf
```

## Notes

- `jobs/OLD/`, old notebooks, and some packaging metadata still reflect earlier
  Hawkes-oriented experiments.  The current empirical pipeline is the
  AAVE/Kou/Laplace-resolvent workflow described above.
- The current AAVE fetcher defaults to RPC concurrency `1`, suitable for
  free-tier endpoints.
- Historical `eth_call` requires an archive-capable or sufficiently capable RPC
  endpoint.  If a free endpoint fails for older blocks, reduce `--days`, lower
  sample count, or use an archive RPC.

## License

MIT License.  See [LICENSE](LICENSE).

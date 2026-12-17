"""Trace of the model-free Kelly break-even at four-hour vs daily sampling (fix-up item b, 11 Dec).

nu*_hat = nu_hat - margin, margin = -(1/dt) log mean(R2/R1), nu_hat = (1/dt) log(mean R1/mean R2),
as in jobs/realised_backtest.py::realised_breakeven (daily) and
jobs/common_jumps_calibration.py::realised_breakeven (price only, any dt). Variants differ only in
sampling, stale-bar handling, interest and sample period. Writes results/fullhistory_20261204/
breakeven_4h_trace.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optimal_long_short.full_history import hourly_leg  # noqa: E402

DT4, DT1D = 4 / (24 * 365), 1 / 365


def be(R1, R2, dt):
    R1, R2 = np.asarray(R1), np.asarray(R2)
    ok = np.isfinite(R1) & np.isfinite(R2)
    R1, R2 = R1[ok], R2[ok]
    margin = -math.log(np.mean(R2 / R1)) / dt
    nu = math.log(np.mean(R1) / np.mean(R2)) / dt
    x1, x2 = np.log(R1), np.log(R2)
    return {"nu_star_hat": nu - margin, "nu_hat": nu, "n": int(ok.sum()),
            "var1_minus_cov": float((np.var(x1) - np.cov(x1, x2)[0, 1]) / dt)}


out = {}
p = pd.read_parquet(ROOT / "data/AAVE_full/merged_wbtc_weth_4h_full.parquet").set_index("datetime")
g1 = p.close_btc / p.close_btc.shift()
g2 = p.close_eth / p.close_eth.shift()   # NaN wherever either end bar is stale
i1 = np.exp(p.supply_apr_btc / 100 * DT4)
i2 = np.exp(p.variable_borrow_apr_eth / 100 * DT4)
out["4h_staleaware_price_only_full"] = be(g1, g2, DT4)
out["4h_staleaware_with_interest_full"] = be(g1 * i1, g2 * i2, DT4)
m24 = p.index >= "2024-01-01"
out["4h_staleaware_price_only_2024on"] = be(g1[m24], g2[m24], DT4)
out["4h_staleaware_price_only_by_year"] = {str(y): be(g1[p.index.year == y], g2[p.index.year == y], DT4)
                                           for y in (2023, 2024, 2025, 2026)}
# not stale-aware: hourly oracle prices forward-filled, resampled to 4h / daily
a, c = hourly_leg("wbtc"), hourly_leg("weth")
h = pd.DataFrame({"S1": a.price, "S2": c.price, "s1": a.supply_apr, "r2": c.borrow_apr}).ffill().dropna()
for lab, rule, dt in (("4h", "4h", DT4), ("1d", "1D", DT1D)):
    d = h.resample(rule).agg({"S1": "last", "S2": "last", "s1": "mean", "r2": "mean"}).dropna()
    R1 = (d.S1 / d.S1.shift()) * np.exp(d.s1 * dt)
    R2 = (d.S2 / d.S2.shift()) * np.exp(d.r2 * dt)
    out[f"{lab}_ffill_with_interest_full"] = be(R1.iloc[1:], R2.iloc[1:], dt)
    m = d.index >= "2024-01-01"
    out[f"{lab}_ffill_with_interest_2024on"] = be(R1[m].iloc[1:], R2[m].iloc[1:], dt)
    out[f"{lab}_ffill_with_interest_by_year"] = {str(y): be(R1[d.index.year == y].iloc[1:], R2[d.index.year == y].iloc[1:], dt)["nu_star_hat"]
                                                 for y in (2023, 2024, 2025, 2026)}
json.dump(out, open(ROOT / "results/fullhistory_20261204/breakeven_4h_trace.json", "w"), indent=1)
for k, v in out.items():
    print(k, json.dumps(v) if not isinstance(v, dict) or "nu_star_hat" not in v else
          f"nu*={v['nu_star_hat']:+.4f} var1-cov={v['var1_minus_cov']:+.4f} n={v['n']}")

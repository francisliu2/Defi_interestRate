"""Model-free counterparts of the paper's two decision inputs, WBTC/WETH.

1. Kelly break-even. The realised break-even of Section 8.5 (jobs/realised_backtest.realised_breakeven)
   from daily gross returns including interest, nu_hat_star = 365 [log(mean R1 / mean R2) + log mean(R2/R1)],
   with a moving-block bootstrap over days (block 20 days) for its sampling error, over the full
   history, by calendar year and over the windows of Table 7 (headline, 2024 onward).

2. Block-bootstrap liquidation predictor. For each of the 33 months of Table 12, the trailing window
   of four-hourly spread log returns is resampled in blocks (5 days) into 30-day paths, read at the
   same four-hour marks as the realised outcome, so no monitoring conversion is needed. "Carry-only"
   de-means the window's returns and adds the window's net carry, as the Kou carry-only predictor;
   "historical" keeps the window's mean. Scored as in Table 12, with Murphy's decomposition and the
   moving-block bias test of jobs/backtest_bias.py; block lengths of 1 and 10 days are reported
   as sensitivity.

Writes results/nonparametric_benchmarks.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))
from jobs.rolling_backtest import FOUR, MONTHS, Z4, _window  # noqa: E402
from brier_decomposition import murphy  # noqa: E402
from realised_backtest import load_pair  # noqa: E402

H0S = ("0.05", "0.1", "0.15")
BE_BLOCK_DAYS, BE_NBOOT = 20, 5_000
WINDOWS = {"full_history": (None, None), "headline": ("2026-03-17 20:00", "2026-08-04 16:00"),
           "from_2024": ("2024-01-01", None)}
PATH_BARS = 30 * 6                      # 30 days of four-hour bars, as the realised outcome
N_PATHS = 20_000
BLOCK_BARS = {"1d": 6, "5d": 30, "10d": 60}
HEADLINE_BLOCK = "5d"
LOOKBACK_MONTHS = (12, 6)
BIAS_BLOCK, BIAS_B = 3, 20_000
SEED = 7


def daily_gross(df):
    d = df.resample("1D").agg({"S1": "last", "S2": "last", "s1": "mean", "r2": "mean"}).dropna()
    R1 = (d["S1"] / d["S1"].shift()) * np.exp(d["s1"] / 365.0)
    R2 = (d["S2"] / d["S2"].shift()) * np.exp(d["r2"] / 365.0)
    return pd.DataFrame({"R1": R1, "R2": R2}).iloc[1:]


def kelly_be(R1, R2):
    return 365.0 * (math.log(R1.mean() / R2.mean()) + math.log((R2 / R1).mean()))


def block_indices(n, block, n_boot, rng, length=None):
    length = n if length is None else length
    starts = rng.integers(0, n - block + 1, size=(n_boot, math.ceil(length / block)))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :length]


def breakeven_with_ci(g, rng):
    R1, R2 = g["R1"].to_numpy(), g["R2"].to_numpy()
    est = kelly_be(R1, R2)
    idx = block_indices(len(R1), BE_BLOCK_DAYS, BE_NBOOT, rng)
    boot = np.array([kelly_be(R1[i], R2[i]) for i in idx])
    return {"nu_star": est, "se": float(boot.std(ddof=1)),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p_positive": float((boot > 0).mean()), "n_days": int(len(R1)),
            "var1_minus_cov": float(365.0 * (np.var(np.log(R1), ddof=1) - np.cov(np.log(R1), np.log(R2))[0, 1]))}


def predict(x, carry_per_bar, block, rng, carry_only):
    x = x - x.mean() + carry_per_bar if carry_only else x
    idx = block_indices(len(x), block, N_PATHS, rng, PATH_BARS)
    path = np.cumsum(x[idx], axis=1)
    drop = np.minimum(path.min(axis=1), 0.0)
    return {h: float((drop <= -float(h)).mean()) for h in H0S}


def bias_test(p, y, rng):
    d = p - y
    boot = d[block_indices(len(d), BIAS_BLOCK, BIAS_B, rng)].mean(axis=1)
    return {"bias": float(d.mean()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}


def main():
    rng = np.random.default_rng(SEED)
    out = {"config": {"be_block_days": BE_BLOCK_DAYS, "be_n_boot": BE_NBOOT, "path_bars": PATH_BARS,
                      "n_paths": N_PATHS, "block_bars": BLOCK_BARS, "lookback_months": LOOKBACK_MONTHS}}

    g = daily_gross(load_pair("WBTC", "WETH"))
    be = {name: breakeven_with_ci(g.loc[a:b], rng) for name, (a, b) in WINDOWS.items()}
    be["by_year"] = {str(y): breakeven_with_ci(g[g.index.year == y], rng) for y in sorted(set(g.index.year))
                     if (g.index.year == y).sum() >= 90}
    out["kelly_breakeven"] = be
    for k, v in {**{k: v for k, v in be.items() if k != "by_year"}, **be["by_year"]}.items():
        print(f"break-even {k:12s} {v['nu_star']:+.4f}  se {v['se']:.4f}  CI [{v['ci95'][0]:+.4f}, "
              f"{v['ci95'][1]:+.4f}]  P(>0) {v['p_positive']:.3f}  n={v['n_days']}", flush=True)

    outcomes = {str(m.date()): {h: bool(Z4.loc[m:m + pd.Timedelta(days=30)].pipe(
        lambda p: p.min() - p.iloc[0]) <= -float(h)) for h in H0S} for m in MONTHS}
    ref = json.load(open(ROOT / "results/rolling_backtest.json"))
    assert all(outcomes[m][h] == ref["outcomes"][m][h] for m in outcomes for h in H0S)
    preds = {}
    for m in MONTHS:
        for back in LOOKBACK_MONTHS:
            r, bars = _window(FOUR, m - pd.DateOffset(months=back), m)
            x = (r["r1"] - r["r2"]).to_numpy()
            carry = float(bars["supply1"].mean() - bars["borrow2"].mean())
            for bl, nb in BLOCK_BARS.items():
                for var, co in (("carry_only", True), ("historical", False)):
                    key = f"bootstrap_{back}m_{bl}/{var}"
                    preds.setdefault(key, {})[str(m.date())] = predict(x, carry * FOUR.dt_years, nb, rng, co)
    summary = {}
    for key, by_month in preds.items():
        months = sorted(by_month)
        tab = {}
        for h in H0S:
            p = np.array([by_month[m][h] for m in months])
            y = np.array([outcomes[m][h] for m in months], float)
            mu = murphy(p, y)
            tab[h] = {"mean_pred": float(p.mean()), "realised": float(y.mean()), "brier": mu["brier"],
                      "brier_base_rate": float(np.mean((y.mean() - y) ** 2)),
                      "reliability": mu["reliability"], "resolution": mu["resolution"],
                      "bias_test": bias_test(p, y, rng)}
        summary[key] = tab
        print(f"{key:32s} " + "  ".join(
            f"h0={h}: {v['mean_pred']:.3f} vs {v['realised']:.3f} B {v['brier']:.3f}/{v['brier_base_rate']:.3f} "
            f"REL {v['reliability']:.3f} RES {v['resolution']:.3f} "
            f"bias CI [{v['bias_test']['ci95'][0]:+.3f},{v['bias_test']['ci95'][1]:+.3f}]"
            for h, v in tab.items()), flush=True)
    out["oos_summary"] = summary
    out["oos_predictions"] = preds
    json.dump(out, open(ROOT / "results/nonparametric_benchmarks.json", "w"), indent=2)
    print("SAVED results/nonparametric_benchmarks.json")


if __name__ == "__main__":
    main()

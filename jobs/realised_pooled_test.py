"""Cross-sectionally robust test and a mean--variance metric for the realised backtest (M8).

Pair-by-pair Newey--West t-statistics ignore that the 37 pairs share legs (most are long or
short WETH, WBTC or a stablecoin), so their errors are strongly correlated. Here, on the same
replay as jobs/realised_backtest.py (Aave mechanics, historical reserve parameters, no cost,
roll phase 0):

* pooled test: the daily excess log return of the levered over the unlevered book is averaged
  across the pairs live that day; the mean of that series is tested with a Newey--West
  (60-day Bartlett) standard error -- the Driscoll--Kraay estimator for a pooled mean -- and
  with a moving block bootstrap over days (block 30 days), which keeps the cross-pair
  dependence intact;
* certainty equivalent: from month-end equity, CE = 12 (mean R - alpha/2 var R) of monthly
  simple returns, alpha = 0.5, 1, 2; counts pairs whose levered CE exceeds the unlevered one.

Both are reported for all pairs and for the cross-asset pairs (stablecoin pairs excluded).
Writes results/realised_pooled_test.json.
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jobs"))
from realised_backtest import admissible, group, nw_se, pair_inputs, roll_mask, simulate, NW_LAG_DAYS  # noqa: E402

LEVERAGES = [1.25, 1.5, 2.0, 2.5]
HORIZONS = [1, 30, 365, "hold"]
ALPHAS = [0.5, 1.0, 2.0]
BLOCK_DAYS, N_BOOT, SEED = 30, 2_000, 11


def run_pair(args):
    c, d = args
    df, bA, bonA, capA = pair_inputs(c, d, None, "historical")     # same inputs as Table 8
    S1, S2, s1, r2 = (df[k].values for k in ("S1", "S2", "s1", "r2"))
    n = len(df)
    out = {"collateral": c, "debt": d, "group": group(c, d), "series": {}, "ce": {}}
    for H in HORIZONS:
        m = roll_mask(n, 0 if H == "hold" else int(H) * 24, 0)
        e1 = pd.Series(simulate(S1, S2, s1, r2, m, 1.0, bA, bonA, capA, False, 0.0)[0], df.index)
        for L in LEVERAGES:
            if not admissible(capA, L):        # same leverage set as Table 8
                continue
            eL = pd.Series(simulate(S1, S2, s1, r2, m, L, bA, bonA, capA, False, 0.0)[0], df.index)
            dL, d1 = eL.resample("1D").last(), e1.resample("1D").last()
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log(dL).diff() - np.log(d1).diff()
            x = x.replace([np.inf, -np.inf], np.nan).dropna()
            out["series"][f"{H}|{L}"] = {str(k.date()): float(v) for k, v in x.items()}
            mL, m1 = eL.resample("ME").last().pct_change().dropna(), e1.resample("ME").last().pct_change().dropna()
            out["ce"][f"{H}|{L}"] = {str(a): 12 * ((mL.mean() - a / 2 * mL.var()) - (m1.mean() - a / 2 * m1.var()))
                                     for a in ALPHAS}
    return out


def block_bootstrap_se(x, rng):
    n = len(x)
    nb = math.ceil(n / BLOCK_DAYS)
    starts = rng.integers(0, n - BLOCK_DAYS + 1, size=(N_BOOT, nb))
    idx = (starts[:, :, None] + np.arange(BLOCK_DAYS)).reshape(N_BOOT, -1)[:, :n]
    return float(x[idx].mean(axis=1).std(ddof=1))


def main():
    cs = pd.read_csv(ROOT / "results/pair_cross_section_daily.csv")
    tasks = [(r["collateral"], r["debt"]) for _, r in cs.iterrows()]
    with Pool() as pool:
        pairs = pool.map(run_pair, tasks)
    rng = np.random.default_rng(SEED)
    res = {"config": {"leverages": LEVERAGES, "horizons": [str(h) for h in HORIZONS], "alphas": ALPHAS,
                      "nw_lag_days": NW_LAG_DAYS, "block_days": BLOCK_DAYS, "n_boot": N_BOOT}, "rows": {}}
    for subset in ("all", "cross_asset"):
        sel = [p for p in pairs if subset == "all" or p["group"] != "stablecoin"]
        for H in HORIZONS:
            for L in LEVERAGES:
                key = f"{H}|{L}"
                have = [p for p in sel if key in p["series"]]
                if not have:
                    continue
                panel = pd.DataFrame({f"{p['collateral']}/{p['debt']}": pd.Series(p["series"][key])
                                      for p in have})
                avg = panel.mean(axis=1, skipna=True).dropna().to_numpy()
                mean = float(avg.mean()) * 365
                se_dk = nw_se(avg, NW_LAG_DAYS) * 365
                se_bb = block_bootstrap_se(avg, rng) * 365
                ce = {str(a): int(sum(p["ce"][key][str(a)] > 0 for p in have)) for a in ALPHAS}
                res["rows"][f"{subset}|{key}"] = {"n_pairs": len(have), "n_days": len(avg), "mean_excess": mean,
                                                  "se_driscoll_kraay": se_dk, "t_dk": mean / se_dk,
                                                  "se_block_bootstrap": se_bb, "t_bb": mean / se_bb,
                                                  "n_ce_levered_better": ce}
                print(f"{subset:11s} H={H!s:4s} L={L}: n={len(have)} mean {mean:+.4f} t_DK {mean / se_dk:+.2f} "
                      f"t_BB {mean / se_bb:+.2f} | CE better (a=.5,1,2): {ce}", flush=True)
    json.dump(res, open(ROOT / "results/realised_pooled_test.json", "w"), indent=2)
    print("SAVED results/realised_pooled_test.json")


if __name__ == "__main__":
    main()

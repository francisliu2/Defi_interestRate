"""How much of the out-of-sample over-prediction is discrete monitoring? (referee comment M3(c))

The map monitors the barrier continuously; the realised outcome in jobs/rolling_backtest.py is
read from the four-hourly path. For every month and predictor of that backtest (same windows,
same calibration seeds) this job simulates the predicted spread law on a fine grid (eight
sub-steps per four hours) and records crossings both on the fine grid and at the four-hour marks
only. The ratio of the two simulated frequencies converts each continuous-monitoring prediction
into a four-hour-monitoring one, so

    over-prediction = (continuous - four-hourly)  [monitoring]  +  (four-hourly - realised)  [rest].

The recomputed continuous probabilities are checked against results/rolling_backtest.json.
Writes results/rolling_backtest_monitoring.json.
Usage: python jobs/rolling_backtest_monitoring.py [workers=7]
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from jobs.rolling_backtest import (DAILY, FOUR, H0_GRID, MONTHS, T, _calibrate,  # noqa: E402
                                   _p_cross, _window)
from optimal_long_short.model.drift_service import with_price_drift_view  # noqa: E402

H0S = (0.05, 0.10, 0.15)
N_PATHS, SUB, SEED = 20_000, 8, 5
STEP4H = 4.0 / 8760.0


def spread_min(mu, sig, jumps, rng):
    """Running minima of the spread on the fine grid and at the four-hour marks."""
    n4 = int(round(T / STEP4H))
    dt = T / (n4 * SUB)
    z = np.zeros(N_PATHS)
    mf = np.zeros(N_PATHS)
    m4 = np.zeros(N_PATHS)
    for i in range(n4 * SUB):
        z += mu * dt + sig * math.sqrt(dt) * rng.standard_normal(N_PATHS)
        for lam, prob, ep, en, sign in jumps:
            nj = rng.poisson(lam * dt, N_PATHS)
            hit = np.flatnonzero(nj)
            if hit.size:
                k = nj[hit]
                nu = rng.binomial(k, prob)
                up = np.where(nu > 0, rng.gamma(np.maximum(nu, 1), ep), 0.0)
                dn = np.where(k - nu > 0, rng.gamma(np.maximum(k - nu, 1), en), 0.0)
                z[hit] += sign * (up - dn)
        np.minimum(mf, z, out=mf)
        if (i + 1) % SUB == 0:
            np.minimum(m4, z, out=m4)
    return mf, m4


def monitoring_ratio(mu, sig, jumps, seed):
    mf, m4 = spread_min(mu, sig, jumps, np.random.default_rng(seed))
    return {str(h): {"fine": float((mf <= -h).mean()), "four_hourly": float((m4 <= -h).mean())} for h in H0S}


def kou_spread(p):
    sz = math.sqrt(p.sigma1 ** 2 + p.sigma2 ** 2 - 2 * p.rho * p.sigma1 * p.sigma2)
    return p.muX1 - p.muX2, sz, [(p.lam1, p.p1, p.eta1_pos, p.eta1_neg, 1.0),
                                  (p.lam2, p.p2, p.eta2_pos, p.eta2_neg, -1.0)]


def task(args):
    scheme, month = args
    seed = int(month.strftime("%Y%m"))
    out = {"scheme": scheme, "month": str(month.date())}
    if scheme == "gbm_30d":
        r, _ = _window(DAILY, month - pd.Timedelta(days=30), month)
        sig = float((r["r1"] - r["r2"]).std(ddof=1) / math.sqrt(DAILY.dt_years))
        out["pred_fitted"] = monitoring_ratio(0.0, sig, [], SEED + seed)
        return out
    panel, back = (DAILY, 12) if scheme == "daily_12m" else (FOUR, 6)
    r, bars = _window(panel, month - pd.DateOffset(months=back), month)
    p, carry = _calibrate(r, bars, panel.dt_years, seed=seed)
    p0 = with_price_drift_view(p, delta_mu1=carry - (p.mu1 - p.mu2))
    for var, q in (("pred_fitted", p), ("pred_carry_only", p0)):
        mc = monitoring_ratio(*kou_spread(q), SEED + seed)
        for h in H0S:
            mc[str(h)]["analytic"] = _p_cross(q, h)
        out[var] = mc
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    ref = json.load(open(ROOT / "results/rolling_backtest.json"))
    jobs = [(s, m) for s in ("daily_12m", "4h_6m", "gbm_30d") for m in MONTHS]
    t0 = time.time()
    with Pool(workers) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(task, jobs), 1):
            rows.append(row)
            if i % 10 == 0:
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    stored = {(r["scheme"], r["month"]): r for r in ref["rows"]}
    summary, max_dev = {}, 0.0
    for scheme in ("daily_12m", "4h_6m", "gbm_30d"):
        rs = sorted((r for r in rows if r["scheme"] == scheme), key=lambda r: r["month"])
        for var in ("pred_fitted", "pred_carry_only"):
            if var not in rs[0]:
                continue
            tab = {}
            for h in map(str, H0S):
                cont = np.array([stored[(scheme, r["month"])][var][h] for r in rs])
                if scheme != "gbm_30d":
                    max_dev = max(max_dev, float(np.max(np.abs(cont - [r[var][h]["analytic"] for r in rs]))))
                ratio = np.array([r[var][h]["four_hourly"] / r[var][h]["fine"] if r[var][h]["fine"] > 0 else 1.0
                                  for r in rs])
                disc = cont * ratio
                obs = np.array([ref["outcomes"][r["month"]][h] for r in rs], float)
                tab[h] = {"continuous": float(cont.mean()), "four_hourly": float(disc.mean()),
                          "realised": float(obs.mean()), "monitoring_part": float((cont - disc).mean()),
                          "remaining_part": float((disc - obs).mean()),
                          "brier_four_hourly": float(np.mean((disc - obs) ** 2))}
            summary[f"{scheme}/{var}"] = tab
            print(f"{scheme}/{var:16s} " + "  ".join(
                f"h0={h}: cont {v['continuous']:.3f} 4h {v['four_hourly']:.3f} obs {v['realised']:.3f}"
                for h, v in tab.items()), flush=True)
    print(f"max |recomputed - stored| continuous probability: {max_dev:.2e}")
    json.dump({"n_paths": N_PATHS, "substeps_per_4h": SUB, "max_dev_vs_stored": max_dev,
               "summary": summary, "rows": rows},
              open(ROOT / "results/rolling_backtest_monitoring.json", "w"), indent=2, default=float)
    print("SAVED results/rolling_backtest_monitoring.json")


if __name__ == "__main__":
    main()

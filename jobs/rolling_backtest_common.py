"""Out-of-sample liquidation test with moment-matched and common-jump predictors (M2, M3).

Same 33 months, windows, seeds, buffers and realised outcomes as jobs/rolling_backtest.py.
For each month and Kou scheme (daily 12 months, four-hourly 6 months) the paper's
independent fit is recomputed (it is the start of the new fits), then two further
predictors are fitted on the same window (jobs/common_jumps_calibration.fit):

  ecf_independent : independent jumps, ECF and anchors without the paper's moment penalty
                    (the Appendix D diagnostic);
  moments_common  : the paper's estimator, moment penalty included, with a common jump component.

Each is scored with its fitted drift and with the carry-only drift, as in Table 12,
and the four-hour-monitoring conversion of jobs/rolling_backtest_monitoring.py is applied
using that job's month-by-month ratios for the same scheme.

Writes results/rolling_backtest_common.json.
Usage: python jobs/rolling_backtest_common.py [workers=7]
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
sys.path.insert(0, str(ROOT / "jobs"))
from jobs.rolling_backtest import DAILY, FOUR, MONTHS, T, _calibrate, _window  # noqa: E402
from common_jumps_calibration import EWM_DEMEAN_SPAN, ewm_demean_returns, fit  # noqa: E402
from optimal_long_short.common_jumps import CommonJumpKilledMoments, CommonJumpParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402

H0S = ("0.05", "0.1", "0.15")
B = 0.78
N_STARTS = 4
KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]


def with_mu(cp, mu1, mu2):
    base = KouParams(**{**{k: getattr(cp.base, k) for k in KEYS}, "mu1": mu1, "mu2": mu2})
    return CommonJumpParams(base, cp.lamc, cp.pc, cp.ec1_pos, cp.ec1_neg, cp.ec2_pos, cp.ec2_neg)


def task(args):
    scheme, month = args
    t0 = time.time()
    panel, back = (DAILY, 12) if scheme == "daily_12m" else (FOUR, 6)
    r, bars = _window(panel, month - pd.DateOffset(months=back), month)
    seed = int(month.strftime("%Y%m"))
    p, carry = _calibrate(r, bars, panel.dt_years, seed=seed)      # rate-adjusted independent fit
    r1 = ewm_demean_returns(r["r1"].to_numpy(), EWM_DEMEAN_SPAN)
    r2 = ewm_demean_returns(r["r2"].to_numpy(), EWM_DEMEAN_SPAN)
    out = {"scheme": scheme, "month": str(month.date())}
    for name, common in (("ecf_independent", False), ("moments_common", True)):
        cp, _, _, _ = fit(r1, r2, panel.dt_years, p, common=common, moments=common,
                          n_starts=N_STARTS, parallel=False)
        if not common:
            cp = CommonJumpParams.independent(cp.base)
        fitted = with_mu(cp, p.mu1, p.mu2)                         # same price-growth drifts as Table 12
        carry_only = with_mu(cp, p.mu2 + carry, p.mu2)
        out[name] = {
            "lamc": cp.lamc, "var_spread": cp.leg_moments()["var_spread"], "nu_star": cp.kelly_breakeven(),
            "pred_fitted": {h: CommonJumpKilledMoments(fitted, float(h), B, T).p_liq() for h in H0S},
            "pred_carry_only": {h: CommonJumpKilledMoments(carry_only, float(h), B, T).p_liq() for h in H0S}}
    out["secs"] = time.time() - t0
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    ref = json.load(open(ROOT / "results/rolling_backtest.json"))
    mon = json.load(open(ROOT / "results/rolling_backtest_monitoring.json"))
    ratio = {}
    for r in mon["rows"]:
        for var in ("pred_fitted", "pred_carry_only"):
            if var in r:
                for h in H0S:
                    f = r[var][h]
                    ratio[(r["scheme"], r["month"], var, h)] = f["four_hourly"] / f["fine"] if f["fine"] > 0 else 1.0
    jobs = [(s, m) for s in ("daily_12m", "4h_6m") for m in MONTHS]
    t0 = time.time()
    rows = []
    with Pool(workers) as pool:
        for i, row in enumerate(pool.imap_unordered(task, jobs), 1):
            rows.append(row)
            print(f"  {i}/{len(jobs)} {row['scheme']} {row['month']} ({row['secs']:.0f}s, total {time.time() - t0:.0f}s)",
                  flush=True)
    stored = {(r["scheme"], r["month"]): r for r in ref["rows"]}
    summary = {}
    for scheme in ("daily_12m", "4h_6m"):
        rs = sorted((r for r in rows if r["scheme"] == scheme), key=lambda r: r["month"])
        obs = {h: np.array([ref["outcomes"][r["month"]][h] for r in rs], float) for h in H0S}
        for model in ("paper", "ecf_independent", "moments_common"):
            for var in ("pred_fitted", "pred_carry_only"):
                tab = {}
                for h in H0S:
                    if model == "paper":
                        pred = np.array([stored[(scheme, r["month"])][var][h] for r in rs])
                    else:
                        pred = np.array([r[model][var][h] for r in rs])
                    pred4 = pred * np.array([ratio[(scheme, r["month"], var, h)] for r in rs])
                    o = obs[h]
                    tab[h] = {"mean_pred": float(pred.mean()), "mean_pred_4h": float(pred4.mean()),
                              "realised": float(o.mean()), "brier": float(np.mean((pred - o) ** 2)),
                              "brier_4h": float(np.mean((pred4 - o) ** 2)),
                              "brier_base_rate": float(np.mean((o.mean() - o) ** 2))}
                summary[f"{scheme}/{model}/{var}"] = tab
                print(f"{scheme}/{model:20s}/{var:16s} " + "  ".join(
                    f"h0={h}: {v['mean_pred']:.3f} (4h {v['mean_pred_4h']:.3f}) vs {v['realised']:.3f} "
                    f"Brier {v['brier']:.3f}/{v['brier_base_rate']:.3f}" for h, v in tab.items()), flush=True)
    json.dump({"n_starts": N_STARTS, "summary": summary, "rows": rows, "runtime_s": time.time() - t0},
              open(ROOT / "results/rolling_backtest_common.json", "w"), indent=2, default=float)
    print("SAVED results/rolling_backtest_common.json")


if __name__ == "__main__":
    main()

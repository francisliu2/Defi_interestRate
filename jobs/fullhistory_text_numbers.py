"""Prose numbers of the full-history headline that no stored job writes (headline swap, Dec 2026).

For a benchmark params file it computes
  * the sensitivity sentences of Section 7.3: one-month survival at H0 = 1.2 at the benchmark and
    with rho = 0.5, T = 1 week / 3 months, sigma x 2, lambda x 2 (as in sensitivity_analysis.py);
  * the recovery sentences of Sections 6.1-6.2: terminal-wealth mean and variance at H0 = 1.16
    without recovery, with continuous-crossing recovery and with exact recovery;
  * the drift-robustness sentence of Section 8.1: the 5%-budget leverage L0 for spread-drift views
    nu in [-0.5, +0.6] (mu1 = mu2 + nu, mu2 at its benchmark value).
Run on the old (140-day) benchmark it must reproduce the approved text (0.99, 0.85, 1.00, 0.90,
0.92, 0.96; L0 2.87-3.37; 0.969 -> 0.987, 0.057 -> 0.031, +0.3%), which checks the method.

Usage: python jobs/fullhistory_text_numbers.py PARAMS_JSON OUT_JSON
"""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))

from crash_oos import load_params  # noqa: E402
from optimal_long_short.laplace.inversion import TalbotInverter  # noqa: E402
from optimal_long_short.overshoot_recovery import exact_wealth_moments  # noqa: E402
from optimal_long_short.model.market_params import MarketParams  # noqa: E402
from optimal_long_short.model.moments import ConditionalMoments  # noqa: E402
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy  # noqa: E402

INV = TalbotInverter(M=32)


def p_surv(p, H, b, T=1 / 12):
    s = UnitExposureLongShortStrategy(h0=math.log(H), market=MarketParams(b=b, S10=1, S20=1), T=T)
    return ConditionalMoments(params=p, strategy=s, inverter=INV).p_surv()


def budget_L0(p, b, pbar=0.05):
    lo, hi = b / 0.73 * 1.0000001, 50.0
    if 1 - p_surv(p, lo, b) <= pbar:
        H = lo
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if 1 - p_surv(p, mid, b) <= pbar else (mid, hi)
        H = hi
    return H / (H - b)


def main(params_json, out_json):
    p, blob, c = load_params(params_json)
    b = c["b"]
    sens = {
        "benchmark": p_surv(p, 1.2, b),
        "rho_0.5": p_surv(replace(p, rho=0.5), 1.2, b),
        "T_1wk": p_surv(p, 1.2, b, T=7 / 365),
        "T_3mo": p_surv(p, 1.2, b, T=90 / 365),
        "sigma_x2": p_surv(replace(p, sigma1=2 * p.sigma1, sigma2=2 * p.sigma2), 1.2, b),
        "lambda_x2": p_surv(replace(p, lam1=2 * p.lam1, lam2=2 * p.lam2), 1.2, b),
    }
    nus = np.round(np.arange(-0.5, 0.6001, 0.1), 2)
    rob = {f"{nu:+.1f}": budget_L0(replace(p, mu1=p.mu2 + float(nu)), b) for nu in nus}
    w = exact_wealth_moments(p, math.log(1.16), b=b, liq_bonus=c.get("liq_bonus", 0.05), T=1 / 12)
    w["var_rise_exact_vs_cc"] = w["var_wealth"] / w["var_wealth_cc"] - 1
    out = {"params_file": str(params_json), "survival_at_H0_1.2": sens, "wealth_at_H0_1.16": w,
           "budget_5pct_L0_by_nu": rob, "budget_5pct_L0_range": [min(rob.values()), max(rob.values())]}
    json.dump(out, open(out_json, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""Recompute only the headline-calibration rows of ``results/horizon_analysis.json``.

``jobs/horizon_analysis.py`` takes ~9 h, almost all of it in the daily-full and 2024-onward
calibrations, which do not depend on the headline window.  For the full-history re-run
(``jobs/reproduce_fullhistory.sh``) only the ``headline_4h`` entries change, so this job
reloads the stored file and rewrites those entries from ``results/params_WBTC_WETH_headline.json``:
calibration summary, tail risk (bad debt, overshoot correction) and the one-month crossing
probabilities (fitted and carry-only drift).  The other calibrations, the daily drift, the
empirical crossing frequencies and the cross-section are kept as stored.
"""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))

from horizon_analysis import (H0_GRID, HEADLINE_PARAMS, KEYS, T, p_cross,  # noqa: E402
                              sigma_z, sigma_z_total)
from optimal_long_short.kelly import expected_log_wealth  # noqa: E402
from optimal_long_short.model.drift_service import with_price_drift_view  # noqa: E402
from optimal_long_short.overshoot_recovery import exact_wealth_moments  # noqa: E402
from optimal_long_short.utils.helpers import load_calibrated_params  # noqa: E402


def main():
    t0 = time.time()
    path = ROOT / "results/horizon_analysis.json"
    out = json.load(open(path))
    p, market = load_calibrated_params(HEADLINE_PARAMS)
    b, liq = market["b"], market["liq_bonus"]
    out["calibrations"]["headline_4h"] = {**{k: getattr(p, k) for k in KEYS}, "sigma_Z": sigma_z(p),
                                          "sigma_Z_total": sigma_z_total(p), "nu_ecf": p.mu1 - p.mu2}
    rows = {}
    for H in (1.0685, 1.16, 1.30):
        h = math.log(H)
        k = expected_log_wealth(p, h, b=b, liq_bonus=liq, T=T)
        w = exact_wealth_moments(p, h, b=b, liq_bonus=liq, T=T)
        rows[str(H)] = {"p_liq": k["p_liq"], "p_bad_debt": k["p_bad_debt"],
                        "overshoot_corr": w["E_recovery"] / w["E_recovery_cc"] - 1,
                        "kelly_floor_term_1e-4": k["bad_debt_floor_term"]}
    out["tail_risk"]["headline_4h"] = rows
    carry = out["drift_full"]["carry"]
    carry_only = with_price_drift_view(p, delta_mu1=carry - (p.mu1 - p.mu2))
    out["crossing"]["models"]["headline_4h"] = {
        "fitted_drift": {str(h): p_cross(p, h, b) for h in H0_GRID},
        "carry_only_drift": {str(h): p_cross(carry_only, h, b) for h in H0_GRID}}
    out["headline_rows_recomputed"] = {"by": "jobs/horizon_headline_rows.py", "runtime_s": time.time() - t0}
    json.dump(out, open(path, "w"), indent=2, default=float)
    print(json.dumps({"tail": rows, "crossing": out["crossing"]["models"]["headline_4h"]}, indent=1, default=float))


if __name__ == "__main__":
    main()

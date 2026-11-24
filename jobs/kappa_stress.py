"""Penalty sensitivity and flash-crash stress calibrations (referee comment M4, question 4).

(a) The headline calibration is refitted with the soft anchors scaled by 0, 1/4, 1, 4 and 16
    (the paper uses kappa_lambda = 0.05, kappa_eta = 0.02) at the paper's moment weight
    kappa_m = 1, and with kappa_m scaled by 0, 1/4, 4 and 16 at the paper's anchors; the key
    outputs are recomputed at the benchmark's sample drifts.
(b) The same pipeline is fitted to four-hourly BTC/ETH returns (Coinbase, data/cex_stress) over
    three windows with genuine crashes: March 2020, May--June 2022 (Terra, 3AC), November 2022
    (FTX); with the paper's penalties, without the anchors, and without the moment penalty.
    Drift is set to zero (shape only).

Outputs per fit: jump parameters, total spread volatility, liquidation-budget buffers H0 for
p_bar = 0.01 and 0.05, the same buffers for a driftless GBM spread with the same total variance,
the Kelly break-even split into diffusion and jump parts, and at H0 = 1.16 the overshoot
correction to mean recovery and the probability of bad debt.

Writes results/kappa_stress.json.
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))
from breakeven_drift import kelly_closed_form, sample_drift_headline  # noqa: E402
from calibrate_btc_eth import (CALIB_BOUNDS, EWM_DEMEAN_SPAN, compute_returns,  # noqa: E402
                               ewm_demean_returns, load_merged_data)
from optimal_long_short.calibration import calibrate_ecf  # noqa: E402
from optimal_long_short.calibration.ecf_objective import empirical_cf, model_cf  # noqa: E402
from optimal_long_short.calibration.transforms import nat_to_unc, params_to_theta  # noqa: E402
from optimal_long_short.kelly import overshoot_law  # noqa: E402
from optimal_long_short.model.drift_service import with_price_drift_view  # noqa: E402
from optimal_long_short.model.market_params import MarketParams  # noqa: E402
from optimal_long_short.model.moments import ConditionalMoments  # noqa: E402
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy  # noqa: E402
from optimal_long_short.overshoot_recovery import exact_recovery_moments  # noqa: E402

T, B, BONUS = 1.0 / 12.0, 0.78, 0.05
KAPPA = (0.05, 0.02)
MULTS = (0.0, 0.25, 1.0, 4.0, 16.0)             # anchor multipliers at the paper's moment weight
MOM_W, MOM_MULTS = 1.0, (0.0, 0.25, 4.0, 16.0)  # moment-weight multipliers at the paper's anchors
N_STARTS, SEED = 20, 42
DT4 = 4.0 / (24.0 * 365.0)
KEYS = ["sigma1", "lam1", "p1", "eta1_pos", "eta1_neg", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]


def p_liq(p, h0):
    s = UnitExposureLongShortStrategy(h0=h0, market=MarketParams(b=B, S10=1, S20=1), T=T)
    return 1.0 - ConditionalMoments(params=p, strategy=s).p_surv()


def gbm_cross(h, sig):
    phi = lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0))  # noqa: E731
    return 2.0 * phi(-h / (sig * math.sqrt(T)))       # driftless reflection principle


def total_spread_var(p):
    def jv(lam, q, ep, en):
        return lam * (2 * q * ep ** 2 + 2 * (1 - q) * en ** 2)
    return (p.sigma1 ** 2 + p.sigma2 ** 2 - 2 * p.rho * p.sigma1 * p.sigma2
            + jv(p.lam1, p.p1, p.eta1_pos, p.eta1_neg) + jv(p.lam2, p.p2, p.eta2_pos, p.eta2_neg))


def summarize(p, sample_vol):
    sz = math.sqrt(total_spread_var(p))
    out = {"params": {k: getattr(p, k) for k in KEYS}, "sigma_Z_total": sz, "budget": {}, "budget_gbm": {},
           "budget_gbm_sample": {}}
    for pb in (0.01, 0.05):
        h = brentq(lambda x: p_liq(p, x) - pb, 0.01, 2.0, xtol=1e-6)
        out["budget"][str(pb)] = {"H0": math.exp(h), "L0": math.exp(h) / (math.exp(h) - B)}
        for key, vol in (("budget_gbm", sz), ("budget_gbm_sample", sample_vol)):
            hg = brentq(lambda x: gbm_cross(x, vol) - pb, 0.001, 3.0, xtol=1e-8)
            out[key][str(pb)] = {"H0": math.exp(hg), "L0": math.exp(hg) / (math.exp(hg) - B)}
    out["kelly"] = kelly_closed_form(p)
    h116 = math.log(1.16)
    try:
        rec = exact_recovery_moments(p, h116, b=B, liq_bonus=BONUS, T=T)
        out["recovery_116"] = {"p_liq": rec["p_liq"], "E_recovery": rec["E_recovery"],
                               "E_recovery_continuous": rec["E_recovery_cc"],
                               "overshoot_correction": rec["E_recovery"] / rec["E_recovery_cc"] - 1.0}
        law = overshoot_law(p, h116, T, check_orders=(3,))   # higher orders leave the moment domain in crashes
        c = B * (1 + BONUS)
        out["bad_debt_116"] = sum(pj * c ** rj for pj, rj in zip(law.p_jump, law.rates))   # P(u > -log c)
    except Exception as exc:  # noqa: BLE001
        out["recovery_116"] = {"error": repr(exc)}
    return out


def headline_returns():
    df, meta = load_merged_data(ROOT / "data/AAVE/merged_wbtc_weth_4h.parquet")
    r1, r2, _, _ = compute_returns(df)
    return r1, r2, float(meta["dt_years"])


def stress_returns(window):
    px = {}
    for pair in ("BTC-USD", "ETH-USD"):
        d = pd.read_csv(ROOT / f"data/cex_stress/{pair}_1h.csv", parse_dates=["time"])
        d = d[d.window == window].set_index("time")["close"]
        px[pair] = d.resample("4h").last()
    z = pd.concat(px, axis=1).dropna()
    r = np.log(z).diff().dropna()
    return r["BTC-USD"].to_numpy(), r["ETH-USD"].to_numpy(), DT4


def run(args):
    label, r1raw, r2raw, dt, mult, mom_mult, drift = args
    r1, r2 = ewm_demean_returns(r1raw, EWM_DEMEAN_SPAN), ewm_demean_returns(r2raw, EWM_DEMEAN_SPAN)
    res = calibrate_ecf(r1, r2, dt, bounds=CALIB_BOUNDS, n_starts=N_STARTS, seed=SEED,
                        moment_anchor_weight=KAPPA[0] * mult, eta_anchor_weight=KAPPA[1] * mult,
                        moment_weight=MOM_W * mom_mult, run_diagnostics=False)
    p = with_price_drift_view(res.params, mu1=drift[0], mu2=drift[1])
    diff = res.objective_by_group["total"]
    out = summarize(p, float(np.std(r1raw - r2raw) / math.sqrt(dt)))
    out.update({"label": label, "kappa_multiplier": mult, "moment_multiplier": mom_mult,
                "ecf_distance": diff, "n_obs": len(r1),
                "sample_spread_vol": float(np.std(r1raw - r2raw) / math.sqrt(dt)),
                "sample_min_spread_return": float(np.min(r1raw - r2raw)),
                "sample_max_abs_leg_return": float(max(np.max(np.abs(r1raw)), np.max(np.abs(r2raw))))})
    return out


def main():
    d = sample_drift_headline()
    r1, r2, dt = headline_returns()
    tasks = [("headline", r1, r2, dt, m, 1.0, (d["mu1"], d["mu2"])) for m in MULTS]
    tasks += [("headline", r1, r2, dt, 1.0, mm, (d["mu1"], d["mu2"])) for mm in MOM_MULTS]
    for w in ("covid_2020", "terra_2022", "ftx_2022"):
        s1, s2, sdt = stress_returns(w)
        tasks += [(w, s1, s2, sdt, m, mm, (0.0, 0.0)) for m, mm in ((1.0, 1.0), (0.0, 1.0), (1.0, 0.0))]
    with Pool(7) as pool:
        rows = pool.map(run, tasks)
    for o in rows:
        k, b1, b5, g5 = o["kelly"], o["budget"]["0.01"], o["budget"]["0.05"], o["budget_gbm"]["0.05"]
        g1, s1, s5 = o["budget_gbm"]["0.01"], o["budget_gbm_sample"]["0.01"], o["budget_gbm_sample"]["0.05"]
        rec = o["recovery_116"]
        print(f"{o['label']:10s} anchors x{o['kappa_multiplier']:<5} moments x{o['moment_multiplier']:<5} n={o['n_obs']} lam {o['params']['lam1']:.0f}/{o['params']['lam2']:.0f} "
              f"eta1- {o['params']['eta1_neg']:.4f} eta2+ {o['params']['eta2_pos']:.4f} sZ {o['sigma_Z_total']:.3f} "
              f"(sample {o['sample_spread_vol']:.3f}) | H0 1% {b1['H0']:.3f} 5% {b5['H0']:.3f} L0 {b5['L0']:.2f} "
              f"GBM5% {g5['H0']:.3f} L0 {g5['L0']:.2f} GBM1% {g1['H0']:.3f} | GBMsample 1% {s1['H0']:.3f} 5% {s5['H0']:.3f} L0 {s5['L0']:.2f} | nu* {k['diffusion_part']:+.3f}{k['jump_part']:+.3f} | "
              + (f"overshoot {rec['overshoot_correction']:+.3f} bad debt {o.get('bad_debt_116', float('nan')):.2e}"
                 if "error" not in rec else rec["error"]), flush=True)
    json.dump({"kappa": KAPPA, "multipliers": MULTS, "moment_weight": MOM_W, "moment_multipliers": MOM_MULTS,
               "rows": rows}, open(ROOT / "results/kappa_stress.json", "w"),
              indent=2, default=float)
    print("SAVED results/kappa_stress.json")


if __name__ == "__main__":
    main()

from pathlib import Path
"""
Reproduce the numerical results in Section 7 of the paper.

Computes conditional mean, variance, skewness, and excess kurtosis of Pi_T
for both the Laplace--resolvent method and Monte Carlo simulation, across a
range of initial log-health values h0, reporting H0 = exp(h0) alongside
them where space allows. Also verifies the analytical
no-shorting limit at h0 = 20.

Parameters are loaded from results/params_WBTC_WETH_headline.json (produced by
jobs/calibrate_btc_eth.py).  Re-running calibrate_btc_eth.py then this
script fully reproduces all tables.

Usage:
    python jobs/calibrate_btc_eth.py   # calibrate once
    python jobs/numerical_comparison.py

Output:
    Prints two LaTeX-ready tables and the no-shorting validation block.
    Timing figures use wall-clock seconds on the host machine.
"""

import time

import numpy as np

from optimal_long_short.utils.helpers import load_calibrated_params, standardised_moments
from optimal_long_short.model.market_params import MarketParams
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy
from optimal_long_short.model.moments import ConditionalMoments
from optimal_long_short.monte_carlo import MonteCarlo
from optimal_long_short.model.kou_model import BivariateKouModel

HEADLINE_PARAMS = Path(__file__).resolve().parent.parent / "results" / "params_WBTC_WETH_headline.json"

# ── Parameters (loaded from calibration JSON) ─────────────────────────────────

_PARAMS_OBJ, _CONSTRAINT = load_calibrated_params(HEADLINE_PARAMS)
PARAMS = _PARAMS_OBJ
MARKET = MarketParams(
    b=_CONSTRAINT["b"],
    S10=_CONSTRAINT.get("S10", 1.0),
    S20=_CONSTRAINT.get("S20", 1.0),
)
T      = 1.0 / 12.0



def main() -> None:
    print(f"Loaded WBTC/WETH calibrated params  "
          f"(b={_CONSTRAINT['b']:.2f}, h0_min={_CONSTRAINT['h0_min']:.4f})")
    print(f"Initial prices: WBTC S10={MARKET.S10:.6f}, WETH S20={MARKET.S20:.6f}")
    print(f"Horizon T={T:.6f} yr (1 month = 1/12)")

    # 0.07 sits just above the origination minimum h0_min = 0.0662 (paper Table 4).
    H0_LOG_GRID = [0.07, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00]
    H0_NOSHORT = 20.0           # proxy for h0 -> infinity (exp(gamma*h0) overflows beyond ~50)

    MC_PATHS = 100_000
    MC_STEPS = 252
    MC_SEED  = 42

    def laplace_row(h0):
        """Return (p_surv, mean, var, skew, kurt, elapsed) via Laplace inversion."""
        strategy = UnitExposureLongShortStrategy(h0=h0, market=MARKET, T=T)
        cm = ConditionalMoments(params=PARAMS, strategy=strategy)
        t0 = time.perf_counter()
        p_surv = cm.p_surv()
        raw    = [cm.conditional_moment(k) for k in [1, 2, 3, 4]]
        elapsed = time.perf_counter() - t0
        return (p_surv, *standardised_moments(*raw), elapsed)


    def mc_row(h0):
        """Return (p_surv, mean, var, skew, kurt, elapsed) via Monte Carlo."""
        strategy = UnitExposureLongShortStrategy(h0=h0, market=MARKET, T=T)
        mc = MonteCarlo(
            params=PARAMS,
            strategy=strategy,
            n_paths=MC_PATHS,
            n_steps=MC_STEPS,
            seed=MC_SEED,
        )
        t0 = time.perf_counter()
        res = mc.run()
        elapsed = time.perf_counter() - t0
        sp = res.payoff[res.survived]
        r1 = sp.mean()
        r2 = (sp ** 2).mean()
        r3 = (sp ** 3).mean()
        r4 = (sp ** 4).mean()
        return (res.p_surv, *standardised_moments(r1, r2, r3, r4), elapsed)

    # ── Main computation ──────────────────────────────────────────────────────────

    print("Computing Laplace rows ...")
    lap_rows = {h0: laplace_row(h0) for h0 in H0_LOG_GRID}

    print("Computing Monte Carlo rows ...")
    mc_rows  = {h0: mc_row(h0)     for h0 in H0_LOG_GRID}

    # ── Table 1: p_surv, mean, variance ──────────────────────────────────────────

    print("\n" + "=" * 88)
    print("TABLE 1  —  Survival probability, conditional mean and variance")
    print("=" * 88)

    hdr = (
        f"{'h0':>5}  {'H0':>6}  "
        f"{'pS(Lap)':>9}  {'pS(MC)':>9}  "
        f"{'mu(Lap)':>9}  {'mu(MC)':>9}  "
        f"{'var(Lap)':>9}  {'var(MC)':>9}"
    )
    print(hdr)
    print("-" * 88)
    for h0 in H0_LOG_GRID:
        pL, mL, vL, _, _, tL = lap_rows[h0]
        pM, mM, vM, _, _, tM = mc_rows[h0]
        print(
            f"{h0:>5.2f}  {np.exp(h0):>6.2f}  "
            f"{pL:>9.5f}  {pM:>9.5f}  "
            f"{mL:>9.5f}  {mM:>9.5f}  "
            f"{vL:>9.5f}  {vM:>9.5f}"
        )

    # ── Table 2: skewness, excess kurtosis, CPU time ─────────────────────────────

    print("\n" + "=" * 88)
    print("TABLE 2  —  Skewness, excess kurtosis, and CPU time")
    print("=" * 88)

    hdr2 = (
        f"{'h0':>5}  {'H0':>6}  "
        f"{'sk(Lap)':>9}  {'sk(MC)':>9}  "
        f"{'kt(Lap)':>9}  {'kt(MC)':>9}  "
        f"{'t_Lap(s)':>10}  {'t_MC(s)':>9}"
    )
    print(hdr2)
    print("-" * 88)
    for h0 in H0_LOG_GRID:
        pL, mL, vL, sL, kL, tL = lap_rows[h0]
        pM, mM, vM, sM, kM, tM = mc_rows[h0]
        print(
            f"{h0:>5.2f}  {np.exp(h0):>6.2f}  "
            f"{sL:>9.5f}  {sM:>9.5f}  "
            f"{kL:>9.4f}  {kM:>9.4f}  "
            f"{tL:>10.3f}  {tM:>9.3f}"
        )

    # ── No-shorting limit ─────────────────────────────────────────────────────────

    print("\n" + "=" * 78)
    print("NO-SHORTING LIMIT  —  h0 = 20 vs. analytical E[exp(k X_{1,T})]")
    print("=" * 78)

    model = BivariateKouModel(params=PARAMS)
    r_anal = [np.exp(T * model.levy_khintchine(-1j * k, 0)).real for k in [1, 2, 3, 4]]
    mn_a, vr_a, sk_a, kt_a = standardised_moments(*r_anal)

    strategy_ns = UnitExposureLongShortStrategy(h0=H0_NOSHORT, market=MARKET, T=T)
    cm_ns = ConditionalMoments(params=PARAMS, strategy=strategy_ns)
    r_lap = [cm_ns.conditional_moment(k) for k in [1, 2, 3, 4]]
    mn_l, vr_l, sk_l, kt_l = standardised_moments(*r_lap)

    rows = [
        ("Mean",           mn_l, mn_a),
        ("Variance",       vr_l, vr_a),
        ("Skewness",       sk_l, sk_a),
        ("Excess kurtosis", kt_l, kt_a),
    ]
    print(f"{'Statistic':<18}  {'Laplace':>14}  {'Analytical':>14}  {'|rel.err|':>12}")
    print("-" * 65)
    for name, lap, anal in rows:
        err = abs(lap - anal) / abs(anal)
        print(f"{name:<18}  {lap:>14.8f}  {anal:>14.8f}  {err:>12.2e}")

    # Table 4 of the paper is read from this file.
    import json
    REPO_ROOT = Path(__file__).resolve().parent.parent
    out = [{"h0": h0, "H0": float(np.exp(h0)),
            "lap": lap_rows[h0][0], "mc": mc_rows[h0][0],
            "mean": lap_rows[h0][1], "var": lap_rows[h0][2],
            "skew": lap_rows[h0][3], "kurt": lap_rows[h0][4],
            "mc_mean": mc_rows[h0][1], "mc_var": mc_rows[h0][2],
            "mc_skew": mc_rows[h0][3], "mc_kurt": mc_rows[h0][4],
            "t_lap": lap_rows[h0][5], "t_mc": mc_rows[h0][5]} for h0 in H0_LOG_GRID]
    with open(REPO_ROOT / "results" / "a1_results_row.json", "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print("SAVED results/a1_results_row.json")


if __name__ == "__main__":
    main()

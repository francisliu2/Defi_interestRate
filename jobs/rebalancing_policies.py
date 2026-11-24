"""Static, periodically reset and continuously rebalanced books on the same map (WBTC/WETH).

For four calibrations (headline benchmark; full-history daily without the moment penalty, the
Appendix D diagnostic; full-history daily, paper fit; the same with common jumps), all at the
sample drifts of their window (price growth plus carry, as in Table 7):

1. the break-even: the derivative at L = 1 of the continuously rebalanced growth g(L), by
   central difference, against nu - nu*_Kelly in closed form (eqs. kelly-breakeven and
   kelly-breakeven-common), and the mean--variance break-evens (one month) of the static and
   the continuously rebalanced book;
2. excess log growth per year over the unlevered book, g_policy(L) - g(1), on a leverage
   grid for continuous rebalancing and resets every day, week, 30 days and year
   (E[log W_Delta] / Delta from the exact map; continuous only with common jumps), and the
   growth-optimal leverage of each;
3. the growth-optimal leverage against a drift view nu (mu2 at its sample level) for
   continuous rebalancing and 30-day resets, which switches on at the same nu*;
4. a Monte Carlo check of g(L) - g(1): hourly rebalancing, exact leg increments, 16,000
   one-year paths (8,000 with common jumps) with common random numbers and the terminal spread
   as control variate;
5. trading costs of 10 and 30 bp on each reset swap, full-history fit: the rise in the Kelly
   break-even, kappa E|1 - R2/R1| / Delta, and growth net of costs by reset frequency;
6. the realised excess growth of WBTC/WETH at the same resets (results/realised_backtest_pairs.csv),
   without and with 10 bp costs, next to the full-history model's at the full-history drift.

Writes results/rebalancing_policies.json and latex/fig_rebalancing.pdf.
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))
from breakeven_drift import sample_drift_full  # noqa: E402
from optimal_long_short.common_jumps import CommonJumpParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.rebalancing import (  # noqa: E402
    breakeven, constant_leverage_growth, mv_marginal_rebalanced, mv_marginal_static, periodic_reset_growth,
    reset_trading_cost, simulate_rebalanced_growth, with_spread_drift)
from optimal_long_short.utils.helpers import load_calibrated_params  # noqa: E402

SHAPE = ["sigma1", "lam1", "p1", "eta1_pos", "eta1_neg", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
L_GRID = np.round(np.arange(1.0, 3.71, 0.1), 2)
RESETS = {"1d": 1 / 365, "7d": 7 / 365, "30d": 30 / 365, "365d": 1.0}
ALPHAS, T_MV = (0.5, 1.0, 2.0), 1.0 / 12.0
COSTS, COST_RESETS, COST_PATHS = (0.001, 0.003), ("1d", "7d", "30d"), 200_000
NU_GRID = np.round(np.arange(-0.10, 0.301, 0.02), 3)
MC_L, MC_PATHS, MC_DT, MC_SEED = (1.25, 1.5, 2.0, 3.0), 16_000, 1 / (365 * 24), 5


def calibrations():
    head, market = load_calibrated_params(ROOT / "results/params_WBTC_WETH_benchmark.json")
    d = sample_drift_full()
    cj = json.load(open(ROOT / "results/common_jumps.json"))["calibrations"]["daily_full"]["models"]
    cals = {"headline": head}
    for name, model in (("full_ecf_only", "ecf_independent"), ("full_paper", "paper_independent")):
        cals[name] = KouParams(mu1=d["mu1"], mu2=d["mu2"], **{k: cj[model]["params"][k] for k in SHAPE})
    pc = cj["moments_common"]["params"]
    base = KouParams(mu1=d["mu1"], mu2=d["mu2"], **{k: pc[k] for k in SHAPE})
    cals["full_paper_common"] = CommonJumpParams(base, pc["lamc"], pc["pc"], pc["ec1_pos"],
                                                          pc["ec1_neg"], pc["ec2_pos"], pc["ec2_neg"])
    return cals, market


def growth(p, L, policy, b, liq):
    if policy == "continuous":
        return constant_leverage_growth(p, L, b=b, liq_bonus=liq)["g"]
    if L == 1.0:
        return constant_leverage_growth(p, 1.0, b=b, liq_bonus=liq)["g"]
    return periodic_reset_growth(p, math.log(b * L / (L - 1.0)), b=b, liq_bonus=liq, Delta=RESETS[policy])["g"]


def curve_task(args):
    p, policy, b, liq = args
    return [growth(p, float(L), policy, b, liq) for L in L_GRID]


def main():
    cals, market = calibrations()
    b, liq = market["b"], market["liq_bonus"]
    out = {"config": {"L_grid": L_GRID.tolist(), "resets_years": RESETS, "nu_grid": NU_GRID.tolist(),
                      "b": b, "liq_bonus": liq}, "calibrations": {}}
    with Pool() as pool:
        for name, p in cals.items():
            common = isinstance(p, CommonJumpParams)
            policies = ["continuous"] if common else ["continuous", *RESETS]
            base = p.base if common else p
            nu = base.mu1 - base.mu2
            nu_star = (p if common else CommonJumpParams.independent(p)).kelly_breakeven()
            eps = 1e-5
            gp = (growth(p, 1 + eps, "continuous", b, liq) - growth(p, 1 - eps, "continuous", b, liq)) / (2 * eps)
            curves = dict(zip(policies, pool.map(curve_task, [(p, pol, b, liq) for pol in policies])))
            g1 = curves["continuous"][0]
            excess = {pol: [g - g1 for g in c] for pol, c in curves.items()}
            best = {pol: float(L_GRID[int(np.argmax(e))]) for pol, e in excess.items()}
            mv = {str(a): {"static": breakeven(p, mv_marginal_static, alpha=a, T=T_MV),
                           "rebalanced": breakeven(p, mv_marginal_rebalanced, alpha=a, T=T_MV)} for a in ALPHAS}
            row = {"nu": nu, "nu_star_kelly": nu_star, "g_prime_at_1": gp, "excess_growth": excess,
                   "growth_optimal_L": best, "mv_breakeven_one_month": mv}
            if name in ("headline", "full_paper"):
                lstar = {}
                for pol in ("continuous", "30d"):
                    res = pool.map(curve_task, [(with_spread_drift(p, float(v)), pol, b, liq) for v in NU_GRID])
                    lstar[pol] = [float(L_GRID[int(np.argmax(c))]) for c in res]
                row["optimal_L_by_nu"] = lstar
            out["calibrations"][name] = row
            print(f"{name:20s} nu {nu:+.4f} nu* {nu_star:+.4f}  g'(1) {gp:+.6f} vs nu-nu* {nu - nu_star:+.6f} | "
                  f"L* {best}", flush=True)
            print("   MV nu* static/rebalanced " + "  ".join(f"a={a}: {v['static']:+.4f}/{v['rebalanced']:+.4f}"
                                                         for a, v in mv.items()), flush=True)
            for pol in policies:
                print(f"   {pol:10s} " + " ".join(f"{L:.2f}:{e:+.3f}" for L, e in zip(L_GRID, excess[pol])
                                                 if L in (1.25, 1.5, 2.0, 2.5, 3.0)), flush=True)

    out["monte_carlo"] = {}
    for name, n_paths in (("headline", MC_PATHS), ("full_paper_common", MC_PATHS // 2)):
        p = cals[name]
        mc = simulate_rebalanced_growth(p, (1.0, *MC_L), b=b, liq_bonus=liq, dt=MC_DT, years=1.0,
                                        n_paths=n_paths, seed=MC_SEED)
        g1 = growth(p, 1.0, "continuous", b, liq)
        out["monte_carlo"][name] = [{**r, "analytic_excess": growth(p, r["L"], "continuous", b, liq) - g1}
                                    for r in mc[1:]]
        for r in out["monte_carlo"][name]:
            print(f"MC {name} L={r['L']}: analytic {r['analytic_excess']:+.4f}  MC {r['excess']:+.4f} "
                  f"± {r['se_excess']:.4f}, control variate {r['excess_cv']:+.4f} ± {r['se_excess_cv']:.4f} "
                  f"({(r['excess_cv'] - r['analytic_excess']) / r['se_excess_cv']:+.2f} se)", flush=True)

    p = cals["full_paper"]
    gross = out["calibrations"]["full_paper"]["excess_growth"]
    costs = {}
    for k in COSTS:
        for pol in COST_RESETS:
            drag = [0.0] + [reset_trading_cost(p, float(L), Delta=RESETS[pol], kappa=k, n=COST_PATHS, seed=1)["drag"]
                            for L in L_GRID[1:]]
            net = [gx - d_ for gx, d_ in zip(gross[pol], drag)]
            marg = reset_trading_cost(p, 1.5, Delta=RESETS[pol], kappa=k, n=COST_PATHS, seed=1)["marginal_drag"]
            costs[f"{k}|{pol}"] = {"kappa": k, "reset": pol, "breakeven_rise": marg, "drag": drag,
                                   "net_excess_growth": net, "net_optimal_L": float(L_GRID[int(np.argmax(net))]),
                                   "net_optimal_excess": float(max(net))}
            print(f"cost {k * 1e4:.0f}bp {pol:4s}: break-even +{marg:.4f}, net L* {costs[f'{k}|{pol}']['net_optimal_L']}"
                  f" (excess {max(net):+.4f}); net at L=1.5 {net[5]:+.4f}, L=2 {net[10]:+.4f}", flush=True)
    out["trading_costs"] = costs

    rb = pd.read_csv(ROOT / "results/realised_backtest_pairs.csv")
    rb = rb[(rb.collateral == "WBTC") & (rb.debt == "WETH") & (rb["mode"] == "aave")]
    mm = out["calibrations"]["full_paper"]["excess_growth"]
    comp = []
    for cost_bps in (0.0, 10.0):
        for hz, pol in ((1, "1d"), (7, "7d"), (30, "30d"), (365, "365d")):
            if cost_bps and f"0.001|{pol}" not in costs:
                continue
            model = mm[pol] if not cost_bps else costs[f"0.001|{pol}"]["net_excess_growth"]
            for L in (1.25, 1.5, 2.0, 2.5, 3.0):
                r = rb[(rb.cost_bps == cost_bps) & (rb.horizon.astype(str) == str(hz)) & (rb.L0.astype(str) == str(L))]
                if len(r):
                    comp.append({"cost_bps": cost_bps, "reset": pol, "L": L, "realised_excess": float(r.excess.iloc[0]),
                                 "se_nw": float(r.se_nw.iloc[0]),
                                 "model_excess": model[int(np.argmin(np.abs(L_GRID - L)))]})
    out["realised_vs_model"] = comp
    for c in comp:
        print(f"realised {c['cost_bps']:.0f}bp {c['reset']:4s} L={c['L']}: {c['realised_excess']:+.3f} "
              f"(se {c['se_nw']:.3f})  model {c['model_excess']:+.3f}", flush=True)
    json.dump(out, open(ROOT / "results/rebalancing_policies.json", "w"), indent=2)

    # figure: left, excess growth by policy at the sample drift; right, growth-optimal L against nu
    shades = {"continuous": "#08306b", "1d": "#2b6cb0", "30d": "#4f8fcc", "365d": "#7fb0dd"}
    styles = {"continuous": "-", "1d": "--", "30d": "-.", "365d": ":"}
    labels = {"continuous": "continuous", "1d": "daily reset", "30d": "30-day reset", "365d": "yearly reset"}
    fig, (a, c) = plt.subplots(1, 2, figsize=(10, 3.9))
    row = out["calibrations"]["full_paper"]
    for pol in ("continuous", "1d", "30d", "365d"):
        a.plot(L_GRID, row["excess_growth"][pol], color=shades[pol], ls=styles[pol], lw=1.8, label=labels[pol])
    a.axhline(0, color="0.3", lw=0.8)
    a.set_ylim(-0.4, 0.1)
    a.set_xlabel(r"leverage $L$")
    a.set_ylabel("excess log growth per year")
    a.set_title(rf"full-history calibration, $\nu={row['nu']:+.2f}$", fontsize=9)
    a.legend(fontsize=8, frameon=False)
    for name, mk in (("headline", "o"), ("full_paper", "s")):
        r = out["calibrations"][name]
        for pol in ("continuous", "30d"):
            c.plot(NU_GRID, r["optimal_L_by_nu"][pol], color=shades[pol], marker=mk, ms=4, lw=1.4,
                   label=f"{'headline' if name == 'headline' else 'full history'}, {labels[pol]}")
        c.axvline(r["nu_star_kelly"], color="0.45", lw=0.8, ls=":")
        c.annotate(rf"$\nu^\star$ {'headline' if name == 'headline' else 'full'}", (r["nu_star_kelly"], 2.95),
                   rotation=90, fontsize=7, color="0.35", ha="right", va="top", xytext=(-2, 0),
                   textcoords="offset points")
    c.set_xlabel(r"spread drift view $\nu$")
    c.set_ylabel(r"growth-optimal leverage $L^\star$")
    c.set_title(r"growth-optimal leverage; dotted: closed-form $\nu^\star_{\mathrm{Kelly}}$", fontsize=9)
    c.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(ROOT / "latex/fig_rebalancing.pdf")
    print("SAVED results/rebalancing_policies.json, latex/fig_rebalancing.pdf")


if __name__ == "__main__":
    main()

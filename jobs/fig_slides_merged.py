"""Figures for the merged slide deck (latex/optimal_long_short_merged_slides.tex).

All at the merged paper's benchmark (results/params_WBTC_WETH_benchmark.json):

* fig_slide_recovery.pdf   -- mean terminal wealth against the initial buffer under
  zero, continuous-crossing and exact recovery; overshoot correction against jump
  scale for the two designs of Table 3 (results/merged/revision_moderate.json).
* fig_slide_overshoot.pdf  -- the overshoot law at H0 = 1.16 (creeping atom plus two
  exponential phases) with the bad-debt threshold u*; bad-debt probability by buffer.
* fig_slide_rules.pdf      -- selected initial leverage against the drift view nu for
  the liquidation-budget rule (computed here) and for mean--variance and Kelly
  (results/breakeven_drift.json, headline calibration).

Usage: python jobs/fig_slides_merged.py
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optimal_long_short.kelly import overshoot_law  # noqa: E402
from optimal_long_short.laplace.inversion import TalbotInverter  # noqa: E402
from optimal_long_short.model.drift_service import with_price_drift_view  # noqa: E402
from optimal_long_short.model.market_params import MarketParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.model.moments import ConditionalMoments  # noqa: E402
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy  # noqa: E402
from optimal_long_short.overshoot_recovery import exact_wealth_moments  # noqa: E402

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
T, B, BONUS = 1.0 / 12.0, 0.78, 0.05
LATEX = ROOT / "latex"


def style(ax):
    ax.grid(color="0.92", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def benchmark():
    blob = json.load(open(ROOT / "results/params_WBTC_WETH_benchmark.json"))
    return KouParams(**{k: blob["params"][k] for k in KEYS}), blob["aave_constraint"]["H0_min"]


def fig_recovery(p, H_min):
    H = np.r_[np.linspace(H_min, 1.30, 14), 1.4, 1.6, 2.0]
    rows = [exact_wealth_moments(p, math.log(h), b=B, liq_bonus=BONUS, T=T) for h in H]
    D = json.load(open(ROOT / "results/merged/revision_moderate.json"))["overshoot_two_designs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    L = H / (H - B)
    a.plot(L, [r["mean_killed"] for r in rows], color=ORANGE, lw=2, label="zero recovery (killed)")
    a.plot(L, [r["mean_wealth_cc"] for r in rows], color=AQUA, lw=2, ls="--", label="continuous-crossing recovery")
    a.plot(L, [r["mean_wealth"] for r in rows], color=BLUE, lw=2, label="exact recovery (overshoot)")
    a.invert_xaxis()
    a.set_xlabel(r"initial leverage $L_0$")
    a.set_ylabel(r"$\mathbb{E}[W_T]$ (one month)")
    a.legend(fontsize=8, frameon=False, loc="lower left")
    s = [d["s"] for d in D]
    b.plot(s, [100 * d["A_rel"] for d in D], color=BLUE, lw=2, marker="o", ms=6,
           label="larger jumps, variance $\\propto s^2$")
    b.plot(s, [100 * d["B_rel"] for d in D], color=ORANGE, lw=2, marker="s", ms=6,
           label="larger, rarer jumps, variance fixed")
    b.axhline(-100, color="0.4", lw=0.8, ls=":")
    b.text(1.05, -96, "recovery wiped out", fontsize=7.5, color="0.35")
    b.set_xscale("log")
    b.set_xticks(s)
    b.set_xticklabels([f"{x:g}$\\times$" for x in s])
    b.set_xlabel("jump-size scale $s$")
    b.set_ylabel(r"overshoot correction to $\mathbb{E}[R_\tau]$ (%)")
    b.legend(fontsize=8, frameon=False, loc="lower left")
    for ax in (a, b):
        style(ax)
    fig.tight_layout()
    fig.savefig(LATEX / "fig_slide_recovery.pdf")
    plt.close(fig)


def fig_overshoot(p, H_min):
    u_star = -math.log(B * (1 + BONUS))
    law = overshoot_law(p, math.log(1.16), T)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
    u = np.linspace(0, 0.25, 400)
    dens = sum(P * r * np.exp(-r * u) for P, r in zip(law.p_jump, law.rates)) / law.p_liq
    a.plot(u, dens, color=BLUE, lw=2, label="jump overshoot (two exponential phases)")
    a.vlines(0, 0, dens.max() * 1.05, color=ORANGE, lw=3,
             label=f"creeping atom at $u=0$: {law.p_creep / law.p_liq:.0%} of liquidations")
    a.axvline(u_star, color="0.3", lw=1, ls="--")
    a.text(u_star + 0.004, dens.max() * 0.05, f"bad debt\n$u\\geq u^\\star={u_star:.2f}$", fontsize=8, color="0.25")
    a.set_yscale("log")
    a.set_ylim(1e-6, dens.max() * 3)
    a.set_xlabel(r"overshoot $u=-h_\tau$ below the barrier")
    a.set_ylabel(r"density given liquidation ($H_0=1.16$)")
    a.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=1)
    H = np.linspace(H_min, 1.35, 12)
    bad = [overshoot_law(p, math.log(h), T).tail(u_star) for h in H]
    b.semilogy(H / (H - B), bad, color=BLUE, lw=2, marker="o", ms=4)
    b.invert_xaxis()
    b.set_xlabel(r"initial leverage $L_0$")
    b.set_ylabel(r"$\mathbb{P}(\text{bad debt},\ \tau\leq T)$")
    for ax in (a, b):
        style(ax)
    fig.tight_layout()
    fig.savefig(LATEX / "fig_slide_overshoot.pdf")
    plt.close(fig)


def budget_leverage(p, nu, H_min, budget=0.05):
    q = with_price_drift_view(p, mu1=p.mu2 + nu, mu2=p.mu2)
    inv = TalbotInverter(M=32)

    def p_liq(H):
        s = UnitExposureLongShortStrategy(h0=math.log(H), market=MarketParams(b=B, S10=1, S20=1), T=T)
        return 1.0 - ConditionalMoments(params=q, strategy=s, inverter=inv).p_surv()

    lo, hi = H_min, 5.0
    if p_liq(lo) <= budget:
        return lo / (lo - B)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if p_liq(mid) <= budget else (mid, hi)
    return hi / (hi - B)


def fig_rules(p, H_min):
    lc = json.load(open(ROOT / "results/breakeven_drift.json"))["calibrations"]["headline_4h"]["leverage_curve"]
    nu = np.array(lc["nu"])
    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    ax.plot(nu, [budget_leverage(p, v, H_min) for v in nu], color=AQUA, lw=2.4,
            label=r"liquidation budget $p_{\mathrm{liq}}\leq5\%$")
    for key, col, ls, lab in (("0.5", BLUE, "-", r"mean--variance $\alpha=0.5$"),
                              ("2.0", BLUE, ":", r"mean--variance $\alpha=2$"),
                              ("kelly", ORANGE, "-", "Kelly"),):
        ax.step(nu, lc[key], where="mid", color=col, ls=ls, lw=2, label=lab)
    kelly = np.array(lc["kelly"])
    ax.step(nu, 1 + (kelly - 1) / 2, where="mid", color=ORANGE, ls="--", lw=1.6, label="half Kelly")
    ax.axvline(-0.025, color="0.55", lw=0.8)
    ax.text(-0.023, 3.2, "no view\n(carry only)", fontsize=7.5, color="0.35")
    ax.axvline(0.103, color="0.3", lw=0.8, ls="--")
    ax.text(0.106, 3.2, "sample drift", fontsize=7.5, color="0.25")
    ax.set_xlabel(r"drift view $\nu=\mu_1-\mu_2$ (per year)")
    ax.set_ylabel(r"selected initial leverage $L_0$")
    ax.set_ylim(0.9, 3.5)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
    style(ax)
    fig.tight_layout()
    fig.savefig(LATEX / "fig_slide_rules.pdf")
    plt.close(fig)


def main():
    p, H_min = benchmark()
    fig_recovery(p, H_min)
    print("saved fig_slide_recovery.pdf", flush=True)
    fig_overshoot(p, H_min)
    print("saved fig_slide_overshoot.pdf", flush=True)
    fig_rules(p, H_min)
    print("saved fig_slide_rules.pdf", flush=True)


if __name__ == "__main__":
    main()

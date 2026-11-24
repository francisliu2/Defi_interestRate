"""Full versus partial liquidation at the budget-rule buffers (referee comment M9).

On the same simulated paths of the benchmark model, terminal wealth per unit equity under:

* ``model``    -- the paper's convention: the whole debt is repaid at the first crossing,
                  recovery R_tau = V1 - (1 + bonus) V2 is taken in cash (eq. wealth);
* ``full_held``-- the same close-out, the residual collateral held unlevered to T
                  (the realised backtest's ``full`` mode);
* ``aave``     -- Aave v3: a keeper repays 50% of the debt (100% once HF <= 0.95) and seizes
                  the repayment plus bonus in collateral; the rest of the book runs on and
                  can be liquidated again.

Paths: Kou dynamics on a fine grid (barrier checked at every step, after jumps), so the
three rules see identical crossings. The analytic E[W_T] of the model convention
(exact_wealth_moments) is reported as a check on the simulation.

Writes results/partial_liquidation_gap.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.overshoot_recovery import exact_wealth_moments  # noqa: E402

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
T, B, BONUS = 1.0 / 12.0, 0.78, 0.05
_rules = json.load(open(Path(__file__).resolve().parent.parent / "results/decision_rules.json"))
BUFFERS = {f"p_bar={r['p_bar']:.2f}": round(r["H0"], 4) for r in _rules["liquidation_budget"]}   # Table 6 budget rows
N_PATHS, N_STEPS, SEED = 100_000, 2_000, 7


def kou_jump(rng, lam, prob, ep, en, n, dt):
    nj = rng.poisson(lam * dt, size=n)
    nu = rng.binomial(nj, prob)
    nd = nj - nu
    up = np.where(nu > 0, rng.gamma(np.maximum(nu, 1), ep), 0.0)
    dn = np.where(nd > 0, rng.gamma(np.maximum(nd, 1), en), 0.0)
    return up - dn


def simulate(p, H0):
    rng = np.random.default_rng(SEED)
    dt, sdt = T / N_STEPS, math.sqrt(T / N_STEPS)
    sq = math.sqrt(1.0 - p.rho ** 2)
    x = B / (H0 - B)                         # debt per unit equity; collateral 1 + x
    X1 = np.zeros(N_PATHS)
    X2 = np.zeros(N_PATHS)
    # model / full_held: closed at the first crossing
    closed = np.zeros(N_PATHS, bool)
    w_model = np.zeros(N_PATHS)
    units_held = np.zeros(N_PATHS)           # residual collateral units (in e^{X1} terms)
    # aave: positions in units of e^{X1} (collateral) and e^{X2} (debt)
    a1 = np.full(N_PATHS, 1.0 + x)
    a2 = np.full(N_PATHS, x)
    a_liq = np.zeros(N_PATHS, bool)
    a_dead = np.zeros(N_PATHS, bool)
    for _ in range(N_STEPS):
        w1 = rng.standard_normal(N_PATHS)
        w2 = rng.standard_normal(N_PATHS)
        X1 += p.muX1 * dt + p.sigma1 * sdt * w1 + kou_jump(rng, p.lam1, p.p1, p.eta1_pos, p.eta1_neg, N_PATHS, dt)
        X2 += p.muX2 * dt + p.sigma2 * sdt * (p.rho * w1 + sq * w2) + kou_jump(
            rng, p.lam2, p.p2, p.eta2_pos, p.eta2_neg, N_PATHS, dt)
        e1, e2 = np.exp(X1), np.exp(X2)
        # full close-out at the first crossing
        hit = (~closed) & (B * (1.0 + x) * e1 < x * e2)
        if hit.any():
            R = (1.0 + x) * e1[hit] - (1.0 + BONUS) * x * e2[hit]
            w_model[hit] = R
            units_held[hit] = np.maximum(R, 0.0) / e1[hit]
            closed |= hit
        # Aave partial liquidation, repeated within the step until the book is healthy
        for _ in range(20):
            under = (~a_dead) & (a2 > 0) & (B * a1 * e1 < a2 * e2)
            if not under.any():
                break
            hf = B * a1[under] * e1[under] / (a2[under] * e2[under])
            frac = np.where(hf <= 0.95, 1.0, 0.5)
            repay = frac * a2[under] * e2[under]
            seize = repay * (1.0 + BONUS) / e1[under]
            idx = np.flatnonzero(under)
            wiped = seize >= a1[idx]
            a_liq[idx] = True
            a_dead[idx[wiped]] = True
            a1[idx[wiped]] = 0.0
            a2[idx[wiped]] = 0.0
            ok = idx[~wiped]
            a1[ok] -= seize[~wiped]
            a2[ok] -= repay[~wiped] / e2[ok]
    e1, e2 = np.exp(X1), np.exp(X2)
    surv = ~closed
    w_model[surv] = (1.0 + x) * e1[surv] - x * e2[surv]
    w_held = np.where(closed, units_held * e1, w_model)
    w_aave = a1 * e1 - a2 * e2

    def stats(w, liq):
        return {"mean": float(w.mean()), "sd": float(w.std(ddof=1)),
                "se_mean": float(w.std(ddof=1) / math.sqrt(N_PATHS)), "p_liquidated": float(liq.mean()),
                "mean_given_liquidated": float(w[liq].mean()) if liq.any() else None}

    return {"model": stats(w_model, closed), "full_held": stats(w_held, closed), "aave": stats(w_aave, a_liq),
            "aave_minus_model_mean": float((w_aave - w_model).mean()),
            "aave_minus_model_se": float((w_aave - w_model).std(ddof=1) / math.sqrt(N_PATHS))}


def main():
    blob = json.load(open(ROOT / "results/params_WBTC_WETH_benchmark.json"))
    p = KouParams(**{k: blob["params"][k] for k in KEYS})
    out = {"T": T, "b": B, "bonus": BONUS, "n_paths": N_PATHS, "n_steps": N_STEPS, "rows": {}}
    for name, H0 in BUFFERS.items():
        sim = simulate(p, H0)
        sim["H0"] = H0
        sim["L0"] = H0 / (H0 - B)
        sim["analytic_model_mean"] = exact_wealth_moments(p, math.log(H0), b=B, liq_bonus=BONUS, T=T)["mean_wealth"]
        out["rows"][name] = sim
        m, h, a = sim["model"], sim["full_held"], sim["aave"]
        print(f"{name} H0={H0} L0={sim['L0']:.2f}: p_liq {m['p_liquidated']:.3f} | E[W] model {m['mean']:.4f} "
              f"(analytic {sim['analytic_model_mean']:.4f}), held {h['mean']:.4f}, aave {a['mean']:.4f} | "
              f"sd model {m['sd']:.4f} aave {a['sd']:.4f} | aave-model {sim['aave_minus_model_mean']:+.4f} "
              f"+- {sim['aave_minus_model_se']:.4f}", flush=True)
    json.dump(out, open(ROOT / "results/partial_liquidation_gap.json", "w"), indent=2)
    print("SAVED results/partial_liquidation_gap.json")


if __name__ == "__main__":
    main()

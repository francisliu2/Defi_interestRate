"""Independent Monte Carlo check of Table 3 (exact recovery under jump overshoot), item (a) of the
11 Dec fix-up: is the -106% correction at s=20 a bug or real?

Simulates the bivariate Kou model (benchmark params of a given run, jump sizes scaled by s,
Design A = intensity fixed, Design B = intensity / s^2) on a fine grid with exact compound-Poisson
increments (Poisson counts, Gamma sums of exponential sizes), records the actual leg values at the
first step with h_t <= 0 and the recovery R = A e^{X1} - B e^{X2}, and compares
E[R 1{tau<=T}], E[R | tau<=T] and P(R<=0, tau<=T) with the Laplace values.
Diffusive crossings inside a step are missed (biases p_liq down slightly); jump crossings and
their overshoot are exact at the step end.

Usage: python jobs/overshoot_mc_check.py PARAMS_JSON OUT_JSON
"""
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.overshoot_recovery import exact_wealth_moments  # noqa: E402

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
T, H0, N_STEPS, N_PATHS, SEED = 1 / 12, 1.16, 2000, 100_000, 7


def scaled(p, s, design):
    d = {k: getattr(p, k) for k in KEYS}
    for k in ("eta1_pos", "eta1_neg", "eta2_pos", "eta2_neg"):
        d[k] *= s
    if design == "B":
        d["lam1"] /= s ** 2
        d["lam2"] /= s ** 2
    return KouParams(**d)


def jumps(rng, n, lam, p, ep, en, dt):
    N = rng.poisson(lam * dt, n)
    up = rng.binomial(N, p)
    dn = N - up
    return rng.gamma(np.maximum(up, 1e-300), ep) * (up > 0) - rng.gamma(np.maximum(dn, 1e-300), en) * (dn > 0)


def mc(p, b, liq):
    rng = np.random.default_rng(SEED)
    dt = T / N_STEPS
    x1 = np.zeros(N_PATHS); x2 = np.zeros(N_PATHS)
    alive = np.ones(N_PATHS, bool); R = np.zeros(N_PATHS); liqd = np.zeros(N_PATHS, bool)
    h0 = math.log(H0); A = H0 / (H0 - b); B = (1 + liq) * b / (H0 - b)
    c = math.sqrt(1 - p.rho ** 2)
    for _ in range(N_STEPS):
        n = alive.sum()
        if n == 0:
            break
        z1 = rng.standard_normal(n); z2 = p.rho * z1 + c * rng.standard_normal(n)
        x1[alive] += p.muX1 * dt + p.sigma1 * math.sqrt(dt) * z1 + jumps(rng, n, p.lam1, p.p1, p.eta1_pos, p.eta1_neg, dt)
        x2[alive] += p.muX2 * dt + p.sigma2 * math.sqrt(dt) * z2 + jumps(rng, n, p.lam2, p.p2, p.eta2_pos, p.eta2_neg, dt)
        hit = alive & (h0 + x1 - x2 <= 0)
        R[hit] = A * np.exp(x1[hit]) - B * np.exp(x2[hit])
        liqd |= hit; alive &= ~hit
    Rl = R[liqd]
    return {"p_liq": liqd.mean(), "E_R1": R.mean(), "E_R1_se": R.std() / math.sqrt(N_PATHS),
            "E_R_given_liq": Rl.mean() if len(Rl) else float("nan"),
            "P_bad_debt": (liqd & (R <= 0)).mean()}


def main(params_json, out_json):
    blob = json.load(open(params_json))
    base = KouParams(**{k: blob["params"][k] for k in KEYS})
    b, liq = blob["aave_constraint"]["b"], blob["aave_constraint"].get("liq_bonus", 0.05)
    rows = []
    for design in ("A", "B"):
        for s in (1.0, 3.0, 10.0, 20.0):
            p = scaled(base, s, design)
            w = exact_wealth_moments(p, math.log(H0), b=b, liq_bonus=liq, T=T)
            m = mc(p, b, liq)
            row = {"design": design, "s": s, "lap_p_liq": w["p_liq"], "lap_E_R1": w["E_recovery"],
                   "lap_E_R1_cc": w["E_recovery_cc"], "rel_corr": w["E_recovery"] / w["E_recovery_cc"] - 1,
                   **{"mc_" + k: v for k, v in m.items()},
                   "eta1_neg": p.eta1_neg, "eta2_pos": p.eta2_pos, "u_star": -math.log(b * (1 + liq))}
            rows.append(row)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump({"params_file": str(params_json), "H0": H0, "n_steps": N_STEPS, "n_paths": N_PATHS,
               "seed": SEED, "rows": rows}, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

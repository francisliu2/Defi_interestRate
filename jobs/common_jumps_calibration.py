"""Calibrate the common-jump extension and recompute the paper's key outputs (referee comment M2).

For the three WBTC/WETH calibrations of the paper (headline four-hour window, full daily
history, four-hourly from 2024) the bivariate Kou model with an added common jump component
(optimal_long_short/common_jumps.py) is fitted with the paper's ECF pipeline: same
EWM-demeaned returns, frequency grid, weights, bounds, soft anchors and, in the moment-matched
variants, the same relative penalty on the annualised variances and covariance that the paper's
estimator carries (Appendix B); the ECF-only variants drop that penalty, which is the diagnostic
of Appendix D. The anchors act on
each leg's marginal jump law (idiosyncratic plus common intensity, intensity-weighted mean
sizes), as they acted on the independent model's, so the split between idiosyncratic and
common jumps is decided by co-movement in the joint characteristic function alone.
Starts: the stored independent fit with common jumps seeded from co-exceedances, plus
perturbations.

Reported for each calibration -- the paper's fit (independent, moment-matched), independent
and common jumps without the moment penalty, and common jumps with it: ECF objective,
annualised leg variances, covariance and spread variance against the sample, the Kelly
break-even nu* against the realised one, and liquidation probabilities at the paper's buffers.

Writes results/common_jumps.json.
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))
from calibrate_btc_eth import CALIB_BOUNDS, EWM_DEMEAN_SPAN, ewm_demean_returns, load_merged_data, compute_returns  # noqa: E402
from optimal_long_short.calibration.ecf_objective import empirical_cf, sample_second_moments  # noqa: E402
from optimal_long_short.calibration.frequency_grid import StandardizedCalibrationGrid  # noqa: E402
from optimal_long_short.calibration.initializer import _lambda_from_moments, initialize, pot_anchors  # noqa: E402
from optimal_long_short.calibration.transforms import nat_to_unc, params_to_theta, unc_to_params  # noqa: E402
from optimal_long_short.common_jumps import CommonJumpKilledMoments, CommonJumpParams  # noqa: E402
from optimal_long_short.full_history import pair_panel  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.utils.helpers import rate_adjusted_params  # noqa: E402

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
LAM_W, ETA_W = 0.05, 0.02                       # the paper's kappa_lambda, kappa_eta
MOM_W = 1.0                                     # weight of the relative moment misfit (M3(a))
VARIANTS = {"ecf_independent": (False, False), "ecf_common": (True, False), "moments_common": (True, True)}
EC_MAX = CALIB_BOUNDS.eta_pos2_max              # same moment cap as the idiosyncratic upward means
EXTRA_BOUNDS = [(math.log(0.1), math.log(2000.0)), (-6.0, 6.0)] + [(math.log(1e-4), math.log(EC_MAX))] * 4
N_STARTS, SEED = 12, 42
T, B = 1.0 / 12.0, 0.78
H0S = (0.05, 0.07, 0.10, 0.15, 0.25)


def unpack(x):
    base = unc_to_params(x[:13], CALIB_BOUNDS)
    lc, pc_logit, a, b_, c, d = x[13:]
    return CommonJumpParams(base, math.exp(lc), 1.0 / (1.0 + math.exp(-pc_logit)),
                            math.exp(a), math.exp(b_), math.exp(c), math.exp(d))


def marginal_jump_law(cp):
    """Total intensity and intensity-weighted mean up/down sizes of each leg's jumps."""
    p = cp.base
    out = []
    for lam, pr, ep, en, ecp, ecn in ((p.lam1, p.p1, p.eta1_pos, p.eta1_neg, cp.ec1_pos, cp.ec1_neg),
                                      (p.lam2, p.p2, p.eta2_pos, p.eta2_neg, cp.ec2_pos, cp.ec2_neg)):
        up_i, up_c = lam * pr, cp.lamc * cp.pc
        dn_i, dn_c = lam * (1 - pr), cp.lamc * (1 - cp.pc)
        out.append((lam + cp.lamc, (up_i * ep + up_c * ecp) / (up_i + up_c),
                    (dn_i * en + dn_c * ecn) / (dn_i + dn_c)))
    return out


def objective(x, phi_hat, dt, freqs, weights, anch, target=None):
    try:
        cp = unpack(x)
        model = np.exp(dt * cp.levy_khintchine(freqs[:, 0], freqs[:, 1]))
    except (ValueError, OverflowError, ZeroDivisionError):
        return 1e100
    if not np.all(np.isfinite(model)):
        return 1e100
    diff = phi_hat - model
    val = float(np.real(np.dot(weights, diff * np.conj(diff)))) / float(np.sum(weights))
    (L1, u1, d1), (L2, u2, d2) = marginal_jump_law(cp)
    val += LAM_W * ((math.log(L1) - anch["log_lam1"]) ** 2 + (math.log(L2) - anch["log_lam2"]) ** 2)
    val += ETA_W * ((math.log(u1) - anch["log_ep1"]) ** 2 + (math.log(d1) - anch["log_en1"]) ** 2
                    + (math.log(u2) - anch["log_ep2"]) ** 2 + (math.log(d2) - anch["log_en2"]) ** 2)
    if target is not None:          # M3(a): reproduce the sample variances and covariance
        m = cp.leg_moments()
        val += MOM_W * sum(((m[k] - target[k]) / target[k]) ** 2 for k in ("var1", "var2", "cov"))
    return val if math.isfinite(val) else 1e100


def coexceedance_seed(r1, r2, dt):
    z1, z2 = r1 / r1.std(), r2 / r2.std()
    up = (z1 > 2.5) & (z2 > 2.5)
    dn = (z1 < -2.5) & (z2 < -2.5)
    n = int(up.sum() + dn.sum())
    years = len(r1) * dt
    lamc = max(n / years, 1.0)
    pc = (up.sum() + 0.5) / (n + 1.0)
    pick = lambda r, m, s: float(np.clip(np.mean(np.abs(r[m])) if m.any() else 3 * s, 1e-3, 0.8 * EC_MAX))  # noqa: E731
    return lamc, pc, pick(r1, up, r1.std()), pick(r1, dn, r1.std()), pick(r2, up, r2.std()), pick(r2, dn, r2.std())


def _one(args):
    x0, data, bounds = args
    res = minimize(objective, x0, args=data, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-9})
    return float(res.fun), res.x


def fit(r1, r2, dt, indep: KouParams, common=True, moments=False, n_starts=N_STARTS, parallel=True):
    """ECF fit (plus soft anchors); ``common=False`` freezes the common component at a negligible
    size, ``moments=True`` adds the variance/covariance penalty."""
    freqs, weights, _, _ = StandardizedCalibrationGrid().build_from_returns(r1, r2)
    phi_hat = empirical_cf(r1, r2, freqs)
    th0 = initialize(r1, r2, dt, CALIB_BOUNDS, None)
    eta = pot_anchors(r1, r2, dt, bounds=CALIB_BOUNDS)
    anch = {"log_lam1": math.log(max(_lambda_from_moments(r1, dt, th0[1], CALIB_BOUNDS.lambda_min,
                                                         CALIB_BOUNDS.lambda_max), 1e-12)),
            "log_lam2": math.log(max(_lambda_from_moments(r2, dt, th0[7], CALIB_BOUNDS.lambda_min,
                                                         CALIB_BOUNDS.lambda_max), 1e-12)), **eta}
    data = (phi_hat, dt, freqs, weights, anch, sample_moments(r1, r2, dt) if moments else None)
    x_ind = nat_to_unc(params_to_theta(indep), CALIB_BOUNDS)
    tiny = np.array([math.log(0.1), 0.0] + [math.log(1e-3)] * 4)
    f_ind = objective(np.concatenate([x_ind, tiny]), *data)
    bounds = CALIB_BOUNDS.unc_bounds() + (EXTRA_BOUNDS if common else [(t, t) for t in tiny])
    lamc, pc, a, b_, c, d = coexceedance_seed(r1, r2, dt)
    seed = np.array([math.log(lamc), math.log(pc / (1 - pc)), math.log(a), math.log(b_), math.log(c), math.log(d)])
    rng = np.random.default_rng(SEED)
    if not common:
        seed = tiny
    lo, hi = (np.array(v) for v in zip(*bounds))
    starts = [np.clip(np.concatenate([x_ind, seed]), lo, hi)]
    for _ in range(n_starts - 1):
        xs = np.concatenate([x_ind + rng.normal(0, 0.15, 13), seed + rng.normal(0, 0.5, 6) * common])
        starts.append(np.clip(xs, np.minimum(lo + 1e-6, hi), np.maximum(hi - 1e-6, lo)))
    if parallel:
        with Pool(min(n_starts, 7)) as pool:
            results = pool.map(_one, [(s, data, bounds) for s in starts])
    else:
        results = [_one((s, data, bounds)) for s in starts]
    best = min(results, key=lambda t: t[0])
    return unpack(best[1]), best[0], f_ind, [r[0] for r in results]


def sample_moments(r1, r2, dt):
    m = sample_second_moments(r1, r2, dt)           # the estimator's own definition
    return {**m, "corr": float(m["cov"] / math.sqrt(m["var1"] * m["var2"])),
            "var_spread": float(np.var(r1 - r2) / dt)}


def realised_breakeven(r1, r2, dt):
    """Model-free Kelly break-even as in jobs/realised_backtest.py: nu_hat minus the margin
    -log mean(R2/R1)/dt, from price returns (the carry cancels)."""
    nu_hat = (math.log(np.mean(np.exp(r1))) - math.log(np.mean(np.exp(r2)))) / dt
    return nu_hat + math.log(float(np.mean(np.exp(r2 - r1)))) / dt


def with_mu(cp, mu1, mu2):
    p = cp.base
    base = KouParams(**{**{k: getattr(p, k) for k in KEYS}, "mu1": mu1, "mu2": mu2})
    return CommonJumpParams(base, cp.lamc, cp.pc, cp.ec1_pos, cp.ec1_neg, cp.ec2_pos, cp.ec2_neg)


def p_liq_row(cp):
    return {str(h): CommonJumpKilledMoments(cp, h, B, T).p_liq() for h in H0S}


def datasets():
    hz = json.load(open(ROOT / "results/horizon_analysis.json"))["calibrations"]
    head = json.load(open(ROOT / "results/params_WBTC_WETH_headline.json"))
    bench = json.load(open(ROOT / "results/params_WBTC_WETH_benchmark.json"))["params"]
    df, meta = load_merged_data(ROOT / "data/AAVE/merged_wbtc_weth_4h.parquet")
    r1, r2, _, _ = compute_returns(df)
    out = {"headline_4h": (r1, r2, float(meta["dt_years"]), KouParams(**{k: head["params"][k] for k in KEYS}),
                           (bench["mu1"], bench["mu2"]))}
    from breakeven_drift import sample_drift_full
    d = sample_drift_full()                      # the long windows' drifts, as in Table 7
    for name, P in (("daily_full", pair_panel(freq="1D", start="2023-01-28")),
                    ("4h_2024", pair_panel(freq="4h", start="2024-01-01"))):
        out[name] = (P.returns["r1"].to_numpy(), P.returns["r2"].to_numpy(), P.dt_years,
                     KouParams(**{k: hz[name][k] for k in KEYS}), (d["mu1"], d["mu2"]))
    return out


def ecf_distance(cp, r1, r2, dt):
    freqs, weights, _, _ = StandardizedCalibrationGrid().build_from_returns(r1, r2)
    diff = empirical_cf(r1, r2, freqs) - np.exp(dt * cp.levy_khintchine(freqs[:, 0], freqs[:, 1]))
    return float(np.real(np.dot(weights, diff * np.conj(diff)))) / float(np.sum(weights))


def describe(cp, r1, r2, dt, mu):
    out = {"params": {**{k: getattr(cp.base, k) for k in KEYS if not k.startswith("mu")},
                      "lamc": cp.lamc, "pc": cp.pc, "ec1_pos": cp.ec1_pos, "ec1_neg": cp.ec1_neg,
                      "ec2_pos": cp.ec2_pos, "ec2_neg": cp.ec2_neg},
           "ecf_distance": ecf_distance(cp, r1, r2, dt), "moments": cp.leg_moments(),
           "kelly_breakeven": cp.kelly_breakeven(), "p_liq": p_liq_row(with_mu(cp, *mu))}
    return out


def main():
    res = {"config": {"lam_anchor_weight": LAM_W, "eta_anchor_weight": ETA_W, "moment_weight": MOM_W,
                      "n_starts": N_STARTS, "T": T, "b": B, "h0": H0S, "variants": VARIANTS},
           "calibrations": {}}
    for name, (r1raw, r2raw, dt, indep, bench_mu) in datasets().items():
        r1 = ewm_demean_returns(r1raw, EWM_DEMEAN_SPAN)
        r2 = ewm_demean_returns(r2raw, EWM_DEMEAN_SPAN)
        # liquidation probabilities: every model at the window's sample price-growth drifts
        mu = bench_mu
        row = {"sample": sample_moments(r1, r2, dt), "sample_raw": sample_moments(r1raw, r2raw, dt),
               "realised_breakeven": realised_breakeven(r1raw, r2raw, dt), "drifts_used": mu,
               "models": {"paper_independent": describe(CommonJumpParams.independent(indep), r1, r2, dt, mu)}}
        for var, (common, moments) in VARIANTS.items():
            t0 = time.time()
            cp, f, _, objs = fit(r1, r2, dt, indep, common=common, moments=moments)
            if not common:
                cp = CommonJumpParams.independent(cp.base)
            row["models"][var] = {**describe(cp, r1, r2, dt, mu), "objective": f, "starts": objs,
                                  "secs": time.time() - t0}
        res["calibrations"][name] = row
        sm = row["sample"]
        print(f"== {name}: sample var1 {sm['var1']:.3f} var2 {sm['var2']:.3f} cov {sm['cov']:.3f} "
              f"spread {sm['var_spread']:.3f}; realised nu* {row['realised_breakeven']:+.4f}", flush=True)
        for var, m in row["models"].items():
            mm, pp = m["moments"], m["params"]
            print(f"   {var:20s} ecf {m['ecf_distance']:.3e} var1 {mm['var1']:.3f} var2 {mm['var2']:.3f} "
                  f"cov {mm['cov']:.3f} spread {mm['var_spread']:.3f} nu* {m['kelly_breakeven']:+.4f} "
                  f"lamc {pp['lamc']:.1f} ec {pp['ec1_pos']:.3f}/{pp['ec1_neg']:.3f}/{pp['ec2_pos']:.3f}/"
                  f"{pp['ec2_neg']:.3f} rho {pp['rho']:.2f} lam {pp['lam1']:.0f}/{pp['lam2']:.0f} | p_liq "
                  + " ".join(f"{v:.3f}" for v in m["p_liq"].values()), flush=True)
    json.dump(res, open(ROOT / "results/common_jumps.json", "w"), indent=2, default=float)
    print("SAVED results/common_jumps.json")


if __name__ == "__main__":
    main()

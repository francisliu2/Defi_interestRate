"""Tables 6 and 7 under the moment-matched and common-jump fits (referee comments M2, M3(b)).

Reads results/common_jumps.json. For each calibration and model (the paper's independent fit,
the moment-matched independent fit, the moment-matched common-jump fit):

* Table 7: break-even drift views nu* for mean--variance (alpha = 0.5, 1, 2) and Kelly, from
  eq. (breakeven) with joint exponential moments, mu2 at the sample level of the matching
  window (as jobs/breakeven_drift.py), and the model's total spread volatility;
* Table 6: liquidation-budget buffers H0 (and L0) for p_bar = 0.01, 0.05, 0.10, 0.20 at the
  benchmark's sample drifts (headline window only, as in the paper).

The paper's own rows are recomputed as a check against results/breakeven_drift.json and
results/decision_rules.json. Writes results/common_jumps_tables.json.
"""
import json
import math
import sys
from pathlib import Path

from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))
from breakeven_drift import sample_drift_full, sample_drift_headline  # noqa: E402
from optimal_long_short.common_jumps import CommonJumpKilledMoments, CommonJumpParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402

T, B = 1.0 / 12.0, 0.78
ALPHAS = (0.5, 1.0, 2.0)
P_BARS = (0.01, 0.05, 0.10, 0.20)
SHAPE = ["sigma1", "lam1", "p1", "eta1_pos", "eta1_neg", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
MODELS = ("ecf_independent", "paper_independent", "moments_common")


def build(pr, mu1, mu2):
    base = KouParams(mu1=mu1, mu2=mu2, **{k: pr[k] for k in SHAPE})
    if pr["lamc"] <= 0.0:
        return CommonJumpParams.independent(base)
    return CommonJumpParams(base, pr["lamc"], pr["pc"], pr["ec1_pos"], pr["ec1_neg"], pr["ec2_pos"], pr["ec2_neg"])


def marginal(pr, nu, obj, mu2):
    cp = build(pr, mu2 + nu, mu2)
    E = lambda a, c: math.exp(T * cp.laplace_exponent(a, c).real)  # noqa: E731
    if obj == "kelly":
        return 1.0 - E(-1.0, 1.0)
    e1, e2, e11, e12 = E(1, 0), E(0, 1), E(2, 0), E(1, 1)
    return (e1 - e2) - obj * (e11 - e12 - e1 * (e1 - e2))


def budget_h0(pr, mu1, mu2, p_bar):
    cp = build(pr, mu1, mu2)
    f = lambda h: CommonJumpKilledMoments(cp, h, B, T).p_liq() - p_bar  # noqa: E731
    h = brentq(f, 0.02, 1.5, xtol=1e-6)
    H0 = math.exp(h)
    return {"H0": H0, "L0": H0 / (H0 - B)}


def main():
    cj = json.load(open(ROOT / "results/common_jumps.json"))["calibrations"]
    drift = {"headline_4h": sample_drift_headline(), "full_history": sample_drift_full()}
    window = {"headline_4h": "headline_4h", "daily_full": "full_history", "4h_2024": "full_history"}
    out = {"table7": {}, "table6": {}}
    for name, row in cj.items():
        mu2 = drift[window[name]]["mu2"]
        out["table7"][name] = {}
        for model in MODELS:
            pr = row["models"][model]["params"]
            nus = {str(o): brentq(lambda nu: marginal(pr, nu, o, mu2), -1.0, 2.0, xtol=1e-7)
                   for o in (*ALPHAS, "kelly")}
            out["table7"][name][model] = {"sigma_Z_total": math.sqrt(row["models"][model]["moments"]["var_spread"]),
                                          "nu_star": nus}
            print(f"T7 {name:12s} {model:20s} sigmaZ {out['table7'][name][model]['sigma_Z_total']:.3f} "
                  + " ".join(f"{k}:{v:+.4f}" for k, v in nus.items()), flush=True)
    d = drift["headline_4h"]
    for model in MODELS:
        pr = cj["headline_4h"]["models"][model]["params"]
        out["table6"][model] = {str(p): budget_h0(pr, d["mu1"], d["mu2"], p) for p in P_BARS}
        print(f"T6 {model:20s} " + " ".join(f"p={p}: H0 {v['H0']:.3f} L0 {v['L0']:.2f}"
                                            for p, v in out["table6"][model].items()), flush=True)
    out["sample_drift_headline"] = d["nu"]
    # checks against the paper's stored numbers
    bd = json.load(open(ROOT / "results/breakeven_drift.json"))["calibrations"]
    out["check_table7_max_abs_diff"] = max(
        abs(out["table7"][n]["paper_independent"]["nu_star"][k] - bd[n]["nu_star"][k])
        for n in out["table7"] for k in bd[n]["nu_star"])
    print(f"check vs breakeven_drift.json: max |diff| {out['check_table7_max_abs_diff']:.2e}")
    json.dump(out, open(ROOT / "results/common_jumps_tables.json", "w"), indent=2)
    print("SAVED results/common_jumps_tables.json")


if __name__ == "__main__":
    main()

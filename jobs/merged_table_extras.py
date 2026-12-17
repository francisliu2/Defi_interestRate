"""Columns added to the merged paper's Tables 3, 4 and 6 in revision.

* Table 4: unconditional E[W_T] and Var(W_T) with exact recovery at the tabulated buffers.
* Table 3: E[R_tau | tau <= T] = E[R_tau 1] / p_liq for both jump-scaling designs
  (from results/merged/revision_moderate.json).
* Table 6: H0 and p_liq at the mean--variance and Kelly selections
  (leverages from results/breakeven_drift.json, headline calibration at the sample drift).

Benchmark parameters (results/params_WBTC_WETH_benchmark.json), T = 1/12, b = 0.78,
bonus 0.05. Writes results/merged/table_extras.json.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optimal_long_short.laplace.inversion import TalbotInverter  # noqa: E402
from optimal_long_short.model.market_params import MarketParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.model.moments import ConditionalMoments  # noqa: E402
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy  # noqa: E402
from optimal_long_short.overshoot_recovery import exact_wealth_moments  # noqa: E402

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
T, B, BONUS = 1.0 / 12.0, 0.78, 0.05


def main():
    p = KouParams(**{k: json.load(open(ROOT / "results/params_WBTC_WETH_benchmark.json"))["params"][k]
                     for k in KEYS})
    inv = TalbotInverter(M=32)
    t3 = []
    for h0 in (0.07, 0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00):
        r = exact_wealth_moments(p, h0, b=B, liq_bonus=BONUS, T=T)
        t3.append({"h0": h0, "mean_wealth": r["mean_wealth"], "var_wealth": r["var_wealth"]})
    D = json.load(open(ROOT / "results/merged/revision_moderate.json"))["overshoot_two_designs"]
    t5 = [{"s": d["s"], "A_cond_recovery": d["A_Rex"] / d["A_p_liq"],
           "B_cond_recovery": d["B_Rex"] / d["B_p_liq"]} for d in D]

    def p_liq(H):
        s = UnitExposureLongShortStrategy(h0=math.log(H), market=MarketParams(b=B, S10=1, S20=1), T=T)
        return 1.0 - ConditionalMoments(params=p, strategy=s, inverter=inv).p_surv()

    lev = json.load(open(ROOT / "results/breakeven_drift.json"))["calibrations"]["headline_4h"][
        "optimal_leverage_at_nu_hat"]
    sel = {f"alpha={a}": lev[a] for a in ("0.5", "1.0", "2.0")}
    xk = lev["kelly"] - 1.0
    sel.update({"kelly": lev["kelly"], "half_kelly": 1 + xk / 2, "quarter_kelly": 1 + xk / 4})
    t6 = []
    for name, L in sel.items():
        H = B * L / (L - 1.0)
        t6.append({"rule": name, "L0": L, "H0": H, "p_liq": max(p_liq(H), 0.0)})
    out = {"table3_unconditional_wealth": t3, "table5_conditional_recovery": t5,
           "table6_selections": t6}
    path = ROOT / "results/merged/table_extras.json"
    json.dump(out, open(path, "w"), indent=2)
    for k, v in out.items():
        print(k, json.dumps(v)[:300])
    print(f"SAVED {path}")


if __name__ == "__main__":
    main()

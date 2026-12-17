"""Sensitivity of the liquidation probability to a governance change of the threshold b.

A change b -> b' leaves the holdings and the equity unchanged but rescales the health
factor, H -> H b'/b, so the position becomes the same book at the shifted buffer
h0 + log(b'/b): the depeg overlay of Appendix E.4 with the haircut log(b'/b). The change
is applied at the start of the month, the worst case for an announced change that takes
effect within it. A shifted buffer at or below zero is liquidatable at once.

Benchmark parameters (results/params_WBTC_WETH_benchmark.json), T = 1/12.
Writes results/threshold_sensitivity.json.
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

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
T = 1.0 / 12.0
B0 = 0.78
B_NEW = (0.73, 0.75, 0.78, 0.80, 0.83)
H0_GRID = (1.0685, 1.10, 1.16, 1.20, 1.30)


def main():
    blob = json.load(open(ROOT / "results/params_WBTC_WETH_benchmark.json"))
    p = KouParams(**{k: blob["params"][k] for k in KEYS})
    inv = TalbotInverter(M=32)

    def p_liq(h0):
        if h0 <= 0.0:
            return 1.0
        # survival depends only on the buffer; b is passed for the holding map only
        s = UnitExposureLongShortStrategy(h0=h0, market=MarketParams(b=B0, S10=1, S20=1), T=T)
        return 1.0 - ConditionalMoments(params=p, strategy=s, inverter=inv).p_surv()

    rows = []
    for H0 in H0_GRID:
        h0 = math.log(H0)
        row = {"H0": H0, "L0": H0 / (H0 - B0)}
        for b in B_NEW:
            row[f"p_liq_b={b}"] = p_liq(h0 + math.log(b / B0))
        rows.append(row)
        print(f"H0={H0:.4f} L0={row['L0']:.2f}  " +
              "  ".join(f"b'={b}: {row[f'p_liq_b={b}']:.3f}" for b in B_NEW), flush=True)
    json.dump({"b0": B0, "T": T, "b_new": B_NEW, "rows": rows,
               "note": "change applied at t=0; p_liq=1 when the shifted buffer is <= 0"},
              open(ROOT / "results/threshold_sensitivity.json", "w"), indent=2)
    print("SAVED results/threshold_sensitivity.json")


if __name__ == "__main__":
    main()

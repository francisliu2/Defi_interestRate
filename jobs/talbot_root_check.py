"""Root classification on the Talbot contour (Assumption 5.1(ii), minor comment 3).

For each calibration and moment order k = 0, 1, 2, records every Laplace point the
inversion actually evaluates (Talbot nodes, shifted for growing moments exactly as in
optimal_long_short.model.moments) and checks that the degree-6 characteristic equation
psi_Z^(k)(gamma) = q has exactly three roots with positive and three with negative real
part there. Calibrations: the merged paper's benchmark and the two full-history fits.

Writes results/talbot_root_check.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optimal_long_short.laplace.inversion import TalbotInverter  # noqa: E402
from optimal_long_short.laplace.root_finder import CharacteristicRootFinder  # noqa: E402
from optimal_long_short.model.kou_model import KouZTiltedDynamics  # noqa: E402
from optimal_long_short.model.market_params import MarketParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.model.moments import ConditionalMoments  # noqa: E402
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy  # noqa: E402

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
T, B = 1.0 / 12.0, 0.78


class Recording(TalbotInverter):
    def __init__(self, M=32):
        super().__init__(M=M)
        self.points = []

    def invert(self, F, T):
        return super().invert(lambda q: (self.points.append(complex(q)), F(q))[1], T)


def calibrations():
    out = {"benchmark": json.load(open(ROOT / "results/params_WBTC_WETH_benchmark.json"))["params"]}
    hz = json.load(open(ROOT / "results/horizon_analysis.json"))["calibrations"]
    out.update({k: hz[k] for k in ("daily_full", "4h_2024")})
    return {k: KouParams(**{x: v[x] for x in KEYS}) for k, v in out.items()}


def main():
    res = {}
    for name, p in calibrations().items():
        for k in (0, 1, 2):
            for h0 in (0.07, 0.25):
                inv = Recording()
                cm = ConditionalMoments(params=p, strategy=UnitExposureLongShortStrategy(
                    h0=h0, market=MarketParams(b=B, S10=1, S20=1), T=T), inverter=inv)
                cm.p_surv() if k == 0 else cm.killed_moment(k)
                finder = CharacteristicRootFinder(KouZTiltedDynamics(params=p, k=k))
                bad, margin = 0, math.inf
                for q in inv.points:
                    roots = finder.find(q)
                    r = sorted(list(roots.positive) + list(roots.negative), key=lambda z: z.real,
                               reverse=True)
                    third, fourth = r[2].real, r[3].real
                    bad += int(not (third > 0 > fourth))
                    margin = min(margin, third, -fourth)
                res[f"{name}|k={k}|h0={h0}"] = {"nodes": len(inv.points), "violations": bad,
                                                "min_distance_to_axis": margin}
                print(f"{name:10s} k={k} h0={h0}: {len(inv.points)} nodes, violations {bad}, "
                      f"min |Re| of 3rd/4th root {margin:.3g}", flush=True)
    json.dump(res, open(ROOT / "results/talbot_root_check.json", "w"), indent=2)
    print("SAVED results/talbot_root_check.json")


if __name__ == "__main__":
    main()

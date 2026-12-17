"""Do the root-sign failures on the Talbot contour affect the inversion? (fix-up item c, 11 Dec)

For the recent-window benchmark (results/) and the full-history one (results/fullhistory_20261204/),
k = 0, 1, 2 and h0 = 0.07, 0.25:
  * the Talbot nodes (M = 32) at which the rank-ordered 3rd/4th roots of psi_Z^(k)(gamma) = q do not
    straddle the imaginary axis, with Re q there;
  * the inverted value with the transform at the failing nodes set to zero, and the largest
    |exp(qT) F(q)| among them.
If zeroing those nodes leaves the value unchanged to machine precision, the root classification there
cannot affect the result: the Talbot weight exp(qT) at Re q <= -700, T = 1/12, is below 1e-25.
(The de Hoog inverter of laplace/inversion.py was tried first and returns values of order 1e3 for
these transforms; it is not used.)
Writes results/fullhistory_20261204/talbot_root_impact.json.
"""
import json
import math
import sys
from pathlib import Path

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
T, B = 1 / 12, 0.78


def recording(cls, **kw):
    class R(cls):
        def __init__(self):
            super().__init__(**kw)
            self.points = []

        def invert(self, F, T):
            return super().invert(lambda q: (self.points.append(complex(q)), F(q))[1], T)
    return R()


class ZeroAt(TalbotInverter):
    def __init__(self, bad):
        super().__init__(M=32)
        self.bad, self.points, self.maxterm = set(bad), [], 0.0

    def invert(self, F, T):
        def G(q):
            if complex(q) in self.bad:
                v = F(q)
                self.maxterm = max(self.maxterm, abs(complex(v) * complex(__import__("cmath").exp(q * T))))
                return 0.0 * v
            return F(q)
        return super().invert(G, T)


def check(p, k, h0, inv):
    cm = ConditionalMoments(params=p, strategy=UnitExposureLongShortStrategy(
        h0=h0, market=MarketParams(b=B, S10=1, S20=1), T=T), inverter=inv)
    val = cm.p_surv() if k == 0 else cm.killed_moment(k)
    finder = CharacteristicRootFinder(KouZTiltedDynamics(params=p, k=k))
    bad, badq = [], []
    for q in inv.points:
        r = sorted(list(finder.find(q).positive) + list(finder.find(q).negative), key=lambda z: z.real, reverse=True)
        if not (r[2].real > 0 > r[3].real):
            bad.append(q.real); badq.append(q)
    return float(val), len(inv.points), bad, badq


def zeroed(p, k, h0, badq):
    inv = ZeroAt(badq)
    cm = ConditionalMoments(params=p, strategy=UnitExposureLongShortStrategy(
        h0=h0, market=MarketParams(b=B, S10=1, S20=1), T=T), inverter=inv)
    return float(cm.p_surv() if k == 0 else cm.killed_moment(k)), inv.maxterm


res = {}
for name, path in (("recent_window", "results/params_WBTC_WETH_benchmark.json"),
                   ("full_history", "results/fullhistory_20261204/params_WBTC_WETH_benchmark.json")):
    p = KouParams(**{x: json.load(open(ROOT / path))["params"][x] for x in KEYS})
    for k in (0, 1, 2):
        for h0 in (0.07, 0.25):
            vt, nt, bt, bq = check(p, k, h0, recording(TalbotInverter, M=32))
            vz, mt = zeroed(p, k, h0, bq)
            res[f"{name}|k={k}|h0={h0}"] = {"talbot": vt, "talbot_nodes": nt, "talbot_fail": len(bt),
                                             "talbot_fail_Re_q": bt, "zeroed": vz, "abs_diff": abs(vt - vz),
                                             "max_abs_weighted_term_at_failing_nodes": mt}
            print(f"{name:13s} k={k} h0={h0}: Talbot {vt:.10f} ({len(bt)}/{nt} fail, Re q {['%.0f' % x for x in bt]}) "
                  f"zeroed {vz:.10f} |diff| {abs(vt - vz):.1e} max|e^qT F| {mt:.1e}", flush=True)
json.dump(res, open(ROOT / "results/fullhistory_20261204/talbot_root_impact.json", "w"), indent=1)

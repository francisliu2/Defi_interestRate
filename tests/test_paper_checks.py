"""The paper's own numerical checks, as regression tests.

* Appendix D.5: the 6x6 regime resolvent reproduces the single-regime answer in the
  decoupled limit (q1 = q2 = 0) and with equal carries (coupling active).
* Section 7.2: at k = 0 the first-passage transform returns p_liq of the survival
  resolvent, and Hit(0, 0) = 1 - p_surv.
* Section 4 (Remark, no-shorting limit): E[Pi_T] -> exp(mu1 T) as h0 -> infinity.
* Section 6.1: Talbot inversion is stable in the number of nodes M.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))

from optimal_long_short.laplace.inversion import TalbotInverter  # noqa: E402
from optimal_long_short.model.market_params import MarketParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.model.moments import ConditionalMoments  # noqa: E402
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy  # noqa: E402
from optimal_long_short.overshoot_recovery import joint_hitting_moment  # noqa: E402

# Fixed test fixture: an earlier WBTC/WETH fit (ECF without the second-moment penalty), sample drifts.
P = KouParams(mu1=-0.3137, sigma1=0.2642, lam1=358.29, p1=0.7697, eta1_pos=0.00413, eta1_neg=0.00367,
              mu2=-0.4168, sigma2=0.3282, lam2=450.65, p2=0.4572, eta2_pos=0.01126, eta2_neg=0.00601,
              rho=0.8475)
B, T = 0.78, 1.0 / 12.0


def moments(h0, M=32):
    s = UnitExposureLongShortStrategy(h0=h0, market=MarketParams(b=B, S10=1.0, S20=1.0), T=T)
    return ConditionalMoments(params=P, strategy=s, inverter=TalbotInverter(M=M))


def test_regime_decoupled_limit():
    from validate_regime_switching import check_decoupled
    for row in check_decoupled():
        assert row["rel_err_state1"] < 1e-10 and row["rel_err_state2"] < 1e-10, row


def test_regime_equal_carry_matches_single_regime():
    from validate_regime_switching import check_constant_carry
    for row in check_constant_carry():
        assert row["rel_err_state1"] < 1e-10 and row["rel_err_state2"] < 1e-10, row


def test_first_passage_transform_at_k0():
    from validate_recovery import check_k0
    for row in check_k0():
        errs = [v for k, v in row.items() if "err" in k]
        assert errs and max(errs) < 1e-9, row


def test_hit00_equals_liquidation_probability():
    h0 = 0.07
    p_surv = moments(h0).p_surv()
    hit = joint_hitting_moment(P, 0.0, 0.0, h0, T, TalbotInverter(M=32))
    assert abs(hit - (1.0 - p_surv)) < 1e-9


def test_no_shorting_limit():
    m1 = moments(100.0).killed_moment(1)
    assert abs(m1 / math.exp(P.mu1 * T) - 1.0) < 1e-6


def test_talbot_stable_in_nodes():
    vals = [moments(0.07, M=M).p_surv() for M in (16, 24, 32, 48)]
    assert max(vals) - min(vals) < 1e-7

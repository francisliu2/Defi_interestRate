import math

import numpy as np
import pytest

from optimal_long_short.common_jumps import (CommonJumpKilledMoments, CommonJumpParams, SpreadPhases,
                                             simulate_spread_min)
from optimal_long_short.model.market_params import MarketParams
from optimal_long_short.model.model_params import KouParams
from optimal_long_short.model.moments import ConditionalMoments
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy

BASE = KouParams(mu1=0.10, sigma1=0.30, lam1=60.0, p1=0.55, eta1_pos=0.015, eta1_neg=0.018,
                 mu2=0.05, sigma2=0.40, lam2=50.0, p2=0.5, eta2_pos=0.02, eta2_neg=0.022, rho=0.8)
T, B = 1.0 / 12.0, 0.78


@pytest.mark.parametrize("h0", [0.07, 0.25])
def test_reduces_to_paper_solver(h0):
    s = UnitExposureLongShortStrategy(h0=h0, market=MarketParams(b=B, S10=1, S20=1), T=T)
    ref = ConditionalMoments(params=BASE, strategy=s)
    new = CommonJumpKilledMoments(CommonJumpParams.independent(BASE), h0, B, T)
    assert new.p_surv() == pytest.approx(ref.p_surv(), abs=1e-10)
    for k in (1, 2):
        assert new.killed_moment(k) == pytest.approx(ref.killed_moment(k), rel=1e-9)


def test_kelly_breakeven_reduces_and_solves_psi():
    cp = CommonJumpParams.independent(BASE)
    p = BASE
    m = lambda s: p.p1 / (1 - s * p.eta1_pos) + (1 - p.p1) / (1 + s * p.eta1_neg)  # noqa: E731
    closed = p.sigma1 ** 2 - p.rho * p.sigma1 * p.sigma2 + p.lam1 * (m(1) + m(-1) - 2)
    assert cp.kelly_breakeven() == pytest.approx(closed, abs=1e-12)
    # with common jumps, nu* is the drift spread at which Psi_M(-1, 1) = 0
    cj = CommonJumpParams(BASE, 8.0, 0.4, 0.03, 0.05, 0.04, 0.06)
    nu_star = cj.kelly_breakeven()
    fields = {k: getattr(BASE, k) for k in ("sigma1", "lam1", "p1", "eta1_pos", "eta1_neg", "mu2", "sigma2",
                                            "lam2", "p2", "eta2_pos", "eta2_neg", "rho")}
    shifted = CommonJumpParams(KouParams(mu1=BASE.mu2 + nu_star, **fields), 8.0, 0.4, 0.03, 0.05, 0.04, 0.06)
    assert abs(shifted.laplace_exponent(-1.0, 1.0)) < 1e-10


def test_spread_psi_matches_joint_exponent():
    cp = CommonJumpParams(BASE, 8.0, 0.4, 0.03, 0.05, 0.04, 0.06)
    for a, b in ((0.0, 0.0), (0.0, 1.0), (0.0, 2.0), (1.0, 0.0)):
        ph = SpreadPhases.from_params(cp, a, b)
        for s in (0.3, -0.7, 1.0 + 0.5j):
            want = cp.laplace_exponent(a + s, b - s) - cp.laplace_exponent(a, b)
            assert ph(s) == pytest.approx(want, abs=1e-9)


def test_common_jump_survival_matches_monte_carlo():
    cp = CommonJumpParams(BASE, 12.0, 0.4, 0.03, 0.04, 0.045, 0.06)
    h0 = 0.10
    exact = CommonJumpKilledMoments(cp, h0, B, T).p_liq()
    mc = simulate_spread_min(cp, T, h0, 40_000, 600, seed=1)
    se = math.sqrt(mc * (1 - mc) / 40_000)
    assert abs(mc - exact) < 4 * se + 0.003      # small one-sided discretisation bias allowed
    assert np.isfinite(exact) and 0 < exact < 1

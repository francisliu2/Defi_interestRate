import math

import pytest

from optimal_long_short.common_jumps import CommonJumpParams
from optimal_long_short.model.model_params import KouParams
from optimal_long_short.rebalancing import (constant_leverage_growth, health_at_leverage,
                                            periodic_reset_growth, simulate_rebalanced_growth)

BASE = KouParams(mu1=0.10, sigma1=0.30, lam1=60.0, p1=0.55, eta1_pos=0.015, eta1_neg=0.018,
                 mu2=0.05, sigma2=0.40, lam2=50.0, p2=0.5, eta2_pos=0.02, eta2_neg=0.022, rho=0.8)
B, BONUS = 0.78, 0.05


def g(L, p=BASE):
    return constant_leverage_growth(p, L, b=B, liq_bonus=BONUS)["g"]


def test_unlevered_growth_is_mean_log_return():
    p = BASE
    mean_x1 = p.muX1 + p.lam1 * (p.p1 * p.eta1_pos - (1 - p.p1) * p.eta1_neg)
    assert g(1.0) == pytest.approx(mean_x1, abs=1e-10)


def test_derivative_at_one_is_kelly_breakeven_gap():
    eps = 1e-5
    slope = (g(1 + eps) - g(1 - eps)) / (2 * eps)
    nu_star = CommonJumpParams.independent(BASE).kelly_breakeven()
    assert slope == pytest.approx((BASE.mu1 - BASE.mu2) - nu_star, abs=1e-7)


def test_pure_diffusion_matches_merton():
    p = KouParams(mu1=0.10, sigma1=0.30, lam1=1e-9, p1=0.5, eta1_pos=0.01, eta1_neg=0.01,
                  mu2=0.05, sigma2=0.40, lam2=1e-9, p2=0.5, eta2_pos=0.01, eta2_neg=0.01, rho=0.8)
    L = 2.0
    V = L ** 2 * 0.09 + (L - 1) ** 2 * 0.16 - 2 * L * (L - 1) * 0.8 * 0.12
    assert g(L, p) == pytest.approx(L * 0.10 - (L - 1) * 0.05 - 0.5 * V, abs=1e-8)


def test_liquidating_jump_rate_uses_the_held_buffer():
    L = 3.0
    h = math.log(health_at_leverage(L, B))
    r = constant_leverage_growth(BASE, L, b=B, liq_bonus=BONUS)["liquidating_jumps_per_year"]
    expected = (BASE.lam1 * (1 - BASE.p1) * math.exp(-h / BASE.eta1_neg)
                + BASE.lam2 * BASE.p2 * math.exp(-h / BASE.eta2_pos))
    assert r == pytest.approx(expected, rel=1e-12)


def test_monte_carlo_agrees_with_closed_form():
    rows = simulate_rebalanced_growth(BASE, (1.0, 1.5, 2.5), b=B, liq_bonus=BONUS, dt=1 / (365 * 24),
                                      years=0.25, n_paths=4000, seed=2)
    for r in rows[1:]:
        exact = g(r["L"]) - g(1.0)
        assert abs(r["excess_cv"] - exact) < 4 * r["se_excess_cv"] + 2e-4


def test_daily_reset_approaches_continuous_rebalancing():
    L = 2.0
    r = periodic_reset_growth(BASE, math.log(health_at_leverage(L, B)), b=B, liq_bonus=BONUS, Delta=1 / 365)
    assert r["g"] == pytest.approx(g(L), abs=2e-3)


COMMON = CommonJumpParams(BASE, 20.0, 0.45, 0.02, 0.025, 0.018, 0.022)


def test_common_jump_derivative_is_kelly_breakeven_gap():
    eps = 1e-5
    slope = (g(1 + eps, COMMON) - g(1 - eps, COMMON)) / (2 * eps)
    assert slope == pytest.approx((BASE.mu1 - BASE.mu2) - COMMON.kelly_breakeven(), abs=1e-8)


def test_common_jump_unlevered_growth_and_monte_carlo():
    from optimal_long_short.rebalancing import mean_log_increments
    assert g(1.0, COMMON) == pytest.approx(mean_log_increments(COMMON)[0], abs=1e-10)
    rows = simulate_rebalanced_growth(COMMON, (1.0, 2.0, 3.0), b=B, liq_bonus=BONUS, dt=1 / (365 * 24),
                                      years=0.25, n_paths=4000, seed=3)
    for r in rows[1:]:
        assert abs(r["excess_cv"] - (g(r["L"], COMMON) - g(1.0, COMMON))) < 4 * r["se_excess_cv"] + 2e-4


@pytest.mark.parametrize("params", [BASE, COMMON])
def test_mean_variance_breakevens_agree_to_first_order(params):
    from optimal_long_short.rebalancing import breakeven, mv_marginal_rebalanced, mv_marginal_static
    for alpha in (0.5, 2.0):
        static = breakeven(params, mv_marginal_static, alpha=alpha, T=1 / 12)
        rebal = breakeven(params, mv_marginal_rebalanced, alpha=alpha, T=1 / 12)
        short = breakeven(params, mv_marginal_rebalanced, alpha=alpha, T=1e-4)
        assert abs(static - rebal) < 0.01
        assert short == pytest.approx(breakeven(params, mv_marginal_static, alpha=alpha, T=1e-4), abs=1e-5)


def test_trading_cost_drag_is_linear_in_kappa_at_small_cost():
    from optimal_long_short.rebalancing import reset_trading_cost
    a = reset_trading_cost(BASE, 1.5, Delta=1 / 365, kappa=1e-4, n=50_000, seed=1)
    b = reset_trading_cost(BASE, 1.5, Delta=1 / 365, kappa=2e-4, n=50_000, seed=1)
    assert b["drag"] == pytest.approx(2 * a["drag"], rel=1e-3)
    assert b["marginal_drag"] == pytest.approx(2 * a["marginal_drag"], rel=1e-12)


def test_trading_cost_marginal_is_derivative_of_drag():
    from optimal_long_short.rebalancing import reset_trading_cost
    eps = 1e-4
    d = reset_trading_cost(BASE, 1 + eps, Delta=7 / 365, kappa=1e-3, n=100_000, seed=4)
    assert d["drag"] / eps == pytest.approx(d["marginal_drag"], rel=2e-3)

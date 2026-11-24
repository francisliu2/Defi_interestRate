"""Mechanics of the hourly replay in jobs/realised_backtest.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "jobs"))
from realised_backtest import roll_mask, simulate  # noqa: E402

B, BONUS = 0.8, 0.05


def run(S1, S2, L, full=False, s1=0.0, r2=0.0, cost=0.0):
    n = len(S1)
    return simulate(np.asarray(S1, float), np.asarray(S2, float), np.full(n, s1), np.full(n, r2),
                    roll_mask(n, 0, 0), L, np.full(n, B), np.full(n, BONUS), np.full(n, 10.0),
                    full, cost)[:3]


def test_flat_prices_keep_equity():
    eq, nliq, ruined = run([1.0] * 50, [1.0] * 50, 3.0)
    assert np.allclose(eq, 1.0) and nliq == 0 and not ruined


def test_interest_accrual():
    n = 8761
    eq, _, _ = run([1.0] * n, [1.0] * n, 2.0, s1=0.03, r2=0.05)
    # collateral 2 at 3%, debt 1 at 5%, one year
    assert abs(eq[-1] - (2 * np.exp(0.03) - np.exp(0.05))) < 1e-9


def test_partial_liquidation_close_factor():
    # L=3: n1=3, n2=2, HF = 0.8*3/2 = 1.2; S1 0.8 -> HF 0.96 (> 0.95): 50% close
    eq, nliq, ruined = run([1.0, 0.8], [1.0, 1.0], 3.0)
    repay = 1.0
    n1 = 3 - repay * (1 + BONUS) / 0.8
    assert nliq == 1 and not ruined
    assert abs(eq[-1] - (n1 * 0.8 - 1.0)) < 1e-12
    assert B * n1 * 0.8 / 1.0 >= 1.0          # health restored


def test_full_close_below_095_and_full_mode():
    # S1 0.78 -> HF 0.936 <= 0.95: whole debt repaid
    eq, nliq, _ = run([1.0, 0.78], [1.0, 1.0], 3.0)
    assert nliq == 1 and abs(eq[-1] - (3 * 0.78 - 2 * (1 + BONUS))) < 1e-12
    eq_f, nliq_f, _ = run([1.0, 0.8], [1.0, 1.0], 3.0, full=True)
    assert nliq_f == 1 and abs(eq_f[-1] - (3 * 0.8 - 2 * (1 + BONUS))) < 1e-12


def test_bad_debt_ruins():
    eq, _, ruined = run([1.0, 0.5, 2.0], [1.0, 1.0, 1.0], 3.0)
    assert ruined and eq[-1] == 0.0


def test_threshold_cut_triggers_liquidation():
    # L=3 at b=0.8: HF = 1.2; a governance cut to b=0.6 at t=1 gives HF = 0.9 <= 0.95
    n = 3
    b = np.array([0.8, 0.6, 0.6])
    eq, nliq, _, _ = simulate(np.ones(n), np.ones(n), np.zeros(n), np.zeros(n), roll_mask(n, 0, 0),
                           3.0, b, np.full(n, BONUS), np.full(n, 10.0), False, 0.0)
    assert nliq == 1 and abs(eq[-1] - (3.0 - 2.0 * (1 + BONUS))) < 1e-12


def test_leverage_cap_binds_at_reset():
    n = 3
    eq, _, _, _ = simulate(np.ones(n), np.array([1.0, 1.0, 1.1]), np.zeros(n), np.zeros(n),
                        roll_mask(n, 0, 0), 3.0, np.full(n, B), np.full(n, BONUS),
                        np.full(n, 1.0), False, 0.0)          # LTV 0: no debt can be taken
    assert np.allclose(eq, 1.0)


def test_ltv_cut_keeps_existing_debt_at_reset():
    # opened at L=3 (cap 10); LTV falls to 0 before the reset at t=1: no debt may be added, but the
    # debt already held stays and no trading cost is paid; the debt leg then rises 10% at t=2,
    # which reveals the debt size through the equity change
    n = 3
    S2 = np.array([1.0, 0.9, 0.99])
    lcap = np.array([10.0, 1.0, 1.0])
    roll = np.array([True, True, False])
    eq, _, _, cap = simulate(np.ones(n), S2, np.zeros(n), np.zeros(n), roll, 3.0, np.full(n, B),
                             np.full(n, BONUS), lcap, False, 0.01)
    # t=0 opens at exactly 3x after paying 1% on the debt traded: debt d0 = 2/1.02, equity 1 - 0.01 d0
    d0 = 2.0 / 1.02
    E0 = 1.0 - 0.01 * d0
    assert abs(eq[1] - (E0 + d0 - d0 * 0.9)) < 1e-12
    assert abs((eq[1] - eq[2]) - d0 * 0.09) < 1e-12       # debt unchanged at the reset, no cost
    assert cap == 0.5                                     # the t=1 reset was capped, t=0 was not


def test_reset_adds_debt_only_up_to_cap():
    # opened at L=3; after a gain leverage is 1.8 and the cap is 2: the reset may add debt only up
    # to (2 - 1) * 2.5 = 2.5, not to the target 5.0; a 10% rise of the debt leg reveals it
    n = 3
    S1 = np.array([1.0, 1.5, 1.5])
    S2 = np.array([1.0, 1.0, 1.1])
    eq, _, _, cap = simulate(S1, S2, np.zeros(n), np.zeros(n), np.array([True, True, False]), 3.0,
                             np.full(n, B), np.full(n, BONUS), np.array([10.0, 2.0, 2.0]), False, 0.0)
    assert abs(eq[1] - 2.5) < 1e-12
    assert abs((eq[1] - eq[2]) - 2.5 * 0.1) < 1e-12      # debt 2.5 after the reset
    assert cap == 0.5


def test_reset_reduces_debt_to_lower_target():
    # opened at L=3 against a falling collateral: leverage 2.7/0.7 > 3, so the reset repays to
    # (3 - 1) * 0.7 = 1.4; a 10% rise of the debt leg then costs 0.14
    n = 3
    S1 = np.array([1.0, 0.9, 0.9])
    S2 = np.array([1.0, 1.0, 1.1])
    eq, _, _, cap = simulate(S1, S2, np.zeros(n), np.zeros(n), np.array([True, True, False]), 3.0,
                             np.full(n, 0.9), np.full(n, BONUS), np.full(n, 10.0), False, 0.0)
    assert abs(eq[1] - 0.7) < 1e-12
    assert abs((eq[1] - eq[2]) - 0.14) < 1e-12
    assert cap == 0.0


def test_max_book_repays_to_cap_and_keeps_target_through_freeze():
    # "max" opens at the cap 3; the collateral falls so leverage drifts above 3: the reset repays
    # to the cap; a freeze (cap 1) at the next reset keeps the debt (target stays the last cap 3)
    n = 4
    S1 = np.array([1.0, 0.95, 0.95, 0.95])
    S2 = np.array([1.0, 1.0, 1.0, 1.1])
    lcap = np.array([3.0, 3.0, 1.0, 1.0])
    roll = np.array([True, True, True, False])
    eq, _, _, cap = simulate(S1, S2, np.zeros(n), np.zeros(n), roll, "max", np.full(n, 0.9),
                             np.full(n, BONUS), lcap, False, 0.0)
    E1 = 3 * 0.95 - 2.0                                   # 0.85; leverage 2.85/0.85 > 3
    assert abs(eq[1] - E1) < 1e-12 and abs(eq[2] - E1) < 1e-12
    assert abs((eq[2] - eq[3]) - 2 * E1 * 0.1) < 1e-12    # debt (3 - 1) * E1 kept through the freeze


def test_cost_is_sized_so_leverage_hits_target_and_cap():
    # with a 10 bp cost the book opens exactly at its target (fixed L) or at the cap ("max")
    n, c = 2, 1e-3
    for L, lcap, want in ((3.0, 10.0, 3.0), ("max", 4.0, 4.0)):
        S2 = np.array([1.0, 1.1])
        eq, _, _, _ = simulate(np.ones(n), S2, np.zeros(n), np.zeros(n), np.array([True, False]), L,
                               np.full(n, 0.9), np.full(n, BONUS), np.full(n, lcap), False, c)
        debt = (eq[0] - eq[1]) / 0.1                      # revealed by the 10% move of the debt leg
        assert abs((eq[0] + debt) / eq[0] - want) < 1e-12
        assert abs(eq[0] - (1.0 - c * debt)) < 1e-12      # cost charged once, on the debt traded


def test_max_book_starting_in_a_freeze_targets_the_next_cap():
    # the slice opens during an LTV-0 freeze (no debt possible); at the next reset the cap is 3
    # again and the "max" book levers to 3, rather than staying unlevered
    n = 3
    lcap = np.array([1.0, 3.0, 3.0])
    eq, _, _, cap = simulate(np.ones(n), np.array([1.0, 1.0, 1.1]), np.zeros(n), np.zeros(n),
                             np.array([True, True, False]), "max", np.full(n, 0.9), np.full(n, BONUS),
                             lcap, False, 0.0)
    assert abs((eq[1] - eq[2]) - 2.0 * 0.1) < 1e-12       # debt 2 = (3 - 1) * 1 after the second reset
    assert cap == 0.5                                     # the first reset was capped by the freeze


def test_unknown_leverage_spec_raises():
    import pytest
    with pytest.raises(ValueError):
        simulate(np.ones(2), np.ones(2), np.zeros(2), np.zeros(2), np.array([True, False]), "maximum",
                 np.full(2, 0.9), np.full(2, BONUS), np.full(2, 3.0), False, 0.0)

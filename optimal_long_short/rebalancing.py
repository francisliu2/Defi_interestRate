r"""Rebalanced books: long-run log growth under constant and periodically reset leverage.

The paper's map evaluates a *static* book: holdings fixed from 0 to T or to liquidation.
Two rebalancing policies need no new barrier machinery.

**Continuous constant leverage.**  The book is rebalanced continuously to keep
``L = V1 / (V1 - V2)`` fixed, so per unit of equity it holds ``L`` of asset 1 and owes
``L - 1`` of asset 2, and

    dW / W_- = L dS1 / S1_- - (L - 1) dS2 / S2_-.

The health factor stays at ``H(L) = b L / (L - 1)``: diffusion never liquidates, and a
single jump does so only if it moves the spread by more than ``h(L) = log H(L)``, i.e. an
``X1`` down-jump or an ``X2`` up-jump larger than ``h``.  With independent bivariate Kou
legs, Ito's formula gives the long-run growth rate ``g(L) = lim E[log W_t] / t``,

    g(L) = L mu1 - (L - 1) mu2 - 1/2 V(L) - L lam1 chi1 + (L - 1) lam2 chi2
           + lam1 E[log f1(J1)] + lam2 E[log f2(J2)],

with ``V(L) = L^2 s1^2 + (L-1)^2 s2^2 - 2 L (L-1) rho s1 s2``, ``chi_i = E[e^J_i] - 1`` and
the per-jump wealth factors ``f1(y) = 1 + L (e^y - 1)``, ``f2(y) = 1 - (L - 1)(e^y - 1)``.
A liquidating jump closes the book at the post-jump prices with the bonus ``lambda`` paid
on the debt, as in the paper's exact recovery: ``f1 = L e^y - (1 + lambda)(L - 1)`` and
``f2 = L - (1 + lambda)(L - 1) e^y``, floored at ``w_floor`` (bad debt), after which the
remaining equity is re-levered.  At ``L = 1``, ``g'(1) = nu - nu*_Kelly``: the break-even of
the static book.

**Common jumps.**  With a :class:`CommonJumpParams` model ``g`` gains
``lamc (E[log f_c(Y1, Y2)] - L chi_c1 + (L - 1) chi_c2)``, ``f_c = 1 + L (e^Y1 - 1) - (L - 1)(e^Y2 - 1)``,
and ``g'(1)`` is ``nu`` minus the common-jump break-even (eq. kelly-breakeven-common).

**Periodic reset.**  Re-levering to the same buffer ``h0`` every ``Delta`` years makes the
periods i.i.d. (Levy increments, scale invariance), so the growth rate is
``E[log W_Delta] / Delta`` from :func:`optimal_long_short.kelly.expected_log_wealth`
(independent jumps only).

**Trading costs.**  A reset swaps ``L (L - 1) |R1 - R2|`` per unit of starting equity between
the legs; at a proportional cost ``kappa`` this raises the Kelly break-even by
``kappa E|1 - R2 / R1| / Delta``, the cost's derivative at ``L = 1`` where ``W = R1``
(:func:`reset_trading_cost`).

**Mean--variance.**  The continuously rebalanced book's ``E W_T`` and ``E W_T^2`` are exponential in
``T``, which gives its break-even in closed form (:func:`mv_marginal_rebalanced`); it agrees with the
static book's (:func:`mv_marginal_static`) to first order in ``T``.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate
from scipy.optimize import brentq

from optimal_long_short.common_jumps import CommonJumpParams
from optimal_long_short.kelly import expected_log_wealth
from optimal_long_short.model.model_params import KouParams


def health_at_leverage(L: float, b: float) -> float:
    """``H = b L / (L - 1)``, the health factor a book at leverage ``L`` keeps."""
    return math.inf if L <= 1.0 else b * L / (L - 1.0)


def _kou_mgf1(p: float, ep: float, en: float, s: float = 1.0) -> float:
    return p / (1.0 - s * ep) + (1.0 - p) / (1.0 + s * en)


def _unpack(params):
    """``(KouParams, CommonJumpParams | None)`` for either parameter type."""
    if isinstance(params, CommonJumpParams):
        return params.base, (params if params.lamc > 0.0 else None)
    return params, None


def with_spread_drift(params, nu: float):
    """The same model with ``mu1 = mu2 + nu`` (price growth plus carry)."""
    base, cp = _unpack(params)
    nb = KouParams(**{**{k: getattr(base, k) for k in _KOU_KEYS}, "mu1": base.mu2 + nu})
    if isinstance(params, CommonJumpParams):
        return CommonJumpParams(nb, params.lamc, params.pc, params.ec1_pos, params.ec1_neg,
                                params.ec2_pos, params.ec2_neg)
    return nb


_KOU_KEYS = ("mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
             "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho")
_LAGUERRE = np.polynomial.laguerre.laggauss(80)
_LEGENDRE = np.polynomial.legendre.leggauss(80)
_TAIL = 40.0                            # exponential means beyond which mass is < e^-40


def _expected_log_jump(L: float, p: float, ep: float, en: float, *, long_leg: bool,
                       b: float, liq_bonus: float, w_floor: float) -> float:
    """``E[log f(J)]`` for one Kou jump of the long (asset 1) or short (asset 2) leg."""
    h = math.log(health_at_leverage(L, b)) if L > 1.0 else math.inf
    s = L if long_leg else -(L - 1.0)      # exposure to this leg per unit equity

    def f(y):
        return 1.0 + s * math.expm1(y)

    def f_liq(y):                          # book closed after a jump past the barrier
        if long_leg:
            return L * math.exp(y) - (1.0 + liq_bonus) * (L - 1.0)
        return L - (1.0 + liq_bonus) * (L - 1.0) * math.exp(y)

    def log_floor(x):
        return math.log(max(x, w_floor))

    up = lambda y: p / ep * math.exp(-y / ep)            # noqa: E731
    down = lambda y: (1.0 - p) / en * math.exp(-y / en)  # noqa: E731
    # the adverse side is the long leg's down-jumps and the short leg's up-jumps; every integral
    # stops at _TAIL jump means (the density there is below e^-40), and the liquidation one is
    # split where the recovery reaches the bad-debt floor
    def quad(fun, lo, hi):
        if hi <= lo:
            return 0.0
        bad = math.log(L / ((1.0 + liq_bonus) * (L - 1.0))) if L > 1.0 else math.inf
        pts = [bad] if lo < bad < hi else None
        return integrate.quad(fun, lo, hi, points=pts, limit=200, epsabs=1e-14, epsrel=1e-12)[0]

    good, bad_side = (up, down) if long_leg else (down, up)
    e_good, e_bad = (ep, en) if long_leg else (en, ep)
    sg = 1.0 if long_leg else -1.0          # sign of the jump in log-price on the favourable side
    safe = quad(lambda y: log_floor(f(sg * y)) * good(y), 0.0, _TAIL * e_good)
    adverse_safe = quad(lambda y: log_floor(f(-sg * y)) * bad_side(y), 0.0, min(h, _TAIL * e_bad))
    adverse_liq = quad(lambda y: log_floor(f_liq(-sg * y)) * bad_side(y), h, h + _TAIL * e_bad) \
        if h < _TAIL * e_bad else 0.0
    return safe + adverse_safe + adverse_liq


def _expected_log_common_jump(L: float, cp: CommonJumpParams, *, b: float, liq_bonus: float,
                              w_floor: float) -> float:
    """``E[log f_c(Y1, Y2)]`` for one common jump.

    On each branch the jump liquidates on one side of the line ``|Y1 - Y2| = h``; the outer size is
    integrated by Gauss--Laguerre and the inner one is split at that line (Gauss--Legendre on the
    truncated exponential below it, Gauss--Laguerre beyond it), so the kink is never inside a rule.
    """
    xl, wl = _LAGUERRE
    xg, wg = _LEGENDRE
    H = health_at_leverage(L, b)
    h = math.log(H) if L > 1.0 else math.inf

    def logf(y1, y2):
        f = 1.0 + L * np.expm1(y1) - (L - 1.0) * np.expm1(y2)
        liq = H * np.exp(y1 - y2) < 1.0
        f = np.where(liq, L * np.exp(y1) - (1.0 + liq_bonus) * (L - 1.0) * np.exp(y2), f)
        return np.log(np.maximum(f, w_floor))

    # kinks along the inner size: liquidation at offset h, and the bad-debt floor where the
    # recovery L e^{Y1} - (1 + bonus)(L - 1) e^{Y2} reaches zero
    offsets = [h] if math.isfinite(h) else []
    if L > 1.0:
        bad = math.log(L / ((1.0 + liq_bonus) * (L - 1.0)))
        if bad > h:
            offsets.append(bad)

    def split(m_out, m_in, F):
        """E F(outer, inner), outer ~ Exp(m_out), inner ~ Exp(m_in), split at inner = outer + offset."""
        o = m_out * xl
        plain = F(o[:, None], m_in * xl[None, :]) @ wl
        if not offsets:
            return float(wl @ plain)
        near = o + offsets[0] < _TAIL * m_in              # elsewhere the far side has no mass
        if not near.any():
            return float(wl @ plain)
        on = o[near][:, None]
        edges = [np.zeros_like(on)] + [on + d for d in offsets]
        total = np.zeros(on.shape[0])
        for lo, hi in zip(edges[:-1], edges[1:]):          # Gauss--Legendre on each finite piece
            v = lo + 0.5 * (hi - lo) * (xg[None, :] + 1.0)
            dens = np.exp(-v / m_in) / m_in
            total += ((F(on, v) * dens) @ (0.5 * wg)) * (hi - lo)[:, 0]
        tail = edges[-1] + m_in * xl[None, :]              # Gauss--Laguerre beyond the last kink
        total += np.exp(-edges[-1][:, 0] / m_in) * (F(on, tail) @ wl)
        plain = plain.copy()
        plain[near] = total
        return float(wl @ plain)

    # up: Y = (u, v), liquidating when v > u + h; down: Y = (-u, -v), liquidating when u > v + h
    up = split(cp.ec1_pos, cp.ec2_pos, lambda u, v: logf(u, v))
    down = split(cp.ec2_neg, cp.ec1_neg, lambda v, u: logf(-u, -v))
    return cp.pc * up + (1.0 - cp.pc) * down


def constant_leverage_growth(params, L: float, *, b: float, liq_bonus: float,
                             w_floor: float = 1e-4) -> dict[str, float]:
    """Long-run log growth ``g(L)`` of a continuously rebalanced book, per year.

    ``params`` is a :class:`KouParams` or a :class:`CommonJumpParams`. Returns ``g`` and the
    yearly rate of liquidating jumps.
    """
    p, cp = _unpack(params)
    chi1 = _kou_mgf1(p.p1, p.eta1_pos, p.eta1_neg) - 1.0
    chi2 = _kou_mgf1(p.p2, p.eta2_pos, p.eta2_neg) - 1.0
    V = (L ** 2 * p.sigma1 ** 2 + (L - 1.0) ** 2 * p.sigma2 ** 2
         - 2.0 * L * (L - 1.0) * p.rho * p.sigma1 * p.sigma2)
    kw = dict(b=b, liq_bonus=liq_bonus, w_floor=w_floor)
    j1 = _expected_log_jump(L, p.p1, p.eta1_pos, p.eta1_neg, long_leg=True, **kw)
    j2 = _expected_log_jump(L, p.p2, p.eta2_pos, p.eta2_neg, long_leg=False, **kw)
    g = (L * p.mu1 - (L - 1.0) * p.mu2 - 0.5 * V - L * p.lam1 * chi1 + (L - 1.0) * p.lam2 * chi2
         + p.lam1 * j1 + p.lam2 * j2)
    h = math.log(health_at_leverage(L, b)) if L > 1.0 else math.inf
    liq_rate = (p.lam1 * (1.0 - p.p1) * math.exp(-h / p.eta1_neg)
                + p.lam2 * p.p2 * math.exp(-h / p.eta2_pos))
    if cp is not None:
        g += cp.lamc * (-L * (cp.mgf_c(1.0, 0.0) - 1.0) + (L - 1.0) * (cp.mgf_c(0.0, 1.0) - 1.0)
                        + _expected_log_common_jump(L, cp, **kw))
        # a common jump liquidates when Y1 - Y2 < -h: E2 - E1 > h up, E1' - E2' > h down
        r1, r2 = 1.0 / cp.ec1_pos, 1.0 / cp.ec2_pos
        s1, s2 = 1.0 / cp.ec1_neg, 1.0 / cp.ec2_neg
        liq_rate += cp.lamc * (cp.pc * r1 / (r1 + r2) * math.exp(-r2 * h)
                               + (1.0 - cp.pc) * s2 / (s1 + s2) * math.exp(-s1 * h))
    return {"L": L, "g": g, "liquidating_jumps_per_year": liq_rate}


def _jump_moments(params) -> dict[str, float]:
    """Arithmetic variance and covariance rates of the legs' returns, dS_i / S_i."""
    p, cp = _unpack(params)

    def kou_sq(lam, pr, ep, en):
        return lam * (_kou_mgf1(pr, ep, en, 2.0) - 2.0 * _kou_mgf1(pr, ep, en) + 1.0)

    v1 = p.sigma1 ** 2 + kou_sq(p.lam1, p.p1, p.eta1_pos, p.eta1_neg)
    v2 = p.sigma2 ** 2 + kou_sq(p.lam2, p.p2, p.eta2_pos, p.eta2_neg)
    c12 = p.rho * p.sigma1 * p.sigma2
    if cp is not None:
        m = cp.mgf_c
        v1 += cp.lamc * (m(2.0, 0.0) - 2.0 * m(1.0, 0.0) + 1.0)
        v2 += cp.lamc * (m(0.0, 2.0) - 2.0 * m(0.0, 1.0) + 1.0)
        c12 += cp.lamc * (m(1.0, 1.0) - m(1.0, 0.0) - m(0.0, 1.0) + 1.0)
    return {"v1": v1, "v2": v2, "c12": c12}


def mv_marginal_rebalanced(params, alpha: float, T: float) -> float:
    """``d/dL [E W_T - alpha/2 Var W_T]`` at ``L = 1`` for a continuously rebalanced book.

    ``W`` is an exponential Levy process with ``E W_T = e^{T m(L)}``, ``m = L mu1 - (L-1) mu2``,
    and ``E W_T^2 = e^{T phi(L)}``, ``phi = 2 m + V_a(L)`` with ``V_a`` the arithmetic variance rate
    of ``L dS1/S1 - (L-1) dS2/S2``; liquidation is first order negligible near ``L = 1``.
    """
    p, _ = _unpack(params)
    jm = _jump_moments(params)
    nu = p.mu1 - p.mu2
    dmean = T * nu * math.exp(p.mu1 * T)
    dvar = 2.0 * T * math.exp(2.0 * p.mu1 * T) * (math.exp(T * jm["v1"]) * (nu + jm["v1"] - jm["c12"]) - nu)
    return dmean - 0.5 * alpha * dvar


def mv_marginal_static(params, alpha: float, T: float) -> float:
    """The static book's ``d/dx [E W_T - alpha/2 Var W_T]`` at ``x = 0`` (eq. breakeven)."""
    cp = params if isinstance(params, CommonJumpParams) else CommonJumpParams.independent(params)
    E = lambda a, c: math.exp(T * cp.laplace_exponent(a, c).real)  # noqa: E731
    e1, e2, e11, e12 = E(1, 0), E(0, 1), E(2, 0), E(1, 1)
    return (e1 - e2) - 0.5 * alpha * 2.0 * (e11 - e12 - e1 * (e1 - e2))


def breakeven(params, marginal, lo: float = -1.0, hi: float = 2.0, **kw) -> float:
    """Spread drift ``nu`` (``mu2`` held) at which ``marginal(params, **kw)`` vanishes."""
    return brentq(lambda nu: marginal(with_spread_drift(params, nu), **kw), lo, hi, xtol=1e-9)


def _increments(params, dt: float, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Exact draws of ``(X1, X2)`` increments over ``dt``: Gaussian part plus Poisson jumps."""
    p, cp = _unpack(params)
    mux1, mux2 = (cp.muX1, cp.muX2) if cp is not None else (p.muX1, p.muX2)
    cov = np.array([[p.sigma1 ** 2, p.rho * p.sigma1 * p.sigma2],
                    [p.rho * p.sigma1 * p.sigma2, p.sigma2 ** 2]]) * dt
    z = np.linalg.cholesky(cov) @ rng.standard_normal((2, n))

    def kou(lam, pr, ep, en):
        k = rng.poisson(lam * dt, n)
        m = int(k.sum())
        sizes = np.where(rng.random(m) < pr, rng.exponential(ep, m), -rng.exponential(en, m))
        tot = np.zeros(n)
        np.add.at(tot, np.repeat(np.arange(n), k), sizes)
        return tot

    x1 = mux1 * dt + z[0] + kou(p.lam1, p.p1, p.eta1_pos, p.eta1_neg)
    x2 = mux2 * dt + z[1] + kou(p.lam2, p.p2, p.eta2_pos, p.eta2_neg)
    if cp is not None:
        k = rng.poisson(cp.lamc * dt, n)
        m = int(k.sum())
        up = rng.random(m) < cp.pc
        y1 = np.where(up, rng.exponential(cp.ec1_pos, m), -rng.exponential(cp.ec1_neg, m))
        y2 = np.where(up, rng.exponential(cp.ec2_pos, m), -rng.exponential(cp.ec2_neg, m))
        idx = np.repeat(np.arange(n), k)
        np.add.at(x1, idx, y1)
        np.add.at(x2, idx, y2)
    return x1, x2


def mean_log_increments(params) -> tuple[float, float]:
    """``E[X1_t] / t`` and ``E[X2_t] / t``."""
    p, cp = _unpack(params)
    e1 = p.muX1 + p.lam1 * (p.p1 * p.eta1_pos - (1 - p.p1) * p.eta1_neg)
    e2 = p.muX2 + p.lam2 * (p.p2 * p.eta2_pos - (1 - p.p2) * p.eta2_neg)
    if cp is not None:
        e1 += cp.muX1 - p.muX1 + cp.lamc * (cp.pc * cp.ec1_pos - (1 - cp.pc) * cp.ec1_neg)
        e2 += cp.muX2 - p.muX2 + cp.lamc * (cp.pc * cp.ec2_pos - (1 - cp.pc) * cp.ec2_neg)
    return e1, e2


def reset_trading_cost(params, L: float, *, Delta: float, kappa: float, n: int = 200_000,
                       seed: int = 0) -> dict[str, float]:
    """Yearly log-growth drag of trading costs for a book reset to ``L`` every ``Delta``.

    Per unit of starting equity the book ends a period with ``W = L R1 - (L-1) R2``; restoring
    ``L`` takes one swap between the legs of size ``L (L-1) |R1 - R2|``, charged at ``kappa``.
    Returns the drag ``-E log(1 - kappa L (L-1) |R1 - R2| / W) / Delta`` (Monte Carlo over one
    period, liquidated periods excluded) and its derivative at ``L = 1``,
    ``kappa E|1 - R2 / R1| / Delta``, by which costs raise the Kelly break-even.
    """
    rng = np.random.default_rng(seed)
    x1, x2 = _increments(params, Delta, n, rng)
    R1, R2 = np.exp(x1), np.exp(x2)
    gap = np.abs(R1 - R2)
    W = L * R1 - (L - 1.0) * R2
    alive = W > 0.0
    frac = kappa * L * (L - 1.0) * gap[alive] / W[alive]
    return {"L": L, "Delta": Delta, "kappa": kappa,
            "drag": float(-np.log1p(-np.minimum(frac, 1 - 1e-12)).mean() / Delta),
            "marginal_drag": float(kappa * np.abs(1.0 - R2 / R1).mean() / Delta)}


def simulate_rebalanced_growth(params, leverages, *, b: float, liq_bonus: float,
                               dt: float, years: float, n_paths: int, seed: int = 0,
                               w_floor: float = 1e-4) -> list[dict[str, float]]:
    """Monte Carlo of books rebalanced to each ``L`` every ``dt`` years: log growth per year.

    Leg increments over ``dt`` are simulated exactly (:func:`_increments`, common jumps
    included); a step that ends with ``H < 1`` closes the book with the bonus on the debt.
    All leverages share the same paths, so their differences are estimated precisely; each
    row also reports the growth in excess of ``L = 1`` and its standard error, raw and with the
    terminal spread ``Z_T`` (known mean) as a control variate.
    """
    rng = np.random.default_rng(seed)
    Ls = np.asarray(leverages, float)
    n_steps = int(round(years / dt))
    H = np.array([health_at_leverage(L, b) for L in Ls])[:, None]
    logw = np.zeros((len(Ls), n_paths))
    log1 = np.zeros(n_paths)
    log2 = np.zeros(n_paths)
    for _ in range(n_steps):
        x1, x2 = _increments(params, dt, n_paths, rng)
        R1, R2 = np.exp(x1), np.exp(x2)
        factor = Ls[:, None] * R1 - (Ls[:, None] - 1.0) * R2
        liq = H * R1 / R2 < 1.0
        factor = np.where(liq, Ls[:, None] * R1 - (1.0 + liq_bonus) * (Ls[:, None] - 1.0) * R2, factor)
        logw += np.log(np.maximum(factor, w_floor))
        log1 += x1
        log2 += x2
    e1, e2 = mean_log_increments(params)
    cz = (log1 - log2) / years - (e1 - e2)
    out = []
    for L, lw in zip(Ls, logw):
        g, ex = lw / years, (lw - log1) / years
        beta = float(np.cov(ex, cz)[0, 1] / cz.var(ddof=1)) if L != 1.0 else 0.0
        cv = ex - beta * cz
        out.append({"L": float(L), "dt": dt, "g": float(g.mean()), "se": float(g.std(ddof=1) / math.sqrt(n_paths)),
                    "excess": float(ex.mean()), "se_excess": float(ex.std(ddof=1) / math.sqrt(n_paths)),
                    "excess_cv": float(cv.mean()), "se_excess_cv": float(cv.std(ddof=1) / math.sqrt(n_paths))})
    return out


def periodic_reset_growth(params: KouParams, h0: float, *, b: float, liq_bonus: float,
                          Delta: float, **kw) -> dict[str, float]:
    """Growth per year of a book re-levered to buffer ``h0`` every ``Delta`` years."""
    k = expected_log_wealth(params, h0, b=b, liq_bonus=liq_bonus, T=Delta, **kw)
    return {"h0": h0, "L": k["initial_leverage"], "Delta": Delta, "g": k["E_log_W"] / Delta,
            "p_liq_per_period": k["p_liq"]}

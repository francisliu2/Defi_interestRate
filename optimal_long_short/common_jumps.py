"""
Bivariate Kou model with a common jump component (referee comment M2).

On top of the idiosyncratic Kou jumps of ``KouParams``, a common Poisson process N_c
with intensity ``lamc`` moves both legs in the same direction: with probability ``pc``

    (Y1, Y2) = (+E1, +E2),   E_i ~ Exp(mean ec{i}_pos),

and otherwise (Y1, Y2) = (-E1', -E2'), E_i' ~ Exp(mean ec{i}_neg), all sizes independent.
Each leg is still a jump-diffusion with double-exponential jumps (two Poisson sources),
and the dependence between legs now runs through common jumps as well as rho.

The spread Z = X1 - X2 has, under any exponential tilt e^{a X1 + b X2}, jumps that are a
finite mixture of one-sided exponentials (the difference E1 - E2 of two independent
exponentials is one), so the first-passage machinery of the paper goes through with
n_+ upward and n_- downward phases: the characteristic equation is a polynomial of degree
2 + n_+ + n_-, and the barrier system is (1 + n_-) x (1 + n_-).  With lamc = 0 there are
two phases on each side and everything reduces to the paper's 3 x 3 system.

``KouParams.mu_i`` keep their meaning (E e^{X_i,t} = e^{mu_i t}); the log drifts
``muX_i`` here additionally subtract the common-jump price compensator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from math import comb

import numpy as np

from optimal_long_short.laplace.inversion import TalbotInverter
from optimal_long_short.model.model_params import KouParams

_MERGE_TOL = 1e-9


@dataclass
class CommonJumpParams:
    base: KouParams
    lamc: float
    pc: float
    ec1_pos: float
    ec1_neg: float
    ec2_pos: float
    ec2_neg: float
    muX1: float = field(init=False)
    muX2: float = field(init=False)

    def __post_init__(self) -> None:
        if self.lamc < 0.0 or not 0.0 <= self.pc <= 1.0:
            raise ValueError("lamc must be >= 0 and pc in [0, 1]")
        for name in ("ec1_pos", "ec1_neg", "ec2_pos", "ec2_neg"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.ec1_pos >= 1.0 or self.ec2_pos >= 1.0:
            raise ValueError("common upward jump means must be < 1 (finite price moments)")
        self.muX1 = self.base.muX1 - self.lamc * (self.mgf_c(1.0, 0.0) - 1.0)
        self.muX2 = self.base.muX2 - self.lamc * (self.mgf_c(0.0, 1.0) - 1.0)

    @classmethod
    def independent(cls, base: KouParams) -> "CommonJumpParams":
        """The paper's model: no common jumps."""
        return cls(base, 0.0, 0.5, 0.01, 0.01, 0.01, 0.01)

    def mgf_c(self, a1: complex, a2: complex) -> complex:
        """E exp(a1 Y1 + a2 Y2) for one common jump."""
        return (self.pc / ((1.0 - a1 * self.ec1_pos) * (1.0 - a2 * self.ec2_pos))
                + (1.0 - self.pc) / ((1.0 + a1 * self.ec1_neg) * (1.0 + a2 * self.ec2_neg)))

    @staticmethod
    def _mgf_kou(s: complex, p: float, ep: float, en: float) -> complex:
        return p / (1.0 - s * ep) + (1.0 - p) / (1.0 + s * en)

    def laplace_exponent(self, a1: complex, a2: complex) -> complex:
        """Psi_M(a1, a2) with E exp(a1 X1_t + a2 X2_t) = exp(t Psi_M)."""
        p = self.base
        return (self.muX1 * a1 + self.muX2 * a2
                + 0.5 * (p.sigma1 ** 2 * a1 ** 2 + p.sigma2 ** 2 * a2 ** 2
                         + 2.0 * p.rho * p.sigma1 * p.sigma2 * a1 * a2)
                + p.lam1 * (self._mgf_kou(a1, p.p1, p.eta1_pos, p.eta1_neg) - 1.0)
                + p.lam2 * (self._mgf_kou(a2, p.p2, p.eta2_pos, p.eta2_neg) - 1.0)
                + self.lamc * (self.mgf_c(a1, a2) - 1.0))

    def levy_khintchine(self, u: complex, v: complex) -> complex:
        """Characteristic exponent: E exp(i(u X1 + v X2)) = exp(t Psi(u, v))."""
        return self.laplace_exponent(1j * u, 1j * v)

    def leg_moments(self) -> dict:
        """Annualised variances and covariance of (X1, X2) and the spread variance."""
        p = self.base

        def kou_m2(lam, pr, ep, en):
            return lam * (2 * pr * ep ** 2 + 2 * (1 - pr) * en ** 2)
        c11 = self.lamc * 2 * (self.pc * self.ec1_pos ** 2 + (1 - self.pc) * self.ec1_neg ** 2)
        c22 = self.lamc * 2 * (self.pc * self.ec2_pos ** 2 + (1 - self.pc) * self.ec2_neg ** 2)
        c12 = self.lamc * (self.pc * self.ec1_pos * self.ec2_pos + (1 - self.pc) * self.ec1_neg * self.ec2_neg)
        v1 = p.sigma1 ** 2 + kou_m2(p.lam1, p.p1, p.eta1_pos, p.eta1_neg) + c11
        v2 = p.sigma2 ** 2 + kou_m2(p.lam2, p.p2, p.eta2_pos, p.eta2_neg) + c22
        cov = p.rho * p.sigma1 * p.sigma2 + c12
        return {"var1": v1, "var2": v2, "cov": cov, "corr": cov / math.sqrt(v1 * v2),
                "var_spread": v1 + v2 - 2 * cov}

    def kelly_breakeven(self) -> float:
        """nu* solving Psi_M(-1, 1) = 0 for nu = mu1 - mu2 (T-free, closed form)."""
        p = self.base
        m1 = self._mgf_kou
        return (p.sigma1 ** 2 - p.rho * p.sigma1 * p.sigma2
                + p.lam1 * (m1(1.0, p.p1, p.eta1_pos, p.eta1_neg) + m1(-1.0, p.p1, p.eta1_pos, p.eta1_neg) - 2.0)
                + self.lamc * (self.mgf_c(1.0, 0.0) - self.mgf_c(0.0, 1.0) + self.mgf_c(-1.0, 1.0) - 1.0)).real


@dataclass
class SpreadPhases:
    """Law of Z = X1 - X2 under the tilt exp(a X1 + b X2 - t Psi_M(a, b)).

    ``pos``/``neg``: lists of (rate, intensity) of the upward/downward exponential jump phases.
    """
    mu: float
    sig2: float
    pos: list
    neg: list

    @classmethod
    def from_params(cls, cp: CommonJumpParams, a: float = 0.0, b: float = 0.0) -> "SpreadPhases":
        p = cp.base
        s1, s2, r = p.sigma1, p.sigma2, p.rho
        mu = (cp.muX1 - cp.muX2) + a * (s1 ** 2 - r * s1 * s2) - b * (s2 ** 2 - r * s1 * s2)
        sig2 = s1 ** 2 + s2 ** 2 - 2 * r * s1 * s2
        pos, neg = [], []

        def tilted(rate0, t):           # exponential with rate rate0 tilted by e^{t y}
            rate = rate0 - t
            if rate <= 0:
                raise ValueError("tilt outside the moment domain")
            return rate, rate0 / rate
        # idiosyncratic leg 1: Z jumps +Y1
        rt, f = tilted(1 / p.eta1_pos, a)
        pos.append((rt, p.lam1 * p.p1 * f))
        rt, f = tilted(1 / p.eta1_neg, -a)
        neg.append((rt, p.lam1 * (1 - p.p1) * f))
        # idiosyncratic leg 2: Z jumps -Y2
        rt, f = tilted(1 / p.eta2_pos, b)
        neg.append((rt, p.lam2 * p.p2 * f))
        rt, f = tilted(1 / p.eta2_neg, -b)
        pos.append((rt, p.lam2 * (1 - p.p2) * f))
        if cp.lamc > 0:
            # common up: Z = E1 - E2
            al1, f1 = tilted(1 / cp.ec1_pos, a)
            al2, f2 = tilted(1 / cp.ec2_pos, b)
            lam = cp.lamc * cp.pc * f1 * f2
            pos.append((al1, lam * al2 / (al1 + al2)))
            neg.append((al2, lam * al1 / (al1 + al2)))
            # common down: Z = -E1' + E2'
            be1, f1 = tilted(1 / cp.ec1_neg, -a)
            be2, f2 = tilted(1 / cp.ec2_neg, -b)
            lam = cp.lamc * (1 - cp.pc) * f1 * f2
            pos.append((be2, lam * be1 / (be1 + be2)))
            neg.append((be1, lam * be2 / (be1 + be2)))
        return cls(mu, sig2, _merge(pos), _merge(neg))

    @property
    def total_intensity(self) -> float:
        return sum(w for _, w in self.pos) + sum(w for _, w in self.neg)

    def __call__(self, s: complex) -> complex:
        """psi(s) = log E_tilt exp(s Z_1)."""
        return (self.mu * s + 0.5 * self.sig2 * s ** 2
                + sum(w * (r / (r - s) - 1.0) for r, w in self.pos)
                + sum(w * (r / (r + s) - 1.0) for r, w in self.neg))

    def roots(self, q: complex) -> tuple[np.ndarray, np.ndarray]:
        """Roots of psi(gamma) = q, split by real-part rank into (n_+ + 1, n_- + 1)."""
        lin = lambda c0, c1: np.array([c1, c0], dtype=complex)  # noqa: E731  c0 + c1 s
        facs = [lin(r, -1.0) for r, _ in self.pos] + [lin(r, 1.0) for r, _ in self.neg]
        D = np.array([1.0 + 0j])
        for f in facs:
            D = np.polymul(D, f)
        poly = np.polymul(np.array([0.5 * self.sig2, self.mu, -q - self.total_intensity], dtype=complex), D)
        for i, (r, w) in enumerate(self.pos + self.neg):
            rest = np.array([1.0 + 0j])
            for j, f in enumerate(facs):
                if j != i:
                    rest = np.polymul(rest, f)
            poly = np.polyadd(poly, w * r * rest)
        rts = sorted(np.roots(poly), key=lambda z: z.real, reverse=True)
        n_pos = len(self.pos) + 1
        return np.array(rts[:n_pos]), np.array(rts[n_pos:])


def _merge(phases):
    out = []
    for r, w in sorted(phases):
        if out and abs(out[-1][0] - r) < _MERGE_TOL * max(1.0, r):
            out[-1] = (out[-1][0], out[-1][1] + w)
        else:
            out.append((r, w))
    return out


@dataclass
class CommonJumpKilledMoments:
    """Killed payoff moments and survival for the strategy of the paper under common jumps."""
    params: CommonJumpParams
    h0: float
    b: float
    T: float
    inverter: TalbotInverter = None

    def __post_init__(self) -> None:
        if self.inverter is None:
            self.inverter = TalbotInverter(M=32)

    def _transform(self, k: int):
        ph = SpreadPhases.from_params(self.params, 0.0, float(k))
        c = [comb(k, j) * (-1) ** (k - j) * self.b ** (k - j) * math.exp(j * self.h0) for j in range(k + 1)]
        psi_j = [ph(float(j)).real for j in range(k + 1)]
        rates = [r for r, _ in ph.neg]
        h0 = self.h0

        def F(q):
            _, neg = ph.roots(q)
            dq = [q - pj for pj in psi_j]
            u_part0 = sum(cj / d for cj, d in zip(c, dq))
            rhs = [sum(cj / d * math.exp(-j * h0) for j, (cj, d) in enumerate(zip(c, dq)))]
            rhs += [sum(cj / d * (r / (r + j)) * math.exp(-j * h0) for j, (cj, d) in enumerate(zip(c, dq)))
                    for r in rates]
            M = np.ones((len(neg), len(neg)), dtype=complex)
            for i, r in enumerate(rates, 1):
                M[i] = r / (r + neg)
            B = np.linalg.solve(M, -np.array(rhs, dtype=complex))
            return u_part0 + complex(np.sum(B * np.exp(neg * h0)))
        return F, max(psi_j)

    def _invert(self, k: int) -> float:
        F, absc = self._transform(k)
        if absc <= 0.0:
            return self.inverter.invert(F, self.T)
        shift = absc + 1.0 / self.T
        return math.exp(shift * self.T) * self.inverter.invert(lambda q: F(q + shift), self.T)

    def p_surv(self) -> float:
        return self._invert(0)

    def p_liq(self) -> float:
        return 1.0 - self.p_surv()

    def killed_moment(self, k: int) -> float:
        """E[(e^{X1_T} * scale - ...)^k 1{tau > T}] in units of the paper's Pi_T with S10 = S20 = 1:
        Pi_T = (e^{h0 + Z_T} - b) e^{X2_T} / (e^{h0} - b) per unit equity."""
        A = math.exp(self.T * self.params.laplace_exponent(0.0, float(k)).real)
        return A * self._invert(k) / (math.exp(self.h0) - self.b) ** k


def simulate_spread_min(cp: CommonJumpParams, T: float, h0: float, n_paths: int, n_steps: int,
                        seed: int = 0, chunk: int = 20_000) -> float:
    """Monte Carlo liquidation probability P(inf_{t<=T} Z_t <= -h0), Brownian-bridge corrected."""
    p = cp.base
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    sz = math.sqrt(p.sigma1 ** 2 + p.sigma2 ** 2 - 2 * p.rho * p.sigma1 * p.sigma2)
    mu = cp.muX1 - cp.muX2
    hits = 0
    for start in range(0, n_paths, chunk):
        n = min(chunk, n_paths - start)
        z = np.zeros(n)
        dead = np.zeros(n, bool)
        for _ in range(n_steps):
            z_old = z.copy()
            z = z + mu * dt + sz * math.sqrt(dt) * rng.standard_normal(n)
            # bridge crossing of the diffusive part, before this step's jumps
            gap0, gap1 = z_old + h0, z + h0
            pb = np.where((gap0 > 0) & (gap1 > 0), np.exp(-2 * gap0 * gap1 / (sz ** 2 * dt)), 1.0)
            dead |= rng.random(n) < pb
            for lam, pr, ep, en, sgn in ((p.lam1, p.p1, p.eta1_pos, p.eta1_neg, 1.0),
                                         (p.lam2, p.p2, p.eta2_pos, p.eta2_neg, -1.0)):
                k = rng.poisson(lam * dt, n)
                idx = np.flatnonzero(k)
                if idx.size:
                    up = rng.binomial(k[idx], pr)
                    jump = (np.where(up > 0, rng.gamma(np.maximum(up, 1), ep), 0.0)
                            - np.where(k[idx] - up > 0, rng.gamma(np.maximum(k[idx] - up, 1), en), 0.0))
                    z[idx] += sgn * jump
            if cp.lamc > 0:
                k = rng.poisson(cp.lamc * dt, n)
                idx = np.flatnonzero(k)
                for i in idx:            # rare: loop is fine
                    for _ in range(k[i]):
                        if rng.random() < cp.pc:
                            z[i] += rng.exponential(cp.ec1_pos) - rng.exponential(cp.ec2_pos)
                        else:
                            z[i] += -rng.exponential(cp.ec1_neg) + rng.exponential(cp.ec2_neg)
            dead |= z <= -h0
        hits += int(dead.sum())
    return hits / n_paths

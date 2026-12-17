"""Generate notebooks/07_thirty_minute_tour.ipynb.

A 30-minute tour of the merged paper (latex/optimal_long_short_merged.tex): what the
position is, what the evaluation map computes, how it is calibrated, what it says about
sizing, and what the data say back. Ten short parts, about three minutes each. Every number
is either computed live from the package (fast cells only) or read from results/.

Run from the repository root:

    python notebooks/build_07.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/07_thirty_minute_tour.ipynb
"""
from __future__ import annotations

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


# ===================================================================== title
md(r"""
# The Paper in 30 Minutes

*Evaluating Leveraged DeFi Long–Short Positions under Jump Risk* — what we are doing, in ten
short parts of about three minutes each. Read the prose and glance at each output; nothing
here takes more than a few seconds to run.

**The one-paragraph version.** You deposit WBTC on Aave, borrow WETH against it and sell the
WETH for more WBTC. You are now long WBTC and short WETH, with leverage. If WBTC falls far
enough against WETH you are liquidated. We build a fast, exact calculator — the *evaluation
map* — that takes one number describing the position (how far it starts from liquidation)
and returns the probability of liquidation, the distribution of what you end up with, what
you recover if liquidated, and the chance of bad debt. Then we ask the obvious question: *how
much leverage should you take?* The answer turns on a single **break-even drift**, which we
can compute in closed form and even estimate without a model. For WBTC/WETH the data cannot
tell whether the actual drift beats it, and ex post leverage rarely paid.

| Part | Topic | Paper |
|---|---|---|
| 1 | The position, health factor, leverage | §2 |
| 2 | Why only the spread matters | §2–3 |
| 3 | The model: jumps | §3 |
| 4 | The evaluation map | §4–7 |
| 5 | Calibration and the moment penalty (*new*) | §3.2, App. B, D |
| 6 | Sizing: the break-even drift | §8.1–8.2 |
| 7 | Can the data tell? | §8.4 |
| 8 | Did leverage pay? | §8.5 |
| 9 | Out of sample | App. C |
| 10 | Rebalancing, and the takeaways | §8.3, §9 |
""")

code(r"""
import json, math, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().resolve()
if not (ROOT / "optimal_long_short").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
warnings.simplefilter("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

from optimal_long_short.utils.helpers import load_calibrated_params
P, AAVE = load_calibrated_params(ROOT / "results/params_WBTC_WETH_benchmark.json")
b = AAVE["b"]
R = lambda f: json.load(open(ROOT / "results" / f))
print(f"liquidation threshold b = {b},  minimum buffer H0 = {math.exp(AAVE['h0_min']):.3f}")
""")

# ===================================================================== 1
md(r"""
---
## 1. The position (3 min)

Collateral worth $V_1$ (WBTC), debt worth $V_2$ (WETH). Aave's **health factor** is

$$H=\frac{b\,V_1}{V_2},\qquad b=0.78\ \text{for WBTC},$$

and the position is liquidated when $H<1$: a dollar of WBTC only "counts" as 78 cents of
borrowing power. Your equity is $V_1-V_2$, so the **leverage** (exposure to WBTC per dollar
of equity) is

$$L_0=\frac{V_1}{V_1-V_2}=\frac{V_1}{V_1-bV_1/H_0}=\frac{H_0}{H_0-b}.$$

So the starting health factor $H_0$ *is* the leverage choice: pick one and you have picked
the other. A thin buffer ($H_0$ near 1) is high leverage. Aave also caps origination at
$\mathrm{LTV}=0.73$, so $H_0\ge0.78/0.73=1.068$, i.e. at most $3.7\times$.

We work with the **log buffer** $h_0=\log H_0$ — the distance to liquidation in log terms.
""")

code(r"""
H0 = np.array([1.07, 1.10, 1.16, 1.25, 1.50, 2.00, 3.00])
pd.DataFrame({"H0": H0, "h0 = log H0": np.log(H0), "leverage L0 = H0/(H0-b)": H0 / (H0 - b),
              "debt per $ equity": b / (H0 - b)}).round(3).set_index("H0")
""")

# ===================================================================== 2
md(r"""
---
## 2. Only the spread matters (3 min)

Write the two log-prices as $X_{1,t}$ (WBTC) and $X_{2,t}$ (WETH). The coin amounts are
fixed, so $H_t=H_0\,e^{X_{1,t}-X_{2,t}}$ and

$$h_t=h_0+Z_t,\qquad Z_t:=X_{1,t}-X_{2,t}.$$

**Liquidation is the first time the spread $Z$ falls by $h_0$.** Nothing else — not the price
level, not the coin amounts — enters. That is why one number, $h_0$, describes the whole
position, and why the problem is a *first-passage problem for one process*. Because WBTC and
WETH are highly correlated, $Z$ is much quieter than either leg: that is the point of a
long–short book.

Below: twenty simulated months of $Z$ under the calibrated model, with the barrier for
$H_0=1.16$.
""")

code(r"""
rng = np.random.default_rng(7); n, steps, T = 20, 720, 1/12; dt = T/steps
sZ = math.sqrt(P.sigma1**2 + P.sigma2**2 - 2*P.rho*P.sigma1*P.sigma2); mZ = P.muX1 - P.muX2
def kou(lam, p, up, dn, size):
    k = rng.poisson(lam*dt, size); s = np.where(rng.random(size) < p, rng.exponential(up, size), -rng.exponential(dn, size))
    return k * s                       # at most one jump per step at these rates, to plot accuracy
dZ = mZ*dt + sZ*math.sqrt(dt)*rng.standard_normal((n, steps)) \
     + kou(P.lam1, P.p1, P.eta1_pos, P.eta1_neg, (n, steps)) - kou(P.lam2, P.p2, P.eta2_pos, P.eta2_neg, (n, steps))
Z = np.concatenate([np.zeros((n, 1)), dZ.cumsum(1)], 1); t = np.linspace(0, 30, steps + 1)
h0 = math.log(1.16); hit = (Z <= -h0).any(1)
fig, ax = plt.subplots(figsize=(7, 3.2))
for z, h in zip(Z, hit): ax.plot(t, z, lw=0.8, color="tab:red" if h else "0.6")
ax.axhline(-h0, color="k", ls="--", lw=1); ax.text(0.5, -h0 + 0.004, "liquidation: Z = -h0", fontsize=8)
ax.set(xlabel="days", ylabel="spread Z = X1 - X2", title=f"{hit.sum()} of {n} paths liquidated at H0 = 1.16")
plt.show()
""")

# ===================================================================== 3
md(r"""
---
## 3. The model: diffusion plus jumps (3 min)

Each log-price is a **bivariate Kou jump-diffusion**: a correlated Brownian part (vols
$\sigma_1,\sigma_2$, correlation $\rho$) plus, for each leg, jumps arriving at rate $\lambda_i$
whose sizes are exponential — up with probability $p_i$ and mean $\eta_{i,+}$, down with mean
$\eta_{i,-}$.

Why jumps? Liquidations happen in sudden moves. With jumps, the spread can **overshoot** the
barrier: at liquidation the position is already below $H=1$, so you recover less than the
continuous formula says, and in a big enough jump the collateral no longer covers the debt
(**bad debt**). Why *Kou* jumps? Exponential jump sizes are memoryless, which makes the
first-passage problem solvable in closed form (a $3\times3$ linear system; next part).

The benchmark parameters (four-hourly Aave oracle prices, 2026 window):
""")

code(r"""
names = {"sigma": "diffusion vol", "lam": "jumps per year", "p": "P(jump is up)",
         "eta_pos": "mean up-jump", "eta_neg": "mean down-jump"}
tab = pd.DataFrame({"WBTC (1)": [P.sigma1, P.lam1, P.p1, P.eta1_pos, P.eta1_neg],
                    "WETH (2)": [P.sigma2, P.lam2, P.p2, P.eta2_pos, P.eta2_neg]}, index=list(names.values()))
jump_var = sum(l * 2 * (p * u**2 + (1 - p) * d**2) for l, p, u, d in
               [(P.lam1, P.p1, P.eta1_pos, P.eta1_neg), (P.lam2, P.p2, P.eta2_pos, P.eta2_neg)])
print(f"rho = {P.rho:.3f};  spread vol: diffusive {sZ:.3f}, total {math.sqrt(sZ**2 + jump_var):.3f};"
      f"  jumps carry {jump_var / (sZ**2 + jump_var):.0%} of the spread variance")
tab.round(4)
""")

md(r"""
Read this as *many small jumps* (hundreds a year, around half a percent to one percent each),
not rare crashes. The bootstrap in Appendix B shows the data pin down $\sigma_i$ and $\rho$
sharply but the jump split only loosely; the up-probabilities $p_i$ are not identified at all.
That matters for bad debt (a tail quantity), hardly at all for the liquidation probability.
""")

# ===================================================================== 4
md(r"""
---
## 4. The evaluation map (4 min)

Input: a buffer $h_0$ and a horizon $T$ (one month). Output, all exact up to numerical
inversion:

* **survival probability** $p_{\mathrm{surv}}=P(\tau>T)$, $\tau$ the liquidation time;
* **moments of the payoff** on survival, of any admissible order;
* **recovery** if liquidated, *with* the overshoot, and the **probability of bad debt**;
* **expected log wealth** $E[\log W_T]$ (for the Kelly investor).

How, in one breath: a change of measure (*tilting* by $e^{kX_2}$) turns every payoff moment
into a "killed" expectation of the spread alone; its Laplace transform in $T$ solves an
ODE-like equation whose boundary conditions at the barrier form a $3\times3$ linear system
(one condition per downward jump type plus continuity); Talbot inversion brings it back to
time $T$. Each number costs a fraction of a second, against minutes for Monte Carlo, with no
sampling noise.
""")

code(r"""
from optimal_long_short.model.market_params import MarketParams
from optimal_long_short.model.moments import ConditionalMoments
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy
import time

def p_liq(H, T=1/12, params=P):
    s = UnitExposureLongShortStrategy(h0=math.log(H), market=MarketParams(b=b, S10=1, S20=1), T=T)
    return 1 - ConditionalMoments(params=params, strategy=s).p_surv()

t0 = time.time(); grid = np.linspace(1.069, 1.40, 30); pl = [p_liq(H) for H in grid]
print(f"30 buffers in {time.time() - t0:.1f} s")
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(grid, pl, color="tab:blue"); ax.set(xlabel="initial health factor H0", ylabel="P(liquidated within a month)")
top = ax.secondary_xaxis("top", functions=(lambda H: H / (H - b), lambda L: b * L / (L - 1)))
top.set_xlabel("leverage L0"); ax.axhline(0.05, color="0.5", ls=":"); ax.text(1.30, 0.06, "5% budget", fontsize=8)
plt.show()
""")

md(r"""
The paper validates this against Monte Carlo (Tables 4–5): survival agrees once the simulator
is corrected for crossings between grid points; a naive simulator always *overstates*
survival because it misses them.

Now the liquidation side at $H_0=1.16$ ($3\times$): what recovery and overshoot do.
""")

code(r"""
from optimal_long_short.overshoot_recovery import exact_wealth_moments
from optimal_long_short.kelly import expected_log_wealth
w = exact_wealth_moments(P, math.log(1.16), b=b, liq_bonus=0.05, T=1/12)
k = expected_log_wealth(P, math.log(1.16), b=b, liq_bonus=0.05, T=1/12)
pd.Series({
    "P(liquidated)": w["p_liq"],
    "E[W_T], recovery ignored (lose everything)": w["mean_killed"],
    "E[W_T], with exact recovery": w["mean_wealth"],
    "Var[W_T], recovery ignored": w["var_killed"],
    "Var[W_T], with exact recovery": w["var_wealth"],
    "overshoot correction to recovery": w["E_recovery"] / w["E_recovery_cc"] - 1,
    "P(bad debt)": k["p_bad_debt"],
    "E[log W_T]": k["E_log_W"],
}).to_frame("H0 = 1.16").style.format("{:.3g}")
""")

md(r"""
Recovery matters (it roughly halves the variance by removing the "lose everything" outcome);
the overshoot correction is tiny here because the fitted jumps are small. Scale the jumps up
twentyfold and the correction reaches about −25% (Table 3); under the full-history daily fit,
whose jumps are larger, it is −6% and bad debt is $4\times10^{-5}$.
""")

# ===================================================================== 5
md(r"""
---
## 5. Calibration, and what changed on 11 November (3 min)

The parameters come from fitting the model's **characteristic function** to the empirical
one of four-hourly returns (an *ECF* estimator), with two mild penalties that stop the jump
intensity and size running off along a ridge where they trade off against each other.

**The change.** Fitted to the characteristic function alone, the model got the legs'
*second moments* wrong: it understated their covariance by half and so overstated the spread
variance. That was not cosmetic — it flipped the sign of the break-even drift (Part 6) and made
out-of-sample liquidation forecasts too high (Part 9). Because the model's jumps are
independent across legs, the only way it can reproduce co-movement is $\rho$, and the ECF fit
did not push $\rho$ high enough.

So the estimator now carries a **third penalty** that ties the model's variances and
covariance to the sample's. Every number in the paper was re-run on that fit. Appendix D
shows that adding *common jumps* (a third jump process moving both legs) does not fix the
moments on its own; the penalty does.
""")

code(r"""
cj = R("common_jumps.json")["calibrations"]["daily_full"]
cols = {"sample (data)": cj["sample"], "ECF only (old)": cj["models"]["ecf_independent"]["moments"],
        "paper fit (with penalty)": cj["models"]["paper_independent"]["moments"]}
t = pd.DataFrame(cols).loc[["var1", "var2", "cov", "corr", "var_spread"]]
t.index = ["var WBTC", "var WETH", "cov", "corr", "spread variance"]
t.loc["Kelly break-even nu*"] = [cj["realised_breakeven"], cj["models"]["ecf_independent"]["kelly_breakeven"],
                                 cj["models"]["paper_independent"]["kelly_breakeven"]]
print("full-history daily fit, annualised")
t.round(3)
""")

# ===================================================================== 6
md(r"""
---
## 6. Sizing: everything hinges on one break-even drift (4 min)

Different investors use different rules: a **liquidation budget** ("largest leverage with
$p_{\mathrm{liq}}\le5\%$"), **mean–variance** on terminal wealth, **Kelly** (maximise
$E\log W_T$). The map serves all of them. The budget rule needs only survival, so it barely
depends on the drift. The others depend on it heavily.

**The key observation.** Ask whether *the first dollar of debt* helps. With debt $x$ per
unit of equity and no liquidation risk at $x\to0$, wealth is $W=(1+x)R_1-xR_2$, where $R_i$
are the gross returns of the legs, so for Kelly

$$\frac{d}{dx}E[\log W]\Big|_{x=0}=E\Big[1-\frac{R_2}{R_1}\Big].$$

Leverage pays at the margin iff WBTC is expected to outgrow WETH by more than a variance cost.
In the model this becomes: lever iff the spread drift $\nu=\mu_1-\mu_2$ exceeds

$$\nu^\star_{\mathrm{Kelly}}=\sigma_1^2-\rho\sigma_1\sigma_2+\lambda_1\big[M_1(1)+M_1(-1)-2\big],$$

collateral variance minus covariance, plus a jump term. Two facts make this the centre of the
paper: liquidation does not move it (it is set at zero debt, where liquidation vanishes), and
it is the same for static and rebalanced books (Part 10).
""")

code(r"""
from optimal_long_short.common_jumps import CommonJumpParams
DR, BE = R("decision_rules.json"), R("breakeven_drift.json")["calibrations"]["headline_4h"]
print(f"closed-form Kelly break-even at the benchmark: {CommonJumpParams.independent(P).kelly_breakeven():+.4f} per year")
print("break-evens by objective:", {k: round(v, 4) for k, v in DR["nu_star"].items()})
print(f"sample drift nu = {DR['nu_hat']:+.3f}\n")
rows = [{"rule": f"budget p_liq <= {r['p_bar']}", "H0": r["H0"], "leverage": r["L0"]} for r in DR["liquidation_budget"]]
rows += [{"rule": f"{'Kelly' if k == 'kelly' else 'mean-var alpha=' + k}", "H0": b * L / (L - 1), "leverage": L}
         for k, L in DR["optimal_leverage_at_sample_drift"].items()]
pd.DataFrame(rows).set_index("rule").round(3)
""")

code(r"""
lc = BE["leverage_curve"]
fig, ax = plt.subplots(figsize=(7, 3.2))
for k, lab in [("kelly", "Kelly"), ("0.5", "mean-var a=0.5"), ("2.0", "mean-var a=2")]:
    ax.step(lc["nu"], lc[k], where="mid", label=lab)
ax.axvline(BE["nu_star"]["kelly"], color="k", ls=":", lw=1); ax.text(BE["nu_star"]["kelly"] + 0.003, 2.9, "Kelly break-even", fontsize=8)
ax.axvline(DR["nu_hat"], color="tab:red", ls="--", lw=1); ax.text(DR["nu_hat"] + 0.003, 1.1, "sample drift", fontsize=8, color="tab:red")
ax.set(xlabel="drift view nu = mu1 - mu2 (per year)", ylabel="optimal leverage"); ax.legend(fontsize=8, frameon=False)
plt.show()
""")

md(r"""
Each objective has its own break-even (Kelly $-0.018$; mean–variance from $-0.009$ to
$-0.037$, the most risk-averse lowest because a little debt hedges variance). Below it the
rule picks **no leverage**; above it, leverage rises quickly. At the sample drift $+0.10$ the rules lever to $1.9$–$2.6\times$. So the
question "how much leverage?" becomes "is $\nu$ above $\nu^\star\approx-0.02$?"
""")

# ===================================================================== 7
md(r"""
---
## 7. Can the data tell? (3 min)

The break-even can be estimated **without the model**: it is just $E[1-R_2/R_1]$ from daily
returns. For WBTC/WETH over 2023–2026 it is $-0.023$ per year — tightly estimated overall but
with a different sign in different years. The drift $\nu$ itself is the problem: a drift's
standard error depends only on calendar time, not sampling frequency, and over 3.7 years it is
about $0.19$ per year. The margin $\hat\nu-\hat\nu^\star\approx+0.12$ is well inside the noise;
detecting it at two standard errors would need about 40 years of data.
""")

code(r"""
NP = R("nonparametric_benchmarks.json")["kelly_breakeven"]
yrs = {**NP["by_year"], "all": NP["full_history"]}
fig, ax = plt.subplots(figsize=(6, 2.8))
for i, (y, v) in enumerate(yrs.items()):
    ax.errorbar(i, v["nu_star"], yerr=[[v["nu_star"] - v["ci95"][0]], [v["ci95"][1] - v["nu_star"]]],
                fmt="o", color="k" if y == "all" else "tab:blue", capsize=3)
ax.axhline(0, color="0.6", lw=0.8); ax.set_xticks(range(len(yrs)), list(yrs))
ax.set(ylabel="model-free Kelly break-even", title="nu* by year, 95% block-bootstrap CI"); plt.show()
D = R("breakeven_drift.json")["drift_estimates"]["full_history"]
print(f"full-history drift nu = {D['nu']:+.3f} (price {D['nu_price']:+.3f}, carry {D['carry']:+.3f}), "
      f"Newey-West s.e. {D['se_nw']:.3f}")
print("posterior P(leverage pays), carry-anchored prior, Kelly:",
      {k: round(v["P_leverage_pays"]["kelly"], 2) for k, v in R("breakeven_drift.json")["calibrations"].items()})
""")

md(r"""
A Bayesian layer turns this into a probability: with a prior centred on the carry ("no
predictable relative drift"), leverage pays with probability 56–67%. Weak evidence, not a
recommendation. Note also: flip the book (WETH collateral, WBTC debt) and $\nu$ changes sign,
so a drift view picks the *orientation* as well as the buffer.
""")

# ===================================================================== 8
md(r"""
---
## 8. Did leverage pay? A realised backtest (3 min)

No model at all: replay each of 37 Aave pairs hour by hour from January 2023 to October 2026,
with the real supply and borrow rates, Aave's actual liquidation rule (half the debt repaid
plus a bonus) and the risk parameters in force at each hour. Compare the levered book with
holding the collateral unlevered.
""")

code(r"""
pairs = R("realised_backtest.json")["pairs"]
d = pd.DataFrame([{"pair": p["collateral"] + "/" + p["debt"], "horizon": str(r["horizon"]), "L0": str(r["L0"]),
                   "excess": r["excess"]} for p in pairs for r in p["results"]
                  if r["mode"] == "aave" and r["cost_bps"] == 0])
won = d.groupby(["horizon", "L0"])["excess"].apply(lambda e: f"{(e > 0).sum()}/{len(e)}").unstack()
won.index = [{"1": "reset daily", "7": "weekly", "30": "monthly", "90": "quarterly", "365": "yearly",
              "hold": "never reset"}[h] for h in won.index]
print("pairs where leverage beat the unlevered position (excess log growth > 0)")
won.loc[["reset daily", "weekly", "monthly", "yearly", "never reset"]]
""")

md(r"""
Leverage rarely paid: kept at $1.25\times$ by daily resets it won in 4 of 37 pairs, never
significantly, and pooled losses are significant from $2\times$. Held without resets it wins
more often (13 of 37 at $1.25\times$, across all kinds of pair), but never significantly. Caveat:
this is one cycle (a bull market into 2025, then a fall), so it is a history, not a law.
""")

# ===================================================================== 9
md(r"""
---
## 9. Out of sample: are the liquidation probabilities right? (3 min)

For each of 33 months from January 2024, recalibrate on data *before* the month, predict the
probability that the spread falls by $h_0$ within it, and compare with what happened.
""")

code(r"""
S = R("rolling_backtest_common.json")["summary"]
rows = []
for key, lab in [("daily_12m/paper/pred_carry_only", "paper fit"), ("daily_12m/ecf_independent/pred_carry_only", "ECF only (old)")]:
    for h in ("0.05", "0.1", "0.15"):
        v = S[key][h]
        rows.append({"model": lab, "h0": h, "predicted": v["mean_pred"], "realised": v["realised"],
                     "ratio": v["mean_pred"] / v["realised"], "Brier": v["brier"], "Brier, base rate": v["brier_base_rate"]})
pd.DataFrame(rows).set_index(["model", "h0"]).round(3)
""")

md(r"""
With the moment penalty the predictions are modestly high (about $1.15\times$ at $h_0=0.10$);
without it they were $1.37\times$. But neither beats a constant base-rate forecast in Brier
score at the small buffers: the map is *calibrated on average* but cannot tell a risky month
from a calm one. A model-free block bootstrap does about as well. What the model adds over the
bootstrap is everything that rarely happens in the sample: recovery, overshoot, bad debt.
""")

# ===================================================================== 10
md(r"""
---
## 10. Rebalancing, and the takeaways (3 min)

The map treats a *static* book (fixed coin amounts). A natural worry: real investors
rebalance. Section 8.3 computes the growth of a book reset to constant leverage continuously
or every $\Delta$ days. Its slope at $L=1$ is exactly $\nu-\nu^\star_{\mathrm{Kelly}}$, so the
**break-even is the same** for static and rebalanced books (before trading costs; costs add a
wedge of $\kappa\,E|1-R_2/R_1|/\Delta$). Only *how much* leverage pays above it depends on the
policy.
""")

code(r"""
RB = R("rebalancing_policies.json"); cfg, h = RB["config"], RB["calibrations"]["headline"]
fig, ax = plt.subplots(figsize=(7, 3.2))
for k in ("continuous", "30d"):
    if k in h["optimal_L_by_nu"]:
        ax.plot(cfg["nu_grid"], h["optimal_L_by_nu"][k], label=k, drawstyle="steps-mid")
ax.axvline(h["nu_star_kelly"], color="k", ls=":", lw=1)
ax.set(xlabel="drift view nu", ylabel="growth-optimal leverage", title="all policies switch on at the same nu*")
ax.legend(title="reset", fontsize=8, frameon=False); plt.show()
""")

md(r"""
### What the paper claims (the three contributions)

1. **A semi-analytic evaluation map** for leveraged long–short positions under jumps:
   survival, payoff moments, exact recovery with overshoot, bad-debt probability and expected
   log wealth, from one $3\times3$ barrier system. Fast and validated.
2. **One break-even drift decides sizing** for every usual objective; liquidation leaves it
   unchanged at the margin, rebalancing does not move it, and it can be estimated without a
   model. For WBTC/WETH the data cannot say whether the drift clears it, and ex post leverage
   rarely paid.
3. **The calibration must match the legs' second moments.** A characteristic-function fit
   that does not gets the break-even's sign wrong and overstates liquidations; the moment
   penalty fixes both, common jumps do not.

**So the deliverable is the map, not a leverage number**: a tool to evaluate a buffer under
a *stated* drift view or stress scenario, giving the recovery, overshoot and bad debt that the
data alone cannot.

### Where to go next

| If you want… | Read |
|---|---|
| the derivations, slowly | notebook 06 (from scratch) |
| every result reproduced | notebook 05, `jobs/reproduce_merged_paper.sh` |
| which script makes which table | `results/README.md` |
| the paper | `latex/optimal_long_short_merged.tex` (38 pages) |

### Glossary

$b$ liquidation threshold · $H$ health factor · $h_0=\log H_0$ log buffer ·
$L_0=H_0/(H_0-b)$ leverage · $Z=X_1-X_2$ log spread · $\tau$ liquidation time ·
$\nu=\mu_1-\mu_2$ spread drift (price plus carry) · $\nu^\star$ break-even drift ·
ECF empirical characteristic function · overshoot: how far below the barrier a jump lands ·
bad debt: collateral worth less than the debt at liquidation.
""")


def main() -> None:
    cells = []
    for kind, text in CELLS:
        base = {"cell_type": kind, "id": f"cell-{len(cells):03d}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            base.update({"execution_count": None, "outputs": []})
        cells.append(base)
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.12"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = Path(__file__).resolve().parent / "07_thirty_minute_tour.ipynb"
    out.write_text(json.dumps(nb, indent=1))
    n_md = sum(1 for k, _ in CELLS if k == "markdown")
    print(f"wrote {out}  ({len(cells)} cells: {n_md} markdown, {len(cells) - n_md} code)")


if __name__ == "__main__":
    main()

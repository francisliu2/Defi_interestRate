r"""Headline swap (user decision 10 Dec 2026): 140-day window -> full Aave v3 history (4h bars).

Applies exact, asserted replacements to latex/A3_ecosta_main.tex. Table bodies come from
results/fullhistory_20261204/swap_tex_snippets.json (jobs/fullhistory_tables.py); prose numbers
from that file, results/fullhistory_20261204/text_numbers.json (jobs/fullhistory_text_numbers.py),
diff_headline_numbers.csv (jobs/fullhistory_diff.py) and the named result jsons. Run once on the
tagged fallback (a3-approved-elsarticle).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "latex/A3_ecosta_main.tex"
SN = json.load(open(ROOT / "results/fullhistory_20261204/swap_tex_snippets.json"))
t = TEX.read_text()


def rep(old, new):
    global t
    n = t.count(old)
    assert n == 1, (n, old[:120])
    t = t.replace(old, new)


def rep_block(start, end, new):
    """Replace from the line starting with `start` up to and including the line starting with `end`."""
    global t
    i = t.index(start)
    assert t.count(start) == 1, start
    j = t.index(end, i)
    j = t.index("\n", j)
    t = t[:i] + new + t[j:]


# ---------------- abstract -----------------------------------------------------------------
rep(r"""rebalanced books, and that can be estimated without a model. For WBTC/WETH on Aave v3 it is a few
percent per year and changes sign from year to year, against a drift standard error of about
$0.2$, so the data cannot tell an investor whether to lever;""",
r"""rebalanced books, and that can be estimated without a model. For WBTC/WETH over the full Aave v3
history (2023-2026) it is within a few percent per year of zero and changes sign from year to year,
against a drift standard error of about $0.2$, so the data cannot tell an investor whether to lever;""")

# ---------------- introduction -------------------------------------------------------------
rep(r"""ECF fit without a second-moment penalty does much worse: it understates the legs' covariance by
half, overpredicts""", r"""ECF fit without a second-moment penalty does much worse: it understates the legs' covariance by
half to two thirds, overpredicts""")
rep(r"""Appendix~\ref{app:carry}.

The framework abstracts""", r"""Appendix~\ref{app:carry}. Appendix~\ref{sec:crash} replays the October-December 2026 crash out of
sample, with the parameters frozen, as a stress test.

The framework abstracts""")

# ---------------- Section 3.2 benchmark calibration ----------------------------------------
rep(r"""penalised ECF matching (Appendix~\ref{sec:calibration}) to $840$ four-hour WBTC (asset~1) and WETH
(asset~2) log-returns on Aave v3 Ethereum, after subtracting an exponentially weighted mean. The
estimator matches the characteristic function on a frequency grid and, through a third penalty,
the legs' annualised variances and covariance; the fit reproduces them to the third decimal. The
jumps it finds are many and small ($350$-$450$ per year, mean size $0.4$-$1.1\%$) and carry
$7$-$13\%$ of each leg's variance but, because the diffusive parts are highly correlated, $58\%$
of the spread's. This
headline window, a recent $140$-day sample (2026-03-17 to 2026-08-04), reflects current reserve
conditions but is short and unusually calm for the spread (Appendix~\ref{sec:full-history}); every
sizing result is therefore also reported for the full $3.7$-year history and the sample from 2024
(Tables~\ref{tab:thresholds}, \ref{tab:fullhist} and~\ref{tab:common}), and the conclusions are the same.
Appendix~\ref{sec:common} shows what the second-moment penalty does: without it the ECF fit
understates the legs' covariance by half, overstates""",
r"""penalised ECF matching (Appendix~\ref{sec:calibration}) to $7{,}980$ four-hour WBTC (asset~1) and
WETH (asset~2) log-returns on Aave v3 Ethereum, the full history from 2023-01-28 to 2026-10-13
($3.7$ years; Appendix~\ref{sec:full-history} describes the panel), after subtracting an
exponentially weighted mean. The estimator matches the characteristic function on a frequency grid
and, through a third penalty, the legs' annualised variances and covariance; the fit reproduces them
to within $0.004$. The jumps it finds are many and small ($284$-$414$ per year, mean size
$0.7$-$1.1\%$) and carry $20$-$21\%$ of each leg's variance but, because the diffusive parts are
highly correlated, $73\%$ of the spread's. The fit puts both up-jump probabilities on their bounds
($p_1=0.001$, $p_2=0.999$): WBTC jumps only down and WETH only up, so every spread jump is downward,
offset by a positive diffusive spread drift. On the recent window the bootstrap finds the $p_i$ not
identified (Appendix~\ref{sec:ecf-ident}), and a refit that adds the October-December 2026 crash
flips $p_2$ to $0.001$ (Appendix~\ref{sec:crash}), so this sign pattern is a property of the point
estimate rather than of the data. Every sizing result is also reported for daily bars over the same
history, for four-hourly bars from 2024 and for the recent $140$-day window (2026-03-17 to
2026-08-04) on which earlier versions of this paper were calibrated (Tables~\ref{tab:thresholds},
\ref{tab:fullhist} and~\ref{tab:common}); the break-evens have the same sign in all four, but under
the four-hourly full-history fit they are an order of magnitude closer to zero
(Section~\ref{sec:sizing}). Appendix~\ref{sec:common} shows what the second-moment penalty does:
without it the ECF fit understates the legs' covariance by two thirds, overstates""")
rep(r"""normalizers, whose difference ($+0.67$, bootstrap standard error $0.81$) is not an estimate of the
window's realised spread drift. The benchmark therefore states its drift explicitly. It uses the window's sample drifts in
the price-growth convention of \eqref{eq:expected-price-growth}, including the Aave supply and borrow rates,
$\mu_1=-0.314$ and $\mu_2=-0.417$, so that the spread drift is $\nu=\mu_1-\mu_2=+0.103$ per year
($+0.128$ in price growth, $-0.025$ in net carry). Both legs fell over the window.""",
r"""normalizers, whose difference ($-3.96$; $+0.67$ on the recent window, with bootstrap standard
error $0.81$) is not an estimate of the sample's realised spread drift. The benchmark therefore
states its drift explicitly. It uses the sample drifts in the price-growth convention of
\eqref{eq:expected-price-growth}, including the Aave supply and borrow rates, $\mu_1=+0.505$ and
$\mu_2=+0.402$, so that the spread drift is $\nu=\mu_1-\mu_2=+0.103$ per year ($+0.130$ in price
growth, $-0.027$ in net carry). Both legs rose over the sample.""")
rep_block(r"Benchmark drift $\mu_i$ (sample, incl.\ carry) &", r"Brownian correlation $\rho$; covariance, model (sample)",
          SN["num_params"])
rep(r"""\caption{Benchmark parameters: $840$ four-hour WBTC/WETH log-returns, Aave v3 Ethereum,
2026-03-17 to 2026-08-04.""", r"""\caption{Benchmark parameters: $7{,}980$ four-hour WBTC/WETH log-returns, Aave v3 Ethereum,
2023-01-28 to 2026-10-13.""")
rep(r"""drifts are the window's sample price-growth rates plus the average Aave rates ($0.0061\%$ WBTC
supply, $2.5104\%$ WETH borrow). Prices are oracle-implied USD values (reserve TVL / supplied
balance); initial prices are the last sample (2026-08-04 16:00 UTC). The gap between $\mu_i^X$ and
the model log drift is the mean jump term $\lambda_i\bar J_i$, with
$\bar J_i=p_i\eta_{i,+}-(1-p_i)\eta_{i,-}$ ($-0.98$ per year for WBTC, $-2.54$ for WETH).
The ECF drift normalizers, not used here, are reported in Table~\ref{tab:bootstrap}. Scripts""",
r"""drifts are the sample price-growth rates plus the average Aave rates ($0.0636\%$ WBTC
supply, $2.7738\%$ WETH borrow). Prices are oracle-implied USD values (reserve TVL / supplied
balance); initial prices are the last sample (2026-10-13 08:00 UTC). The gap between $\mu_i^X$ and
the model log drift is the mean jump term $\lambda_i\bar J_i$, with
$\bar J_i=p_i\eta_{i,+}-(1-p_i)\eta_{i,-}$ ($-2.93$ per year for WBTC, $+3.13$ for WETH).
The ECF drift normalizers, not used here, are reported in Table~\ref{tab:fullhist}. Scripts""")

# ---------------- Section 5 root check -------------------------------------------------------
rep(r"""classifies them by the rank of their real parts rather than by sign. At the headline calibration the
sign split holds at every Talbot node, and node counts from $M=16$ to $48$ agree to $10^{-8}$. It
also holds at every node used for $k=0,1,2$ under the full-history daily and 2024 calibrations, whose
jumps are larger; the third and fourth roots stay at least $11$ from the imaginary axis (script
\texttt{talbot\_root\_check.py}).""",
r"""classifies them by the rank of their real parts rather than by sign. At the headline calibration the
sign split fails at $5$ of the $32$ Talbot nodes for $k=0,1,2$, so there the rank-based
classification is what is used; the resulting survival probability agrees with an exact jump-time
simulation (Section~\ref{sec:mc-benchmark}), and node counts from $M=16$ to $48$ agree to $10^{-8}$.
The split holds at every node used for $k=0,1,2$ under the full-history daily calibration, whose
third and fourth roots stay at least $11$ from the imaginary axis, and fails at one node under the
2024 calibration (script \texttt{talbot\_root\_check.py}).""")

# ---------------- Remark: liquidation convention ----------------------------------------------
rep(r"""$T$) gives $\E[W_T]$ higher than the full close-out by $0.0005$, $0.0030$, $0.0063$ and $0.0129$
(standard errors $\le0.0001$) and a $1$-$7\%$ lower standard deviation; the simulated close-out matches
the exact value of Section~\ref{sec:recovery} to $8\times10^{-4}$. The absorbing convention is slightly
conservative, by about $0.06$ times the liquidation probability.""",
r"""$T$) gives $\E[W_T]$ higher than the full close-out by $0.0006$, $0.0031$, $0.0067$ and $0.0152$
(standard errors $\le0.0002$) and a $1$-$6\%$ lower standard deviation; the simulated close-out matches
the exact value of Section~\ref{sec:recovery} to $2\times10^{-3}$. The absorbing convention is slightly
conservative, by about $0.06$-$0.08$ times the liquidation probability.""")

# ---------------- Section 6 recovery ------------------------------------------------------------
rep(r"""Recovery is material. At $H_0=1.16$ ($p_{\mathrm{liq}}=0.033$) it raises mean terminal wealth from
$0.969$ to $0.987$ and cuts its variance from $0.057$ to $0.031$""",
r"""Recovery is material. At $H_0=1.16$ ($p_{\mathrm{liq}}=0.157$) it raises mean terminal wealth from
$0.953$ to $1.039$ and cuts its variance from $0.213$ to $0.090$""")
rep(r"""At the headline calibration's jump sizes ($\eta\approx0.4$-$1.1\%$) the correction is small: at $H_0=1.16$ mean
recovery falls from $0.0187$ to $0.0186$ ($-0.5\%$) and wealth variance rises by $0.3\%$.""",
r"""At the headline calibration's jump sizes ($\eta\approx0.7$-$1.6\%$) the correction is modest: at $H_0=1.16$ mean
recovery falls from $0.0889$ to $0.0854$ ($-3.9\%$) and wealth variance rises by $3.9\%$.""")
rep(r"""volatile market. The correction reaches $-13\%$ at $s=10$ and $-25\%$ at $s=20$. Design~B
also divides intensity by $s^2$, holding jump variance fixed - genuinely rarer, larger jumps. The
correction is just as large ($-11\%$ at $s=10$, $-26\%$ at $s=20$). The driver is
jump size rather than jump variance: at fixed variance the correction grows as fast,
while the headline jumps carry $58\%$ of the spread variance yet give only $-0.5\%$
because each is small.""",
r"""volatile market. The correction reaches $-53\%$ at $s=10$ and $-106\%$ at $s=20$, where mean
recovery turns negative. Design~B also divides intensity by $s^2$, holding jump variance fixed -
genuinely rarer, larger jumps. The correction is nearly as large ($-43\%$ at $s=10$, $-87\%$ at
$s=20$). The driver is jump size rather than jump variance: at fixed variance the correction grows
almost as fast, while the headline jumps carry $73\%$ of the spread variance yet give only $-4\%$
because each is small.""")
rep(r"""\citealt{RamezaniZeng2007} and Appendix~\ref{sec:ecf-ident}), so there the correction is small. It is
not small under every calibration: the full-history daily fit of Appendix~\ref{sec:full-history},
whose jumps are fewer and larger""",
r"""\citealt{RamezaniZeng2007} and Appendix~\ref{sec:ecf-ident}), so there the correction is modest. It is
larger under the daily fit of Appendix~\ref{sec:full-history}, whose jumps are fewer and larger""")
rep_block(r"$1\times$ (fitted)  & $0.019$", r"$20\times$          & $0.329$", SN["overshoot_rows"])
rep(r"""$p_{\mathrm{liq}}$: under Design~A $p_{\mathrm{liq}}$ rises from $0.03$ to $0.82$ (continuous mean
recovery $0.019\to0.440$); under Design~B it falls to $0.016$ ($\to0.008$).""",
r"""$p_{\mathrm{liq}}$: under Design~A $p_{\mathrm{liq}}$ rises from $0.16$ to $0.79$ (continuous mean
recovery $0.089\to0.464$); under Design~B it falls to $0.064$ ($\to0.039$).""")
rep(r"""system. At the benchmark the weights reproduce the hitting moments at $j=5$ and $j=10$ to about
$10^{-10}$, which checks the structure independently.""",
r"""system. At the recent-window calibration the weights reproduce the hitting moments at $j=5$ and
$j=10$ to about $10^{-10}$, which checks the structure independently.""")
rep(r"""It is $1\times10^{-11}$ at $H_0=1.16$ under the headline calibration, where jumps are about one
percent or less, and $4\times10^{-5}$ under the full-history daily calibration.""",
r"""It is $1\times10^{-9}$ at $H_0=1.16$ under the headline calibration, where jumps are about one
percent, and $4\times10^{-5}$ under the daily calibration (Appendix~\ref{sec:full-history}).""")
rep(r"""immaterial at the headline calibration and of order $10^{-3}$ in $\E[\log W_T]$ at the thinnest
buffer under the full-history one.""", r"""immaterial at the headline calibration and of order $10^{-3}$ in $\E[\log W_T]$ at the thinnest
buffer under the daily one.""")
rep(r"""bridge-corrected Monte Carlo that records the exact leg values at liquidation agrees to within $0.5$
standard errors at""", r"""bridge-corrected Monte Carlo that records the exact leg values at liquidation agrees to within $1.1$
standard errors at""")

# ---------------- Section 7 numerical results -----------------------------------------------
rep_block(r"$0.07$ & $1.07$ & $0.7040$", r"$2.00$ & $7.39$ & $1.0000$ & $1.0000$ & $0.9752$", SN["results_rows"])
rep(r"""$\infty$ & $\infty$ & $1.0000$ & - & $0.9742$ & $0.0110$ & $0.3196$ & $0.1824$ & $0.9742$ & $0.0110$ \\""",
    r"""$\infty$ & $\infty$ & $1.0000$ & - & $1.0430$ & $0.0177$ & $0.3489$ & $0.2169$ & $1.0430$ & $0.0177$ \\""")
rep(r"""bottom row is the analytical no-shorting limit; Laplace at $h_0=20$ matches it to relative error
below $4\times10^{-6}$.""", r"""bottom row is the analytical no-shorting limit; Laplace at $h_0=20$ matches it to relative error
below $2\times10^{-6}$.""")
rep(r"""The conditional moments agree with MC to within $0.003$ (mean), $0.0001$ (variance), $0.017$
(skewness) and $0.04$ (excess kurtosis) at every tabulated buffer. The Laplace method took $0.3$-$0.7$\,s per buffer for all five inversions against $125$-$183$\,s for MC,""",
r"""The conditional moments agree with MC to within $0.006$ (mean), $0.0005$ (variance), $0.017$
(skewness) and $0.02$ (excess kurtosis) at every tabulated buffer. The Laplace method took $0.13$-$0.14$\,s per buffer for all five inversions against $48$-$50$\,s for MC,""")
rep(r"""applied and checked at step ends. At $h_0=0.07$ (Table~\ref{tab:mcconv}) the bridge-corrected
estimate is within two standard errors of the Laplace value $0.70399$ from $250$ steps on, and
$3.6$ standard errors low at $125$ steps, a residual discretisation effect. A grid-free simulation
that samples the jump times and applies the bridge probability between them, which is exact, gives
$0.70364$ with standard error $0.00032$ on $2\times10^6$ paths ($z=1.1$). The naive check is biased
by $+0.010$ at $125$ steps and still $+0.003$ at $4{,}000$.""",
r"""applied and checked at step ends. At $h_0=0.07$ (Table~\ref{tab:mcconv}) the bridge-corrected
estimate is within one standard error of the Laplace value $0.53900$ from $1{,}000$ steps on, and
$2.8$ to $10.9$ standard errors high at $125$-$500$ steps, a residual discretisation effect of the
jumps checked at step ends. A grid-free simulation that samples the jump times and applies the
bridge probability between them, which is exact, gives $0.53849$ with standard error $0.00035$
($z=1.5$). The naive check is biased by $+0.022$ at $125$ steps and still $+0.004$ at $4{,}000$.""")
rep(r"""error of $10^{-3}$, against $50$\,ms for the noise-free Laplace survival probability: nearly three
orders of magnitude, and without sampling error.""", r"""error of $10^{-3}$, against $13$\,ms for the noise-free Laplace survival probability: three
orders of magnitude, and without sampling error.""")
rep(r"""stable: varying $M$ from $16$ to $48$ changes $p_{\mathrm{surv}}(h_0{=}0.07)$ by less than
$10^{-8}$. At $500$ steps, $200{,}000$ bridge-corrected paths take about $37$\,s for a standard""",
r"""stable: varying $M$ from $16$ to $48$ changes $p_{\mathrm{surv}}(h_0{=}0.07)$ by less than
$10^{-8}$. At $1{,}000$ steps, $200{,}000$ bridge-corrected paths take about $23$\,s for a standard""")
rep_block(r"$125$   & $0.7003", r"$4{,}000$ & $0.7019", SN["mcconv_rows"])
rep(r"""${\approx}1.0\times10^{-3}$, Laplace reference $0.70399$;""", r"""${\approx}1.1\times10^{-3}$, Laplace reference $0.53900$;""")
rep(r"""Figure~\ref{fig:sensitivity} sweeps each parameter in turn. At $H_0=1.2$ (benchmark survival
$0.99$) \emph{correlation} matters most, through the spread variance: lowering $\rho$ from $0.94$ to
$0.5$ cuts survival to $0.85$. The \emph{horizon} comes next: survival is $1.00$ at one week and
$0.90$ at three months. Doubling the \emph{diffusion volatilities} lowers survival to $0.92$ and
doubling the \emph{jump intensities} to $0.96$: jumps carry $58\%$ of the spread variance at the
benchmark, but doubling $\sigma$ quadruples the diffusive variance while doubling $\lambda$ only
doubles the jump variance.""",
r"""Figure~\ref{fig:sensitivity} sweeps each parameter in turn. At $H_0=1.2$ (benchmark survival
$0.91$) \emph{correlation} and the \emph{horizon} matter most: lowering $\rho$ from $0.95$ to $0.5$
cuts survival to $0.75$, and survival is $1.00$ at one week and $0.73$ at three months. Doubling the
\emph{jump intensities} lowers survival to $0.81$ and doubling the \emph{diffusion volatilities} to
$0.82$: jumps carry $73\%$ of the spread variance at the benchmark, so doubling $\lambda$ adds almost
as much spread variance as doubling $\sigma$, and in this fit every spread jump is downward.""")
rep(r"""\includegraphics[width=0.95\linewidth]{fig_sensitivity_merged.pdf}""",
    r"""\includegraphics[width=0.95\linewidth]{../results/fullhistory_20261204/figures/fig_sensitivity_merged.pdf}""")

# ---------------- Section 8 sizing ---------------------------------------------------------------
rep_block(r"Liquidation budget \eqref{eq:rule-constrained} & $\bar p=0.01$", r"Mean-variance, $\alpha=2$, no relative-drift view", SN["rules_rows"])
rep(r"""$5\%$ budget it selects $L_0$ between $2.87$ and $3.37$ for any drift from $-0.5$ to $+0.6$ per year.
The mean-variance and Kelly selections are driven by the drift: at the sample drift they lever
moderately, and without a relative-drift view all but the most risk-averse select the unlevered
position ($\alpha=2$ borrows $0.08$ per unit of equity, as a variance hedge).""",
r"""$5\%$ budget it selects $L_0$ between $2.52$ and $2.85$ for any drift from $-0.5$ to $+0.6$ per year.
The mean-variance and Kelly selections are driven by the drift: at the sample drift they lever
moderately, and without a relative-drift view every rule selects the unlevered position.""")
rep(r"""Section~\ref{sec:realised} that a model-free estimate agrees with it. The break-even views are small
and negative (Table~\ref{tab:thresholds}): $-0.9$ to $-4.5\%$ per year across the three calibrations,
close to linear in $\alpha$, with Kelly near $\alpha=1$. Equation~\eqref{eq:kelly-breakeven} says
why. The diffusion part is negative ($-0.028$ to $-0.054$), because WBTC is the less volatile leg
($\sigma_1<\rho\sigma_2$): at the margin, shorting WETH against WBTC reduces diffusive risk. WBTC's
own jumps, which the short leg does not hedge, add back $+0.010$ to $+0.035$ but do not reverse the
sign. The Kelly break-even also needs no model: its sample counterpart (Section~\ref{sec:realised})
is $-0.023$ over the full history (20-day block-bootstrap standard error $0.009$; 95\% interval
$-0.041$ to $-0.006$) and $-0.035$ over the headline window, against the model's $-0.018$ to
$-0.019$; the agreement is largely by construction, since the estimator matches the variance and
covariance that make up the diffusion part (Appendix~\ref{sec:common}, where the fit without that
penalty gives $+0.008$ to $+0.049$).""",
r"""Section~\ref{sec:realised} that a model-free estimate agrees with it. The break-even views are small
and negative (Table~\ref{tab:thresholds}): $-0.05$ to $-0.3\%$ per year under the headline
calibration and $-0.9$ to $-4.5\%$ under the other three, close to linear in $\alpha$, with Kelly
between $\alpha=0.5$ and $\alpha=1$. Equation~\eqref{eq:kelly-breakeven} says why. The diffusion part
is negative ($-0.028$ to $-0.054$), because WBTC is the less volatile leg ($\sigma_1<\rho\sigma_2$):
at the margin, shorting WETH against WBTC reduces diffusive risk. WBTC's own jumps, which the short
leg does not hedge, add back $+0.010$ to $+0.042$; under the headline calibration they almost cancel
the diffusion part ($+0.0416$ against $-0.0421$), which is why its break-even is close to zero. The
Kelly break-even also needs no model: its sample counterpart (Section~\ref{sec:realised}) is $-0.023$
over the full history from daily returns (20-day block-bootstrap standard error $0.009$; 95\%
interval $-0.041$ to $-0.006$), $-0.006$ from the four-hourly returns the headline fit uses, and
$-0.035$ over the recent window, against the models' $-0.0005$ (headline) and $-0.018$ to $-0.019$
(the other three); the agreement is largely by construction, since the estimator matches the
variance and covariance that make up the diffusion part (Appendix~\ref{sec:common}, where the fit
without that penalty gives $+0.008$ to $+0.073$).""")
rep(r"""\texttt{nonparametric\_benchmarks.py}). With no relative-drift view, $\nu$ equals the net carry
($\approx-2.5\%$): above the break-evens for $\alpha\le1$ and Kelly only by a few tenths of a
percent, and below those for $\alpha=2$, so the unlevered position is optimal for the former and a
risk-averse investor would borrow a little without a view, as a variance hedge. Above""",
r"""\texttt{nonparametric\_benchmarks.py}). With no relative-drift view, $\nu$ equals the net carry
($\approx-2.7\%$), below every headline break-even, so the unlevered position is optimal for every
objective; under the daily and recent-window calibrations, whose break-evens are lower, the carry
lies above those for $\alpha\le1$ and Kelly by a few tenths of a percent, and a risk-averse investor
($\alpha=2$) would borrow a little without a view, as a variance hedge. Above""")
rep_block(r"Headline, 4h, 2026-03 to 08 ($0.38$ y) & $0.267$", r"2024 onward, 4h ($2.8$ y) & $0.405$", SN["thresholds_rows"])
rep(r"""\includegraphics[width=0.95\linewidth]{fig_buffer_drift.pdf}""",
    r"""\includegraphics[width=0.95\linewidth]{../results/fullhistory_20261204/figures/fig_buffer_drift.pdf}""")
rep(r"""on terminal wealth ($\alpha=0.5,1,2$) and Kelly, exact recovery, over the full buffer range. Left:
headline calibration; right: full-history daily calibration.""",
r"""on terminal wealth ($\alpha=0.5,1,2$) and Kelly, exact recovery, over the full buffer range. Left:
headline calibration (full history, four-hourly); right: full-history daily calibration.""")
rep(r"""(Figure~\ref{fig:rebalancing}). At the full-history calibration and sample drift ($\nu=+0.10$),
daily and $30$-day resets track continuous rebalancing to $0.003$ per year up to $L=2$ (optimum
$1.8$-$1.9$), yearly resets optimise at $1.5$, and above $L=2.5$ a monthly-reset book is liquidated
while a continuously rebalanced one deleverages. Hourly Monte Carlo reproduces $g(L)-g(1)$ to $2\times10^{-4}$, and at the window's own drift the model's excess growth
for WBTC/WETH lies within one (large) standard error of the realised one at every reset and leverage of
Section~\ref{sec:realised}, a consistency check rather than a test.""",
r"""(Figure~\ref{fig:rebalancing}). At the full-history daily calibration and sample drift ($\nu=+0.10$),
daily and $30$-day resets track continuous rebalancing to $0.003$ per year up to $L=2$ (optimum
$1.8$-$1.9$; $1.6$-$1.7$ under the headline calibration), yearly resets optimise at $1.5$ ($1.4$),
and above $L=2.5$ a monthly-reset book is liquidated while a continuously rebalanced one
deleverages. Hourly Monte Carlo reproduces $g(L)-g(1)$ to within $1.7$ standard errors, and at the
sample drift the daily model's excess growth for WBTC/WETH lies within one (large) standard error of
the realised one at every reset and leverage of Section~\ref{sec:realised}, a consistency check rather
than a test.""")
rep(r"""in every calibration. With $R_i$ the legs' gross returns over $\Delta$,""",
    r"""in every calibration. Under the daily calibration, with $R_i$ the legs' gross returns over $\Delta$,""")
rep(r"""\includegraphics[width=0.95\linewidth]{fig_rebalancing.pdf}""",
    r"""\includegraphics[width=0.95\linewidth]{../results/fullhistory_20261204/figures/fig_rebalancing.pdf}""")
rep(r"""leverage, by policy, at the full-history calibration and sample drift. Right: growth-optimal
leverage against a drift view (grid steps $0.1$ in $L$, $0.02$ in $\nu$) under continuous rebalancing
and $30$-day resets;""", r"""leverage, by policy, at the full-history daily calibration and sample drift. Right: growth-optimal
leverage against a drift view (grid steps $0.1$ in $L$, $0.02$ in $\nu$) under continuous rebalancing
and $30$-day resets, for the headline and the daily (``full-history'') calibrations;""")
rep(r"""\citep{Merton1980}, so, as in Section~\ref{sec:benchmark}, we use sample means. The headline window gives
$\nu=+0.10$ (price $+0.13$, carry $-0.025$) with a Newey-West standard error of $0.34$; the full
$3.7$-year daily history gives $\nu=+0.10$ (price $+0.13$, carry $-0.03$) with a Newey-West and
block-bootstrap standard error of $0.19$; and the yearly estimates of $\nu_{\mathrm{price}}$ range
from $-0.16$ to $+0.34$ with standard errors of $0.3$-$0.5$. Both point estimates lie above every
break-even of Table~\ref{tab:thresholds}, and at them the optimal leverage is moderate ($1.9$-$2.6$
under the headline calibration, $1.4$-$2.2$ under the full-history ones). But the standard errors
are several times the gap between estimate and break-even: the full-history margin""",
r"""\citep{Merton1980}, so, as in Section~\ref{sec:benchmark}, we use sample means. The headline sample
gives $\nu=+0.103$ (price $+0.130$, carry $-0.027$) with a Newey-West standard error of $0.19$ from
four-hourly returns; daily returns over the same $3.7$ years give $\nu=+0.10$ (price $+0.13$, carry
$-0.03$) with a Newey-West and block-bootstrap standard error of $0.19$; the recent window gave
$\nu=+0.10$ with $0.34$; and the yearly estimates of $\nu_{\mathrm{price}}$ range from $-0.16$ to
$+0.34$ with standard errors of $0.3$-$0.5$. The point estimates lie above every break-even of
Table~\ref{tab:thresholds}, and at them the optimal leverage is moderate ($1.3$-$2.2$ under the
headline calibration, $1.4$-$2.2$ under the daily and 2024 ones, $1.9$-$2.6$ under the recent
window). But the standard errors are several times the gap between estimate and break-even: the
daily full-history margin""")
rep(r"""Held the other way round (WETH collateral, WBTC debt) the book has $\nu=-0.11$, so a""",
    r"""Held the other way round (WETH collateral, WBTC debt) the book has $\nu=-0.12$, so a""")
rep(r"""pays, $\P(\nu>\nu^\star)$, is $54$-$60\%$ under the headline calibration and $64$-$73\%$ under
the full-history ones ($63$-$78\%$ under a flat prior). Maximising""",
r"""pays, $\P(\nu>\nu^\star)$, is $62\%$ under the headline calibration, $64$-$73\%$ under the daily
and 2024 ones and $54$-$60\%$ under the recent window ($63$-$78\%$ under a flat prior). Maximising""")
rep(r"""$\nu^\star_{\mathrm{Kelly}}+\tfrac12Ts^2$, with $s$ the posterior standard deviation; the prior pulls the
mean to $+0.008$ (headline) and $+0.039$ (full history), above the thresholds of $-0.017$ to $-0.018$,
so Bayes-Kelly levers, to $1.3$-$1.4$.""",
r"""$\nu^\star_{\mathrm{Kelly}}+\tfrac12Ts^2$, with $s$ the posterior standard deviation; the prior pulls the
mean to $+0.041$ (headline), $+0.039$ (daily and 2024) and $+0.008$ (recent window), above the
thresholds of $+0.0003$ (headline) and $-0.017$ to $-0.018$, so Bayes-Kelly levers, to $1.2$-$1.4$.""")
rep(r"""pairs correctly. For WBTC/WETH, $\hat\nu^\star=-0.023$ (daily; $-0.026$ four-hourly), against the
full-history model's $-0.019$. The agreement comes from the estimator's second-moment penalty.
Fitted without it (Appendix~\ref{sec:common}), the model understates""",
r"""pairs correctly. For WBTC/WETH, $\hat\nu^\star=-0.023$ (daily; $-0.026$ four-hourly), against the
daily full-history model's $-0.019$; the headline model's $-0.0005$ is closer to zero, as is the
model-free value on its own four-hourly sample ($-0.006$). The agreement comes from the estimator's
second-moment penalty. Fitted without it (Appendix~\ref{sec:common}), the daily model understates""")

# ---------------- Conclusion --------------------------------------------------------------------
rep(r"""estimated without a model: for WBTC/WETH it is $-2.3\%$ per year over 2023-2026 but has changed sign
from year to year,""", r"""estimated without a model: for WBTC/WETH it is $-2.3\%$ per year over 2023-2026 (the full-history
model's is $-0.05\%$) but has changed sign from year to year,""")
rep(r"""five to fifteen (Table~\ref{tab:bootstrap}), so it is a scenario quantity rather than a forecast.""",
    r"""five to fifteen on the recent window (Table~\ref{tab:bootstrap}), so it is a scenario quantity rather
than a forecast. The October-December 2026 crash (Appendix~\ref{sec:crash}) is one $51$-day stress
test, not a validation: the frozen model got the spread, and hence liquidation, right and the legs'
tails wrong, so it says nothing reliable about the dollar loss of a book whose collateral is long
BTC.""")

# ---------------- Appendix B ---------------------------------------------------------------------
rep(r"""bootstrap (block length $12$, $B=200$, each resample recalibrated with the headline bounds and
penalties from $8$ starts; Table~\ref{tab:bootstrap}) shows the consequences.""",
r"""bootstrap on the recent $140$-day window (block length $12$, $B=200$, each resample recalibrated
with the headline bounds and penalties from $8$ starts; Table~\ref{tab:bootstrap}; not rerun on the
full history) shows the consequences.""")
rep(r"""\caption{Block-bootstrap standard errors ($B=200$), each resample recalibrated with the headline
bounds""", r"""\caption{Block-bootstrap standard errors ($B=200$), recent $140$-day window (2026-03-17 to
2026-08-04), each resample recalibrated with the headline bounds""")
rep(r"""\emph{In the headline window the fitted jumps are tail-fattening, not rare and large.} Fitting GBM,
Merton (Gaussian jumps)
and Kou to the ECF of the spread $Z$ on a common grid, Kou has the smallest in-sample objective
($1.7\times10^{-6}$ against $1.3\times10^{-5}$ and $3.4\times10^{-4}$), is preferred under a
BIC-style penalty, and matches the empirical $1\%/99\%$ one-step quantiles ($-1.59\%/{+}1.43\%$
against $-1.52\%/{+}1.42\%$). But it reproduces the excess kurtosis of about $3$ with \emph{many
small} jumps ($350$-$450$ per year of $0.4$-$1.1\%$ in the bivariate fit), not rare large moves;
flash crashes enter through Section~\ref{sec:overshoot} and the crash windows below. Out of sample (fit on the first $60\%$, score on the last $40\%$),
Kou's edge over Merton all but vanishes ($1.13$ against $1.14\times10^{-3}$; GBM
$1.60\times10^{-3}$).""",
r"""\emph{The fitted jumps are tail-fattening, not rare and large.} Fitting GBM, Merton (Gaussian
jumps) and Kou to the ECF of the spread $Z$ over the full history on a common grid, Kou has the
smallest in-sample objective ($0.9\times10^{-6}$ against $5.5\times10^{-6}$ and $5.5\times10^{-4}$)
and is preferred under a BIC-style penalty. But it fattens the tails with \emph{many small} jumps
($284$-$414$ per year of $0.7$-$1.6\%$ in the bivariate fit), not rare large moves; flash crashes
enter through Section~\ref{sec:overshoot}, the crash windows below and Appendix~\ref{sec:crash}. Out
of sample (fit on the first $60\%$, score on the last $40\%$), Kou's edge over Merton all but
vanishes ($2.29$ against $2.44\times10^{-4}$; GBM $10.3\times10^{-4}$).""")
rep(r"""\emph{Penalty weights and crash periods.} Table~\ref{tab:kappa-stress} refits the headline window with""",
    r"""\emph{Penalty weights and crash periods.} Table~\ref{tab:kappa-stress} refits the headline sample with""")
rep(r"""three crash windows. Between $\tfrac14$ and $16$ times the paper's anchor weights every output moves
only in the third decimal; without anchors the fit escapes to about $2{,}200$ small WBTC jumps a year
and overstates the spread volatility. The anchors identify the jump decomposition; their weight does
not matter. The moment penalty matters more: without it the total spread volatility is $0.335$
against a sample $0.274$ and the $5\%$-budget buffer $1.199$ instead of $1.146$; from $\tfrac14$ to
$16$ times its weight the volatility moves from $0.278$ to $0.263$ and the buffer from $1.155$ to
$1.143$.""",
r"""three crash windows. Between $\tfrac14$ and $16$ times the paper's anchor weights every output moves
by at most $0.03$ (total spread volatility $0.384$ to $0.418$, $5\%$-budget buffer $1.231$ to
$1.261$); without anchors the fit escapes to about $1{,}500$ small WBTC jumps a year and overstates
the spread volatility. The anchors identify the jump decomposition; their weight matters little. The
moment penalty matters more: without it the total spread volatility is $0.496$ against a sample
$0.394$ and the $5\%$-budget buffer $1.299$ instead of $1.240$; from $\tfrac14$ to $16$ times its
weight the volatility moves from $0.417$ to $0.376$ and the buffer from $1.257$ to $1.230$.""")
rep_block(r"Headline 2026 & paper & $358/447$", r" & $\kappa_m\times16$ & $357/447$", SN["kappa_headline_rows"])
rep(r"""mid-April to mid-July 2022 and October-December 2022, zero drift; the headline rows use the
benchmark drifts; ``sample'' is the raw spread volatility. A GBM matched to the sample spread
variance selects $H_0=1.168$, $1.347$, $1.265$ and $1.206$ at the $5\%$ budget.""",
r"""mid-April to mid-July 2022 and October-December 2022, zero drift; the full-history rows use the
benchmark drifts; ``sample'' is the raw spread volatility. A GBM matched to the sample spread
variance selects $H_0=1.250$, $1.347$, $1.265$ and $1.206$ at the $5\%$ budget.""")

# ---------------- Appendix C ---------------------------------------------------------------------
rep(r"""\texttt{chainlink\_validation.py}). The headline model's total spread volatility ($0.267$)
is close to the four-hourly sample value ($0.274$) and exceeds the daily realised value over its
window ($0.238$), through noise or short-horizon mean reversion.""",
r"""\texttt{chainlink\_validation.py}). The headline model's total spread volatility ($0.390$)
is close to the four-hourly sample value ($0.394$) and exceeds the daily value over the same history
($0.358$, EWM-de-meaned), through noise or short-horizon mean reversion.""")
rep(r"""\paragraph{Full-history calibrations.} Table~\ref{tab:fullhist} compares the headline fit with the
same pipeline applied to daily bars over the full history and to four-hourly bars from 2024. Both
longer samples give a larger total spread volatility. The daily fit""",
r"""\paragraph{Full-history calibrations.} Table~\ref{tab:fullhist} compares the headline fit
(four-hourly bars over the full history) with the same pipeline applied to daily bars over the same
history, to four-hourly bars from 2024 and to the recent $140$-day window. The recent window has by
far the smallest total spread volatility ($0.267$ against $0.36$-$0.41$). The daily fit""")
rep(r"""(Section~\ref{sec:overshoot-law}). The ECF drift normalizer $\mu_1-\mu_2$ ranges from $-3.67$ to
$+0.67$ across the three;""", r"""(Section~\ref{sec:overshoot-law}). The ECF drift normalizer $\mu_1-\mu_2$ ranges from $-3.96$ to
$+0.67$ across the four;""")
rep_block(r"Headline, 4h, $0.38$ y & $0.173$", r"2024 onward, 4h, $2.8$ y & $0.222$", SN["fullhist_rows"])
rep(r"""\paragraph{Liquidation probabilities, in and out of sample.} The headline window was calm for the
spread: rolling one-month windows in it crossed $-0.07$ only $2\%$ of the time, while from 2024
onward they did so $36\%$ of the time ($47\%$, $23\%$ and $12\%$ for $h_0=0.05$, $0.10$ and
$0.15$). Over 2024 onward, at the carry-only drift, the two long calibrations match these
frequencies to within $30\%$ and the headline one under-predicts at the larger buffers.""",
r"""\paragraph{Liquidation probabilities, in and out of sample.} The recent window was calm for the
spread: rolling one-month windows in it crossed $-0.07$ only $2\%$ of the time, while from 2024
onward they did so $36\%$ of the time ($47\%$, $23\%$ and $12\%$ for $h_0=0.05$, $0.10$ and
$0.15$). Over 2024 onward, at the carry-only drift, the daily and 2024 calibrations match these
frequencies to within $30\%$, the headline one over-predicts them by a factor of $1.3$-$1.5$ at
$h_0\le0.15$ ($0.34$ against $0.23$ at $h_0=0.10$) and the recent-window one under-predicts at the
larger buffers. With its ECF drift normalizer ($-3.96$ per year) in place of a stated drift, the
headline model would predict a crossing almost surely ($0.99$ at $h_0=0.10$), which is why the
normalizer is not used.""")

# ---------------- new Appendix: crash --------------------------------------------------------------
CRASH = r"""% ============================================================
\section{Out-of-Sample Stress Test: the October-December 2026 Crash}\label{sec:crash}
% ============================================================

The headline sample ends on 13 October 2026. Table~\ref{tab:crash} and Figure~\ref{fig:crash} freeze
its benchmark parameters (Table~\ref{tab:num-params}) and the sizing of Table~\ref{tab:rules}, and
replay the books on hourly Aave v3 oracle prices and rates to 3 December 2026 ($1{,}232$ hours, $0.14$
years), which the calibration never saw. Both legs crashed: WBTC fell $45\%$ and WETH $47\%$ in logs.
Under the frozen model a WBTC fall at least this large has probability $0.001$ (its $1\%$ quantile
is $-33\%$) and a WETH fall $0.011$, and WBTC had five four-hourly moves beyond four diffusive standard
deviations against $1.1$ expected ($\P(\ge5)=0.005$; WETH three against $1.2$, $\P=0.11$): the legs'
tails are too thin and their large moves cluster. The spread, which drives the health factor, did
nothing unusual: it ended $+1.2\%$ including carry, its trough was $-0.5\%$, and the model gives a
spread change at least this adverse probability $0.46$. No book was liquidated; the lowest health
factor was $1.14$, for the $20\%$-budget book ($L_0=3.16$), and none of the $22$ overlapping
$30$-day windows liquidated any book, against one-month model probabilities of up to $0.20$. Every
book, the unlevered one included, lost about $39\%$ of its dollar value at its worst, because the
collateral is long BTC: the short leg protects the health factor, not dollar wealth. A refit that
includes the crash moves the Kelly break-even from $-0.0005$ to $+0.0002$ and flips WETH's jump
direction ($p_2$ from $0.999$ to $0.001$), a further sign that the jump decomposition is not
identified. One $51$-day episode with no liquidations cannot validate liquidation probabilities of
$1$-$20\%$; it is a stress test, which the model passed on the spread and failed on the legs.

\begin{table}[ht]
\centering\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lcccc}
\toprule
 & realised & model $\P$(as bad) & model $1\%$ quant. & model median \\
\midrule
""" + SN["crash_rows_market"] + r"""
\midrule
Book & $L_0$ & $H_0$ & model one-month $p_{\mathrm{liq}}$ & min.\ health factor \\
\midrule
""" + "\n".join(" & ".join(r.split(" & ")[:5]) + " \\\\" for r in SN["crash_rows_books"].split(" \\\\\n")).rstrip("\\ \n") + r""" \\
\bottomrule
\end{tabular}
\caption{Frozen full-history model against 13 October to 3 December 2026 (hourly oracle prices and
rates). Top: legs and spread; model probability of an outcome at least as adverse, and quantiles, from $20{,}000$ simulated paths of the
frozen model (four-hour steps); ``moves $>4\sigma$'' counts four-hourly log returns beyond four
diffusive standard deviations ($4\sigma_i\sqrt{\Delta}$). Bottom: books sized on 13 October; none was liquidated, and every book's
maximum dollar drawdown was $0.39$. Script \texttt{jobs/crash\_oos.py}.}
\label{tab:crash}
\end{table}

\begin{figure}[ht]
\centering
\includegraphics[width=\linewidth]{../results/fullhistory_20261204/figures/fig_crash_oos.pdf}
\caption{The October-December 2026 crash, frozen sizing. Left: leg prices and the spread (including
carry), rebased to 13 October. Middle: health factors of three books. Right: dollar wealth per unit of
initial equity. Script \texttt{jobs/crash\_oos.py}.}
\label{fig:crash}
\end{figure}

"""
rep(r"""% ============================================================
\section{Proofs}\label{app:proofs}""", CRASH + r"""% ============================================================
\section{Proofs}\label{app:proofs}""")

TEX.write_text(t)
print("ok")

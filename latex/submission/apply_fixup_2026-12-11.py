r"""Fix-up round (11 Dec 2026): items (a) overshoot >100%, (b) realised 4h break-even, (c) Talbot.

Usage: python apply_fixup_2026-12-11.py MAIN_TEX {fullhistory|fallback}
Evidence: results/fullhistory_20261204/{overshoot_mc_check.json, breakeven_4h_trace.json,
talbot_root_impact.json}, results/overshoot_mc_check_recent_window.json.
"""
import sys
from pathlib import Path

tex, mode = Path(sys.argv[1]), sys.argv[2]
t = tex.read_text()


def rep(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:90])
    t = t.replace(old, new)


if mode == "fullhistory":
    # (c) Talbot
    rep(r"""classifies them by the rank of their real parts rather than by sign. At the headline calibration the
sign split fails at $5$ of the $32$ Talbot nodes for $k=0,1,2$, so there the rank-based
classification is what is used; the resulting survival probability agrees with an exact jump-time
simulation (Section~\ref{sec:mc-benchmark}), and node counts from $M=16$ to $48$ agree to $10^{-8}$.
The split holds at every node used for $k=0,1,2$ under the full-history daily calibration, whose
third and fourth roots stay at least $11$ from the imaginary axis, and fails at one node under the
2024 calibration (script \texttt{talbot\_root\_check.py}).""",
r"""classifies them by the rank of their real parts rather than by sign. The rank-ordered roots do not
split three-and-three at every node: at the headline calibration the split fails at $5$ of the $32$
Talbot nodes for $k=0,1,2$ ($1$-$2$ at the recent-window calibration, $1$ at the 2024 one, none at
the daily one), always at the far left of the contour ($\Rea q\le-762$). There the Talbot weight
$e^{qT}$ is below $e^{-63}$: setting the transform to zero at those nodes leaves $p_{\mathrm{surv}}$
and the killed moments unchanged to machine precision (the weighted terms are below
$10^{-30}$), so the classification there does not affect the inversion. Node counts from $M=16$ to
$48$ agree to $10^{-8}$, and the survival probability agrees with an exact jump-time simulation
(Section~\ref{sec:mc-benchmark}) (scripts \texttt{talbot\_root\_check.py},
\texttt{talbot\_root\_impact.py}).""")
    # (a) overshoot
    rep(r"""volatile market. The correction reaches $-53\%$ at $s=10$ and $-106\%$ at $s=20$, where mean
recovery turns negative.""",
r"""volatile market. The correction reaches $-53\%$ at $s=10$ and $-106\%$ at $s=20$. A correction
beyond $-100\%$ is not a numerical failure: $R_\tau$ is signed residual equity, and with $14$-$22\%$
mean jumps (WBTC only down, WETH only up) the overshoot often exceeds $u^\star$, so its mean turns
negative, while the continuous-crossing value, which ignores overshoot, cannot. A simulation that
records the leg values at liquidation agrees ($-0.030\pm0.002$ against the exact $-0.026$) and finds
bad debt on $27\%$ of paths; for a non-recourse borrower, who receives $R_\tau^+$, the correction
cannot fall below $-100\%$. Scales this large lie far outside the fitted jumps and are reported only as stress.""")
    rep(r"""recovery $0.089\to0.464$); under Design~B it falls to $0.064$ ($\to0.039$).""",
        r"""recovery $0.089\to0.464$); under Design~B it falls to $0.064$ ($\to0.039$). A relative correction
below $-100\%$ means the exact mean of the signed residual equity is negative (bad debt). Scripts
\texttt{overshoot\_table.py}, \texttt{overshoot\_mc\_check.py} (simulation check).""")
    # (b) realised break-even
    rep(r"""interval $-0.041$ to $-0.006$), $-0.006$ from the four-hourly returns the headline fit uses, and""",
        r"""interval $-0.041$ to $-0.006$; $-0.006$ for a book rolled every four hours, a different quantity,
sensitive to the sampling interval, Appendix~\ref{sec:full-history}), and""")
    rep(r"""pairs correctly. For WBTC/WETH, $\hat\nu^\star=-0.023$ (daily; $-0.026$ four-hourly), against the
daily full-history model's $-0.019$; the headline model's $-0.0005$ is closer to zero, as is the
model-free value on its own four-hourly sample ($-0.006$).""",
r"""pairs correctly. For WBTC/WETH, $\hat\nu^\star=-0.023$, against the daily full-history model's
$-0.019$; the headline model's $-0.0005$ is closer to zero, as is the same statistic computed from
four-hourly instead of daily returns ($-0.006$).""")
    rep(r"""over the full history from daily returns (20-day block-bootstrap standard error $0.009$; 95\%""",
        r"""over the full history from daily returns (20-day block-bootstrap standard error $0.009$; 95\%""")
    # App C: one sentence documenting the sampling effect
    rep(r"""over the full sample but vary by period ($0.33$ at one month in 2023, $1.56$ in 2025).""",
        r"""over the full sample but vary by period ($0.33$ at one month in 2023, $1.56$ in 2025). The same
sampling effect moves the model-free break-even: from four-hourly returns it is $-0.006$ over the full
history against $-0.023$ from daily ones, with the gap in 2023-2024 ($+0.054$ and $+0.016$ against
$+0.037$ and $+0.003$), when snapshots were sparse; from 2024 onward it is $-0.025$ (script
\texttt{breakeven\_4h\_trace.py}).""")
elif mode == "fallback":
    rep(r"""classifies them by the rank of their real parts rather than by sign. At the headline calibration the
sign split holds at every Talbot node, and node counts from $M=16$ to $48$ agree to $10^{-8}$. It
also holds at every node used for $k=0,1,2$ under the full-history daily and 2024 calibrations, whose
jumps are larger; the third and fourth roots stay at least $11$ from the imaginary axis (script
\texttt{talbot\_root\_check.py}).""",
r"""classifies them by the rank of their real parts rather than by sign. At the headline calibration the
rank-ordered roots do not split three-and-three at $1$ ($k=0,1$) or $2$ ($k=2$) of the $32$ Talbot
nodes, both at the far left of the contour ($\Rea q\le-2274$). There the Talbot weight $e^{qT}$ is
below $e^{-189}$: setting the transform to zero at those nodes leaves $p_{\mathrm{surv}}$ and the
killed moments unchanged to machine precision, so the classification there does not affect the
inversion. Node counts from $M=16$ to $48$ agree to $10^{-8}$. The split holds at every node used for
$k=0,1,2$ under the full-history daily and 2024 calibrations, whose jumps are larger; the third and
fourth roots stay at least $11$ from the imaginary axis (scripts \texttt{talbot\_root\_check.py},
\texttt{talbot\_root\_impact.py}).""")
    rep(r"""pairs correctly. For WBTC/WETH, $\hat\nu^\star=-0.023$ (daily; $-0.026$ four-hourly), against the""",
        r"""pairs correctly. For WBTC/WETH, $\hat\nu^\star=-0.023$ (daily), against the""")
tex.write_text(t)
print("ok", mode)

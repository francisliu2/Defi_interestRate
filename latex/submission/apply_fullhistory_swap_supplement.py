r"""Headline swap, online supplement (S1 common jumps, S2 carry/threshold). Numbers from
results/fullhistory_20261204/{common_jumps.json, logs/common_jumps_tables.log,
merged/regime_calibration.log, logs/threshold_sensitivity.log}; recent-window rows unchanged
from results/ (relabelled)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / "latex/A3_ecosta_supplement.tex"
t = TEX.read_text()


def rep(old, new):
    global t
    n = t.count(old)
    assert n == 1, (n, old[:100])
    t = t.replace(old, new)


rep(r"""$\lambda_c=12$ added to the benchmark, a bridge-corrected""", r"""$\lambda_c=12$ added to the recent-window benchmark, a bridge-corrected""")
OLD_HEAD = r"""\multicolumn{7}{l}{\emph{Headline, 4h}} \\
\quad Sample & - & $0.139$ & $0.158$ & $0.069$ & $-0.022$ & - \\
\quad Paper (moment-matched) & $8.49$ & $0.139$ & $0.157$ & $0.071$ & $-0.018$ & $0.143$ \\
\quad ECF only, independent & $2.02$ & $0.081$ & $0.073$ & $0.112$ & $+0.008$ & $0.246$ \\
\quad ECF only, common jumps & $1.93$ & $0.097$ & $0.087$ & $0.109$ & $+0.010$ & $0.238$ \\
\quad Paper with common jumps & $6.68$ & $0.139$ & $0.156$ & $0.076$ & $-0.016$ & $0.149$ \\
"""
NEW_HEAD = r"""\multicolumn{7}{l}{\emph{Full history, 4h (headline)}} \\
\quad Sample & - & $0.193$ & $0.199$ & $0.141$ & $-0.006$ & - \\
\quad Paper (moment-matched) & $13.04$ & $0.194$ & $0.195$ & $0.152$ & $-0.0005$ & $0.316$ \\
\quad ECF only, independent & $1.96$ & $0.138$ & $0.066$ & $0.247$ & $+0.073$ & $0.425$ \\
\quad ECF only, common jumps & $1.98$ & $0.142$ & $0.099$ & $0.186$ & $+0.043$ & $0.361$ \\
\quad Paper with common jumps & $7.96$ & $0.195$ & $0.195$ & $0.153$ & $+0.0002$ & $0.305$ \\
"""
rep(OLD_HEAD, NEW_HEAD)
rep(r"""\quad Paper with common jumps & $7.19$ & $0.201$ & $0.218$ & $0.165$ & $-0.017$ & $0.319$ \\
\bottomrule""", r"""\quad Paper with common jumps & $7.19$ & $0.201$ & $0.218$ & $0.165$ & $-0.017$ & $0.319$ \\
""" + OLD_HEAD.replace(r"\emph{Headline, 4h}", r"\emph{Recent window, 4h, 2026-03 to 08}") + r"""\bottomrule""")
rep(r"""legs' variances and, by much more, their covariance ($0.073$ against $0.158$ in the headline window,
$0.106$ against $0.216$ over the full history), so it overstates the spread variance by $60$-$80\%$
and turns the Kelly break-even, collateral variance minus covariance plus jump terms, positive
($+0.008$ to $+0.049$) where the realised one is $-0.022$ to $-0.025$.""",
r"""legs' variances and, by much more, their covariance ($0.066$ against $0.199$ in the four-hourly full
history, $0.106$ against $0.216$ in the daily one, $0.073$ against $0.158$ in the recent window), so it
overstates the spread variance by $55$-$80\%$ and turns the Kelly break-even, collateral variance minus
covariance plus jump terms, positive ($+0.008$ to $+0.073$) where the realised one is $-0.006$ to
$-0.025$.""")
rep(r"""\emph{(ii)} Common jumps alone do not repair this: fitted without the penalty they lower the ECF
distance by $0.5$-$5\%$, raise the covariance only slightly and leave the break-even positive
($+0.036$ instead of $+0.049$ over the full history).""",
r"""\emph{(ii)} Common jumps alone do not repair this: fitted without the penalty they change the ECF
distance by $-5\%$ to $+1\%$, raise the covariance only partly and leave the break-even positive
($+0.036$ instead of $+0.049$ in the daily full history, $+0.043$ instead of $+0.073$ in the
four-hourly one).""")
rep(r"""\emph{(iii)} With the penalty the break-even is $-0.016$ to $-0.019$ in every calibration, with or
without common jumps. That agreement""",
r"""\emph{(iii)} With the penalty the break-even is $-0.016$ to $-0.019$ in the daily, 2024 and
recent-window calibrations, with or without common jumps, and within $0.001$ of zero in the
four-hourly full history ($-0.0005$, and $+0.0002$ with common jumps: the only change of sign). That agreement""")
rep(r"""the moment-matched fit by $20$-$37\%$, at the cost of six parameters, with most jump activity
becoming common ($\lambda_c=75$-$255$ per year,""", r"""the moment-matched fit by $20$-$39\%$, at the cost of six parameters, with most jump activity
becoming common ($\lambda_c=75$-$294$ per year,""")
OLD_DEC = r"""Headline, 4h & ECF only & $0.335$ & $+0.004$ & $+0.008$ & $+0.008$ & $+0.016$ \\
 & Paper & $0.267$ & $-0.009$ & $-0.018$ & $-0.018$ & $-0.037$ \\
 & MM, common & $0.276$ & $-0.008$ & $-0.017$ & $-0.016$ & $-0.033$ \\
"""
rep(OLD_DEC, r"""Full history, 4h & ECF only & $0.496$ & $+0.0387$ & $+0.0780$ & $+0.0726$ & $+0.1585$ \\
 & Paper & $0.390$ & $-0.0007$ & $-0.0014$ & $-0.0005$ & $-0.0029$ \\
 & MM, common & $0.391$ & $-0.0001$ & $-0.0003$ & $+0.0002$ & $-0.0005$ \\
""")
OLD_BUD = r"""\multicolumn{7}{l}{Liquidation-budget buffers $H_0$ ($L_0$), headline window, sample drift} \\
 & & $\bar p=0.01$ & $\bar p=0.05$ & $\bar p=0.10$ & $\bar p=0.20$ & \\
 & ECF only & $1.281$ ($2.56$) & $1.199$ ($2.86$) & $1.160$ ($3.05$) & $1.118$ ($3.31$) & \\
 & Paper & $1.198$ ($2.86$) & $1.146$ ($3.13$) & $1.120$ ($3.30$) & $1.091$ ($3.51$) & \\
 & MM, common & $1.205$ ($2.84$) & $1.149$ ($3.11$) & $1.122$ ($3.28$) & $1.092$ ($3.50$) & \\
"""
rep(r"""2024 onward, 4h & ECF only & $0.485$ & $+0.024$ & $+0.049$ & $+0.046$ & $+0.099$ \\
 & Paper & $0.405$ & $-0.010$ & $-0.019$ & $-0.018$ & $-0.039$ \\
 & MM, common & $0.406$ & $-0.009$ & $-0.018$ & $-0.017$ & $-0.036$ \\
""", r"""2024 onward, 4h & ECF only & $0.485$ & $+0.024$ & $+0.049$ & $+0.046$ & $+0.099$ \\
 & Paper & $0.405$ & $-0.010$ & $-0.019$ & $-0.018$ & $-0.039$ \\
 & MM, common & $0.406$ & $-0.009$ & $-0.018$ & $-0.017$ & $-0.036$ \\
""" + OLD_DEC.replace("Headline, 4h", "Recent window, 4h"))
rep(OLD_BUD, r"""\multicolumn{7}{l}{Liquidation-budget buffers $H_0$ ($L_0$), full history (4h), sample drift} \\
 & & $\bar p=0.01$ & $\bar p=0.05$ & $\bar p=0.10$ & $\bar p=0.20$ & \\
 & ECF only & $1.418$ ($2.22$) & $1.299$ ($2.50$) & $1.242$ ($2.69$) & $1.181$ ($2.94$) & \\
 & Paper & $1.341$ ($2.39$) & $1.240$ ($2.70$) & $1.193$ ($2.89$) & $1.142$ ($3.16$) & \\
 & MM, common & $1.318$ ($2.45$) & $1.226$ ($2.75$) & $1.183$ ($2.93$) & $1.136$ ($3.19$) & \\
""" + OLD_BUD.replace("headline window", "recent window"))
rep(r"""Section~\ref{sec:sizing} would move without the penalty. Every break-even would turn positive, by
$1.3$ to $15\%$ per year, so that no objective would lever without a relative-drift view, and the
liquidation-budget rule would allow less leverage, because the spread variance is overstated: at a
$5\%$ budget, $L_0=2.86$ instead of $3.13$. Common jumps move the paper's numbers by at most $0.004$
in the break-evens and $0.02$ in the budget leverage.""",
r"""Section~\ref{sec:sizing} would move without the penalty. Every break-even would turn positive, by
$0.4$ to $16\%$ per year, so that no objective would lever without a relative-drift view, and the
liquidation-budget rule would allow less leverage, because the spread variance is overstated: at a
$5\%$ budget, $L_0=2.50$ instead of $2.70$ (recent window: $2.86$ instead of $3.13$). Common jumps
move the paper's numbers by at most $0.007$ in the break-evens and $0.06$ in the budget leverage.""")

# ---- S2: regime and threshold ---------------------------------------------------------------
rep(r"""For WETH debt the stressed fraction is $19.9\%$ ($q_1=16.3$, $q_2=65.5$ per year; $c_1=-2.1\%$,
$c_2=-4.0\%$). Mean carry
($c=-2.5\%$) lowers survival by $0.58$ points near the barrier (Table~\ref{tab:regime}); the opening
regime adds at most $0.09$ point. Stressed spells of a few days wash out over a month,""",
r"""Over the full history, for WETH debt the stressed fraction is $8.7\%$ ($q_1=42.2$, $q_2=444.5$ per
year; $c_1=-2.7\%$, $c_2=-3.6\%$). Mean carry ($c=-2.8\%$) lowers survival by $0.57$ points near the
barrier (Table~\ref{tab:regime}); the opening regime adds at most $0.01$ point (on the recent window,
with a $19.9\%$ stressed fraction, $0.09$ point). Stressed spells of about a day wash out over a month,""")
rep(r"""$0.10$ & $0.8625$ & $0.8567$ & $0.8568$ & $0.8560$ \\
$0.25$ & $0.9996$ & $0.9996$ & $0.9996$ & $0.9996$ \\""", r"""$0.10$ & $0.6896$ & $0.6839$ & $0.6839$ & $0.6838$ \\
$0.25$ & $0.9757$ & $0.9747$ & $0.9747$ & $0.9747$ \\""")
rep(r"""$1.069$ & $3.70$ & $1.000$ & $0.669$ & $0.321$ & $0.178$ & $0.064$ \\
$1.100$ & $3.44$ & $0.647$ & $0.396$ & $0.162$ & $0.080$ & $0.024$ \\
$1.160$ & $3.05$ & $0.224$ & $0.112$ & $0.033$ & $0.013$ & $0.003$ \\
$1.200$ & $2.86$ & $0.092$ & $0.040$ & $0.009$ & $0.003$ & $0.001$ \\""",
r"""$1.069$ & $3.70$ & $1.000$ & $0.735$ & $0.482$ & $0.353$ & $0.212$ \\
$1.100$ & $3.44$ & $0.720$ & $0.541$ & $0.336$ & $0.238$ & $0.136$ \\
$1.160$ & $3.05$ & $0.398$ & $0.279$ & $0.157$ & $0.104$ & $0.054$ \\
$1.200$ & $2.86$ & $0.254$ & $0.170$ & $0.090$ & $0.057$ & $0.028$ \\""")
rep(r"""At $H_0=1.16$ a three-point cut more than triples the one-month liquidation probability, from
$0.033$ to $0.112$""", r"""At $H_0=1.16$ a three-point cut nearly doubles the one-month liquidation probability, from
$0.157$ to $0.279$""")
TEX.write_text(t)
print("ok")

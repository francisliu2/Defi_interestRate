"""LaTeX rows for the full-history headline (EcoSta manuscript, Dec 2026 headline swap).

Reads only stored results: results/fullhistory_<TAG>/ (new headline = full Aave v3 history,
four-hourly) and results/ (the recent 140-day window, kept as a robustness row), and writes
results/fullhistory_<TAG>/swap_tex_snippets.json: one LaTeX snippet per table body, so every
number in the swapped tables traces to a json file.

Usage: python jobs/fullhistory_tables.py [TAG]
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "20261204"
NEW = ROOT / f"results/fullhistory_{TAG}"
OLD = ROOT / "results"
J = lambda base, rel: json.load(open(base / rel))  # noqa: E731


def m(x, d=3, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return f"${s}$"


def sci(x):
    if x <= 0:
        return "$0$"
    e = math.floor(math.log10(x))
    c = round(x / 10 ** e)
    if c == 10:
        c, e = 1, e + 1
    return f"${c}\\times10^{{{e}}}$"


def plim(p):
    return "$<10^{-4}$" if p < 1e-4 else m(p, 4 if p < 0.01 else 3)


out = {}

# ---- Table 1: benchmark parameters -------------------------------------------------------
bench = J(NEW, "params_WBTC_WETH_benchmark.json")
P, meta, sm = bench["params"], bench["meta"], bench["second_moment_penalty"]
jbar1 = P["p1"] * P["eta1_pos"] - (1 - P["p1"]) * P["eta1_neg"]
jbar2 = P["p2"] * P["eta2_pos"] - (1 - P["p2"]) * P["eta2_neg"]
raw = meta["empirical_first_moments"]["raw_log_mean_annualized"]
ip = meta["initial_prices"]
out["num_params"] = "\n".join([
    f"Benchmark drift $\\mu_i$ (sample, incl.\\ carry) & {m(P['mu1'], sign=True)} & {m(P['mu2'], sign=True)} \\\\",
    f"Log-price drift $\\mu_i^X$ & {m(P['muX1'], sign=True)} & {m(P['muX2'], sign=True)} \\\\",
    f"Model log-return drift $\\E[\\diff X_i]/\\diff t$ & {m(P['muX1'] + P['lam1'] * jbar1, sign=True)} & {m(P['muX2'] + P['lam2'] * jbar2, sign=True)} \\\\",
    f"Realised (raw) log drift, price only & {m(raw['WBTC'], sign=True)} & {m(raw['WETH'], sign=True)} \\\\",
    f"Diffusion volatility $\\sigma_i$ & {m(P['sigma1'])} & {m(P['sigma2'])} \\\\",
    f"Jump intensity $\\lambda_i$ & {m(P['lam1'], 2)} & {m(P['lam2'], 2)} \\\\",
    f"Upward-jump probability $p_i$ & {m(P['p1'])} & {m(P['p2'])} \\\\",
    f"Mean upward / downward jump $\\eta_{{i,+}}$ / $\\eta_{{i,-}}$ & {m(P['eta1_pos'], 5)} / {m(P['eta1_neg'], 5)} & {m(P['eta2_pos'], 5)} / {m(P['eta2_neg'], 5)} \\\\",
    f"Annualised variance, model (sample) & {m(sm['model']['var1'])} ({m(sm['sample']['var1'])}) & {m(sm['model']['var2'])} ({m(sm['sample']['var2'])}) \\\\",
    "Initial price $S_{i,0}$ & $" + f"{ip['WBTC']:,.2f}".replace(",", "{,}") + "$ & $" + f"{ip['WETH']:,.2f}".replace(",", "{,}") + "$ \\\\",
    "\\midrule",
    f"Brownian correlation $\\rho$; covariance, model (sample) & \\multicolumn{{2}}{{c}}{{{m(P['rho'])};\\ \\ {m(sm['model']['cov'])} ({m(sm['sample']['cov'])})}} \\\\",
])
out["num_params_caption_numbers"] = {
    "n_obs": meta["n_obs"], "range": meta["date_range"], "supply_btc_pct": 100 * bench["aave_rates"]["supply_btc"],
    "borrow_eth_pct": 100 * bench["aave_rates"]["borrow_eth"], "lam_jbar1": P["lam1"] * jbar1, "lam_jbar2": P["lam2"] * jbar2}

# ---- Table 4: Laplace vs MC --------------------------------------------------------------
a1 = J(NEW, "merged/a1_results_row.json")
ex = J(NEW, "merged/table_extras.json")["table3_unconditional_wealth"]
rows = []
for r, w in zip(a1, ex):
    assert abs(r["h0"] - w["h0"]) < 1e-12
    rows.append(f"${r['h0']:.2f}$ & ${r['H0']:.2f}$ & ${r['lap']:.4f}$ & ${r['mc']:.4f}$ & ${r['mean']:.4f}$ & "
                f"${r['var']:.4f}$ & ${r['skew']:.4f}$ & ${r['kurt']:.4f}$  & ${w['mean_wealth']:.4f}$ & ${w['var_wealth']:.4f}$ \\\\")
out["results_rows"] = "\n".join(rows)
out["results_maxdiff"] = {k: max(abs(r[k] - r["mc_" + k]) for r in a1) for k in ("mean", "var", "skew", "kurt")}
out["results_times"] = [min(r["t_lap"] for r in a1), max(r["t_lap"] for r in a1),
                        min(r["t_mc"] for r in a1), max(r["t_mc"] for r in a1)]

# ---- Table 5: MC convergence -------------------------------------------------------------
mc = J(NEW, "merged/mc_convergence.json")
br = {c["n_steps"]: c for c in mc["convergence"] if c["bridge"]}
nv = {c["n_steps"]: c for c in mc["convergence"] if not c["bridge"]}
rows = []
for n in sorted(br):
    z = br[n]["z_vs_lap"]
    rows.append(f"${n:,}$".replace(",", "{,}") + f"   & ${br[n]['p_surv']:.4f}\\ (z{{=}}{'{+}' if z >= 0 else '{-}'}{abs(z):.2f})$ & "
                f"${nv[n]['p_surv']:.4f}$ & ${nv[n]['p_surv'] - mc['laplace_p_surv']:+.4f}$ \\\\")
out["mcconv_rows"] = "\n".join(rows)
out["mcconv_laplace"] = mc["laplace_p_surv"]

# ---- Table 3: overshoot ------------------------------------------------------------------
ov = J(NEW, "merged/revision_moderate.json")["overshoot_two_designs"]
cr = {r["s"]: r for r in J(NEW, "merged/table_extras.json")["table5_conditional_recovery"]}
pct = lambda x: f"${100 * x:.0f}\\%$" if abs(x) >= 0.01 else f"${100 * x:.1f}\\%$"  # noqa: E731
rows = []
for r in ov:
    s = r["s"]
    lab = "$1\\times$ (fitted)" if s == 1 else f"${s:.0f}\\times$"
    rows.append(f"{lab} & ${r['A_Rex']:.3f}$ & ${cr[s]['A_cond_recovery']:.3f}$ & {pct(r['A_rel'])} & "
                f"${r['B_Rex']:.3f}$ & ${cr[s]['B_cond_recovery']:.3f}$ & {pct(r['B_rel'])} \\\\")
out["overshoot_rows"] = "\n".join(rows)

# ---- Table 6: decision rules -------------------------------------------------------------
dr = J(NEW, "decision_rules.json")
sel = {r["rule"]: r for r in J(NEW, "merged/table_extras.json")["table6_selections"]}
rows = []
for i, r in enumerate(dr["liquidation_budget"]):
    lab = "Liquidation budget \\eqref{eq:rule-constrained}" if i == 0 else ""
    rows.append(f"{lab} & $\\bar p={r['p_bar']:.2f}$ & ${r['H0']:.3f}$ & ${r['L0']:.2f}$ & ${r['p_liq']:.3f}$ \\\\")
rows.append("\\midrule")
for key, lab1, lab2 in [("alpha=0.5", "Mean-variance on $W_T$", "$\\alpha=0.5$"), ("alpha=1.0", "", "$\\alpha=1$"),
                        ("alpha=2.0", "", "$\\alpha=2$"), ("kelly", "Kelly, $\\E[\\log W_T]$", "full"),
                        ("half_kelly", "", "half"), ("quarter_kelly", "", "quarter")]:
    r = sel[key]
    rows.append(f"{lab1} & {lab2} & ${r['H0']:.3f}$ & ${r['L0']:.2f}$ & {plim(r['p_liq'])} \\\\")
be = J(NEW, "breakeven_drift.json")
carry = be["drift_estimates"]["headline_4h"]["carry"]
nus = be["calibrations"]["headline_4h"]["nu_star"]
assert all(carry < v for v in nus.values()), "a rule would lever at the carry-only drift"
rows.append("\\midrule")
rows.append("Any of the last six, no relative-drift view & - & $\\infty$ & $1$ & $0$ \\\\")
out["rules_rows"] = "\n".join(rows)
out["rules_check"] = {"carry": carry, "nu_star": nus}

# ---- Table 7: break-even drift views ------------------------------------------------------
beo = J(OLD, "breakeven_drift.json")
hz = J(NEW, "horizon_analysis.json")["calibrations"]
hzo = J(OLD, "horizon_analysis.json")["calibrations"]


def be_row(label, sz, ns):
    return (f"{label} & ${sz:.3f}$ & ${ns['0.5']:+.4f}$ & ${ns['1.0']:+.4f}$ & ${ns['kelly']:+.4f}$ & "
            f"${ns['2.0']:+.4f}$ \\\\")


out["thresholds_rows"] = "\n".join([
    be_row("Full history, 4h ($3.7$ y; headline)", hz["headline_4h"]["sigma_Z_total"], be["calibrations"]["headline_4h"]["nu_star"]),
    be_row("Full history, daily ($3.7$ y)", hz["daily_full"]["sigma_Z_total"], be["calibrations"]["daily_full"]["nu_star"]),
    be_row("2024 onward, 4h ($2.8$ y)", hz["4h_2024"]["sigma_Z_total"], be["calibrations"]["4h_2024"]["nu_star"]),
    be_row("Recent window, 4h, 2026-03 to 08 ($0.38$ y)", hzo["headline_4h"]["sigma_Z_total"], beo["calibrations"]["headline_4h"]["nu_star"]),
])

# ---- Table 11: calibrations ----------------------------------------------------------------


def fh_row(label, c):
    return (f"{label} & ${c['sigma_Z']:.3f}$ & ${c['sigma_Z_total']:.3f}$ & ${c['rho']:.3f}$ & ${c['lam1']:.0f}$ & "
            f"${c['lam2']:.0f}$ & ${c['eta2_pos']:.3f}$ & ${c['nu_ecf']:+.2f}$ \\\\")


out["fullhist_rows"] = "\n".join([
    fh_row("Full history, 4h, $3.7$ y (headline)", hz["headline_4h"]),
    fh_row("Full history, daily, $3.7$ y", hz["daily_full"]),
    fh_row("2024 onward, 4h, $2.8$ y", hz["4h_2024"]),
    fh_row("Recent window, 4h, $0.38$ y", hzo["headline_4h"]),
])

# ---- Table 10: penalty sensitivity, headline rows -----------------------------------------
ks = J(NEW, "kappa_stress.json")["rows"]
order = [("paper", 1.0, 1.0), ("anchors $\\times0$", 0.0, 1.0), ("anchors $\\times\\frac14$", 0.25, 1.0),
         ("anchors $\\times16$", 16.0, 1.0), ("$\\kappa_m\\times0$", 1.0, 0.0),
         ("$\\kappa_m\\times\\frac14$", 1.0, 0.25), ("$\\kappa_m\\times16$", 1.0, 16.0)]
rows = []
for i, (lab, km, mm) in enumerate(order):
    r = next(x for x in ks if x["label"] == "headline" and x["kappa_multiplier"] == km and x["moment_multiplier"] == mm)
    sz = f"${r['sigma_Z_total']:.3f}$" + (f" (${r['sample_spread_vol']:.3f}$)" if i == 0 else "")
    rows.append(f"{'Full history' if i == 0 else ''} & {lab} & ${r['params']['lam1']:.0f}/{r['params']['lam2']:.0f}$ & {sz} & "
                f"${r['budget']['0.05']['H0']:.3f}$ & ${r['budget_gbm']['0.05']['H0']:.3f}$ & ${r['kelly']['jump_part']:.3f}$ & "
                f"${100 * r['recovery_116']['overshoot_correction']:.1f}\\%$ & {sci(r['bad_debt_116'])} \\\\")
out["kappa_headline_rows"] = "\n".join(rows)
out["kappa_gbm_sample_5pct"] = next(x for x in ks if x["label"] == "headline" and x["kappa_multiplier"] == 1.0
                                    and x["moment_multiplier"] == 1.0)["budget_gbm_sample"]["0.05"]["H0"]

# ---- Crash appendix table -------------------------------------------------------------------
cx = J(NEW, "crash_oos.json")
t, lm = cx["tails"], cx["large_moves"]
lab = {"WBTC_logret": "WBTC log return", "WETH_logret": "WETH log return", "WBTC_min": "WBTC trough (log)",
       "WETH_min": "WETH trough (log)", "spread_logret": "Spread log change, incl.\\ carry",
       "spread_min": "Spread trough (log)"}
rows = [f"{lab[k]} & ${t[k]['realised']:+.3f}$ & ${t[k]['model_P_at_most']:.3f}$ & ${t[k]['model_q01']:+.3f}$ & ${t[k]['model_q50']:+.3f}$ \\\\"
        for k in ["WBTC_logret", "WETH_logret", "WBTC_min", "WETH_min", "spread_logret", "spread_min"]]
for leg in ("WBTC", "WETH"):
    r = lm[leg]
    rows.append(f"{leg} 4h moves $>4\\sigma$ (count) & ${r['oos_count']}$ & ${r['model_P_count_at_least_oos']:.3f}$ & "
                f"\\multicolumn{{2}}{{c}}{{expected ${r['model_expected_count_oos']:.1f}$}} \\\\")
out["crash_rows_market"] = "\n".join(rows)
bk, roll = cx["books"], cx["rolling_30d"]
rows = []
for key, name in [("p_liq<=0.01", "Budget $\\bar p=0.01$"), ("p_liq<=0.05", "Budget $\\bar p=0.05$"),
                  ("p_liq<=0.10", "Budget $\\bar p=0.10$"), ("p_liq<=0.20", "Budget $\\bar p=0.20$"),
                  ("kelly @ sample drift", "Kelly ($=$ MV $\\alpha=1$)"), ("fixed L0=1.0", "Unlevered")]:
    b = bk[key]
    pl = cx["frozen_model"]["p_liq_one_month"].get(key, 0.0)
    rows.append(f"{name} & ${b['L0']:.2f}$ & " + (f"${b['H0']:.3f}$" if b["H0"] else "-") + f" & {(plim(pl) if pl < 0.009 else m(pl)) if pl > 0 else '$0$'} & "
                + (f"${b['min_HF']:.3f}$" if b["min_HF"] else "-") + f" & ${b['max_drawdown_end']:.2f}$ & "
                + ("yes" if b["liquidated"] else "no") + " \\\\")
out["crash_rows_books"] = "\n".join(rows)
out["crash_rolling"] = {k: v for k, v in roll.items()}

# ---- prose numbers not in any table ------------------------------------------------------------
d = be["drift_estimates"]["headline_4h"]
ar = bench["aave_rates"]
out["prose"] = {
    "nu_reversed_book": -d["nu_price"] + ar["supply_eth"] - ar["borrow_btc"],
    "nu_price": d["nu_price"], "carry": d["carry"], "nu": d["nu"], "se_nw": d["se_nw"],
    "ecf_normalizer_diff": hz["headline_4h"]["nu_ecf"],
    "sample_spread_vol_4h": next(x for x in ks if x["label"] == "headline" and x["kappa_multiplier"] == 1.0
                                 and x["moment_multiplier"] == 1.0)["sample_spread_vol"],
    "daily_sample_spread_vol": math.sqrt(J(NEW, "common_jumps.json")["calibrations"]["daily_full"]["sample"]["var_spread"]),
    "realised_breakeven_4h_full": J(NEW, "common_jumps.json")["calibrations"]["headline_4h"]["realised_breakeven"],
}

json.dump(out, open(NEW / "swap_tex_snippets.json", "w"), indent=1)
for k, v in out.items():
    print(f"=== {k}\n{v if isinstance(v, str) else json.dumps(v)}")

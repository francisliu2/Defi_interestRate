"""Old (140-day headline window) vs new (full 3.7-year history) for every headline number.

Reads the stored results (results/, 140-day headline) and the full-history re-run
(results/fullhistory_<tag>/, falling back to results/ for files the re-run does not change)
and writes results/fullhistory_<tag>/diff_headline_numbers.csv with one row per number:
where it appears, old, new, and flags for a sign change or a change of conclusion.

Usage: python jobs/fullhistory_diff.py [TAG]
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = sys.argv[1] if len(sys.argv) > 1 else "20261204"
OLD = ROOT / "results"
NEW = ROOT / f"results/fullhistory_{TAG}"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))


def load(base, rel):
    p = base / rel
    if not p.exists() and base == NEW:
        p = OLD / rel
    return json.load(open(p))


def moments(params):
    p = params
    j1 = p["lam1"] * (p["p1"] * 2 * p["eta1_pos"] ** 2 + (1 - p["p1"]) * 2 * p["eta1_neg"] ** 2)
    j2 = p["lam2"] * (p["p2"] * 2 * p["eta2_pos"] ** 2 + (1 - p["p2"]) * 2 * p["eta2_neg"] ** 2)
    v1, v2 = p["sigma1"] ** 2 + j1, p["sigma2"] ** 2 + j2
    cov = p["rho"] * p["sigma1"] * p["sigma2"]
    vz = v1 + v2 - 2 * cov
    return {"var1": v1, "var2": v2, "cov": cov, "var_spread": vz, "jump_share_1": j1 / v1,
            "jump_share_2": j2 / v2, "jump_share_spread": (j1 + j2) / vz,
            "mean_jump_1": p["p1"] * p["eta1_pos"] + (1 - p["p1"]) * p["eta1_neg"],
            "mean_jump_2": p["p2"] * p["eta2_pos"] + (1 - p["p2"]) * p["eta2_neg"]}


def p_liq_at(base, H):
    from crash_oos import load_params, p_liq
    p, _, c = load_params(base / "params_WBTC_WETH_benchmark.json" if (base / "params_WBTC_WETH_benchmark.json").exists()
                          else OLD / "params_WBTC_WETH_benchmark.json")
    return p_liq(p, H, c["b"])


def items(base):
    bench = load(base, "params_WBTC_WETH_benchmark.json")
    head = load(base, "params_WBTC_WETH_headline.json")
    bp = bench["params"]
    m = moments(bp)
    be = load(base, "breakeven_drift.json")
    hb = be["calibrations"]["headline_4h"]
    dr = load(base, "decision_rules.json")
    a1 = load(base, "merged/a1_results_row.json")
    mc = load(base, "merged/mc_convergence.json")
    hz = load(base, "horizon_analysis.json")
    cj = load(base, "common_jumps.json")["calibrations"]["headline_4h"]
    ex = load(base, "merged/table_extras.json") if (base / "merged/table_extras.json").exists() or (OLD / "merged/table_extras.json").exists() else {}
    rb = load(base, "rebalancing_policies.json")["calibrations"]["headline"]
    pl = load(base, "partial_liquidation_gap.json")["rows"]
    ov = load(base, "merged/revision_moderate.json")["overshoot_two_designs"][0]
    try:
        bs = load(base, "bootstrap_se.json")
        bs_spread = (bs["spread"]["point"], bs["spread"]["se"])
    except Exception:  # noqa: BLE001
        bs_spread = (float("nan"), float("nan"))
    d = be["drift_estimates"]["headline_4h"]
    rows = [
        ("§3.2", "number of 4h returns", head["meta"]["n_obs"]),
        ("§3.2", "sample window", " to ".join(head["meta"]["date_range"])),
        ("§3.2 / Tab 1", "jump intensity lambda1 (WBTC) /yr", bp["lam1"]),
        ("§3.2 / Tab 1", "jump intensity lambda2 (WETH) /yr", bp["lam2"]),
        ("Tab 1", "upward-jump prob p1 / p2", f"{bp['p1']:.3f} / {bp['p2']:.3f}"),
        ("§3.2", "mean jump size WBTC (%)", 100 * m["mean_jump_1"]),
        ("§3.2", "mean jump size WETH (%)", 100 * m["mean_jump_2"]),
        ("§3.2", "jump share of WBTC variance", m["jump_share_1"]),
        ("§3.2", "jump share of WETH variance", m["jump_share_2"]),
        ("§3.2", "jump share of spread variance", m["jump_share_spread"]),
        ("Tab 1", "sigma1 / sigma2", f"{bp['sigma1']:.3f} / {bp['sigma2']:.3f}"),
        ("Tab 1", "rho", bp["rho"]),
        ("Tab 1", "annualised variance WBTC (model)", m["var1"]),
        ("Tab 1", "annualised variance WETH (model)", m["var2"]),
        ("App D / deck", "spread variance (model)", m["var_spread"]),
        ("§3.2 / Tab 1", "benchmark drift mu1 (incl. carry)", bp["mu1"]),
        ("§3.2 / Tab 1", "benchmark drift mu2 (incl. carry)", bp["mu2"]),
        ("§3.2 / deck", "sample spread drift nu", d["nu"]),
        ("§3.2", "  of which price growth", d["nu_price"]),
        ("§3.2", "  of which net carry", d["carry"]),
        ("§8.2", "Newey-West s.e. of nu (window)", d["se_nw"]),
        ("§3.2", "ECF drift normalizer difference", bs_spread[0]),
        ("§3.2", "  its bootstrap s.e.", bs_spread[1]),
        ("Tab 1", "initial prices S10 / S20", f"{head['meta']['initial_prices']['WBTC']:.0f} / {head['meta']['initial_prices']['WETH']:.2f}"),
        ("Tab 7 / deck", "Kelly break-even nu* (closed form)", hb["kelly_closed_form"]["nu_star"]),
        ("Tab 7", "  diffusion part", hb["kelly_closed_form"]["diffusion_part"]),
        ("Tab 7", "  jump part", hb["kelly_closed_form"]["jump_part"]),
        ("Tab 7 / deck", "mean-variance nu* (alpha=1)", hb["nu_star"]["1.0"]),
        ("Tab 7", "mean-variance nu* (alpha=2)", hb["nu_star"]["2.0"]),
        ("§8.2 / deck", "nu_hat - nu*_Kelly (margin)", d["nu"] - hb["kelly_closed_form"]["nu_star"]),
        ("Tab 6", "Kelly L0 at sample drift", hb["optimal_leverage_at_nu_hat"]["kelly"]),
        ("Tab 6", "MV alpha=2 L0 at sample drift", hb["optimal_leverage_at_nu_hat"]["2.0"]),
        ("Tab 7 / deck", "P(leverage pays), Kelly", hb["P_leverage_pays"]["kelly"]),
        ("Tab 7 / deck", "Bayes-Kelly leverage", hb["bayes_kelly_leverage"]),
    ]
    for r in dr["liquidation_budget"]:
        rows.append(("Tab 6 / deck", f"budget p_liq<={r['p_bar']:.2f}: H0 / L0", f"{r['H0']:.3f} / {r['L0']:.2f}"))
    rows += [
        ("deck ex. / §7", "p_liq one month at H0=1.16 (benchmark)", p_liq_at(base, 1.16)),
        ("Tab 4", "p_surv Laplace at h0=0.07", a1[0]["lap"]),
        ("Tab 4", "p_surv MC at h0=0.07", a1[0]["mc"]),
        ("Tab 4", "p_surv Laplace at h0=0.10", a1[1]["lap"]),
        ("Tab 4 / deck", "Laplace time (ms)", mc["laplace_ms"]),
        ("Tab 5", "naive MC bias at 125 steps",
         next((r["p_surv"] - mc["laplace_p_surv"] for r in mc["convergence"] if r["n_steps"] == 125 and not r["bridge"]), float("nan"))),
        ("Tab 3", "overshoot correction at s=1", ov["A_rel"]),
        ("Tab 3", "p_liq at s=1 (Tab 3 buffer)", ov["A_p_liq"]),
        ("§6 / deck", "bad-debt prob at H0=1.16 (fitted-drift fit)", hz["tail_risk"]["headline_4h"]["1.16"]["p_bad_debt"]),
        ("App C", "one-month crossing p at h0=0.10, fitted drift", hz["crossing"]["models"]["headline_4h"]["fitted_drift"]["0.1"]),
        ("App C", "one-month crossing p at h0=0.10, carry-only drift", hz["crossing"]["models"]["headline_4h"]["carry_only_drift"]["0.1"]),
        ("App C", "  empirical crossing freq at h0=0.10 (2024+)", hz["crossing"]["empirical_2024on_4h"]["0.1"]),
        ("Rem 1", "Aave minus full close-out E[W], p_liq<=0.20", pl["p_bar=0.20"]["aave_minus_model_mean"]),
        ("App D / deck", "ECF-only fit: cov ratio model/sample",
         cj["models"]["ecf_independent"]["moments"]["cov"] / cj["sample"]["cov"]),
        ("App D / deck", "ECF-only fit: break-even nu*", cj["models"]["ecf_independent"]["kelly_breakeven"]),
        ("App D", "common-jump moment fit: break-even nu*", cj["models"]["moments_common"]["kelly_breakeven"]),
        ("App D / deck", "realised (model-free) break-even on window", cj["realised_breakeven"]),
        ("§8.3", "rebalanced Kelly nu*", rb.get("nu_star_kelly")),
        ("§8.3", "growth-optimal L at sample drift", rb.get("growth_optimal_L") if not isinstance(rb.get("growth_optimal_L"), dict)
         else json.dumps({k: round(v, 2) for k, v in rb["growth_optimal_L"].items()})),
    ]
    if ex:
        rows.append(("Tab 4", "E[W_T] unconditional at h0=0.07", ex["table3_unconditional_wealth"][0]["mean_wealth"]))
        k = next(r for r in ex["table6_selections"] if r["rule"] == "kelly")
        rows.append(("Tab 6", "Kelly selection: H0 / p_liq", f"{k['H0']:.3f} / {k['p_liq']:.2g}"))
    return rows


def fmt(x):
    if isinstance(x, float):
        if not math.isfinite(x):
            return "n/a"
        return f"{x:.3g}" if abs(x) < 1e-3 or abs(x) >= 1e4 else f"{x:.4f}"
    return str(x)


def main():
    old, new = items(OLD), items(NEW)
    out = NEW / "diff_headline_numbers.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["where", "quantity", "old_140d", "new_full", "sign_change"])
        for (wh, q, o), (_, _, n) in zip(old, new):
            sc = isinstance(o, float) and isinstance(n, float) and math.isfinite(o) and math.isfinite(n) \
                and o * n < 0 and max(abs(o), abs(n)) > 1e-6
            w.writerow([wh, q, fmt(o), fmt(n), "SIGN" if sc else ""])
            print(f"{wh:14s} {q:48s} {fmt(o):>22s} {fmt(n):>22s} {'SIGN' if sc else ''}")
    print("->", out)


if __name__ == "__main__":
    main()

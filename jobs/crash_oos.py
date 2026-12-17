"""Crash appendix: a pure out-of-sample test of the frozen full-history model, 2026-10-13 -> latest.

Everything is frozen at the end of the full-history sample (2026-10-13 08:00 UTC): the benchmark
parameters (``results/fullhistory_<tag>/params_WBTC_WETH_benchmark.json``: penalised-ECF shape
parameters plus the full sample's drifts) and the sizing (``decision_rules.json`` of the same
run: liquidation-budget rules and the mean-variance / Kelly leverage at the sample drift).  The
books are then replayed on hourly Aave v3 oracle prices and rates fetched on 3 Dec 2026
(``data/AAVE_full_20261203``), which the calibration never saw.

For each book (long WBTC collateral, short WETH debt, unit initial equity, initial health factor
H0 = b L0 / (L0 - 1)):

* the hourly health-factor path H_t = H0 exp(Z_t), Z_t = [log S1_t/S1_0 + carry1] - [log S2_t/S2_0
  + carry2] (supply rate accrued on the collateral, variable borrow rate on the debt), the first
  hour with H_t < 1 (absorbing liquidation, as in the paper), the wealth path and its maximum
  drawdown, at one month (the paper's horizon) and to the end of the data;
* overlapping 30-day windows started daily: realised liquidation frequency against the frozen
  model's one-month p_liq;
* model tail checks by simulation of the frozen model (4-hour steps, 20,000 paths): the model
  probability of a leg / spread / book outcome at least as bad as the realised one, and the
  count of large 4-hour moves ("jumps", |r - mean| > 4 sigma_i sqrt(dt)) against the model's
  expected count.  The calibrated intensities (hundreds of small jumps a year) are reported next
  to these counts, but small jumps are not identifiable from 4-hour bars.

Optionally (``--refit PARAMS_JSON``) the same summary is reported for a re-fit that includes the
crash (a secondary row; the frozen fit is the test).

Usage: python jobs/crash_oos.py [--fh-dir results/fullhistory_20261204]
           [--data-dir data/AAVE_full_20261203] [--refit results/.../params_refit_to_20261203.json]
Writes <fh-dir>/crash_oos.json and <fh-dir>/figures/fig_crash_oos.pdf.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "jobs"))

from breakeven_drift import kelly_closed_form  # noqa: E402
from optimal_long_short.full_history import hourly_leg  # noqa: E402
from optimal_long_short.laplace.inversion import TalbotInverter  # noqa: E402
from optimal_long_short.model.market_params import MarketParams  # noqa: E402
from optimal_long_short.model.model_params import KouParams  # noqa: E402
from optimal_long_short.model.moments import ConditionalMoments  # noqa: E402
from optimal_long_short.model.strategy import UnitExposureLongShortStrategy  # noqa: E402

KEYS = ["mu1", "sigma1", "lam1", "p1", "eta1_pos", "eta1_neg",
        "mu2", "sigma2", "lam2", "p2", "eta2_pos", "eta2_neg", "rho"]
T = 1.0 / 12.0
HOUR = 1.0 / (365.0 * 24.0)
DT4 = 4.0 * HOUR
N_PATHS = 20_000
SEED = 20261203
JUMP_K = 4.0


def load_params(path):
    blob = json.load(open(path))
    p = KouParams(**{k: blob["params"][k] for k in KEYS})
    c = blob.get("aave_constraint", {})
    return p, blob, c


def p_liq(p, H, b, inv=TalbotInverter(M=32)):
    s = UnitExposureLongShortStrategy(h0=math.log(H), market=MarketParams(b=b, S10=1, S20=1), T=T)
    return 1.0 - ConditionalMoments(params=p, strategy=s, inverter=inv).p_surv()


def realised_paths(data_dir, start):
    a, c = hourly_leg("wbtc", data_dir), hourly_leg("weth", data_dir)
    df = pd.DataFrame({"s1": a["price"].where(a["fresh"]), "s2": c["price"].where(c["fresh"]),
                       "supply1": a["supply_apr"], "borrow2": c["borrow_apr"]}).loc[start:]
    df[["s1", "s2"]] = df[["s1", "s2"]].ffill()
    df = df.dropna()
    x1 = np.log(df.s1 / df.s1.iloc[0]) + (df.supply1.shift(1).fillna(0) * HOUR).cumsum()
    x2 = np.log(df.s2 / df.s2.iloc[0]) + (df.borrow2.shift(1).fillna(0) * HOUR).cumsum()
    return df, x1, x2


def book_path(x1, x2, L0, b):
    """Unit-equity book: L0 of collateral (asset 1), L0 - 1 of debt (asset 2)."""
    if L0 <= 1.0 + 1e-12:
        H0 = np.inf
        hf = pd.Series(np.inf, index=x1.index)
    else:
        H0 = b * L0 / (L0 - 1.0)
        hf = H0 * np.exp(x1 - x2)
    w = L0 * np.exp(x1) - (L0 - 1.0) * np.exp(x2)
    liq = hf < 1.0
    t_liq = hf.index[liq.argmax()] if liq.any() else None
    if t_liq is not None:          # absorbed: wealth frozen at the liquidation hour
        w = w.where(w.index < t_liq, w.loc[t_liq])
    dd = 1.0 - w / w.cummax()
    return H0, hf, w, t_liq, float(dd.max())


def simulate(p, n_steps, rng, n_paths=N_PATHS):
    """Cumulative log paths (n_paths, n_steps + 1) of both legs under the frozen model, 4-hour steps."""
    sq = math.sqrt(DT4)
    z1 = rng.standard_normal((n_paths, n_steps))
    z2 = p.rho * z1 + math.sqrt(max(1 - p.rho**2, 0.0)) * rng.standard_normal((n_paths, n_steps))

    def jumps(lam, pp, ep, en):
        n = rng.poisson(lam * DT4, size=(n_paths, n_steps))
        up = rng.binomial(n, pp)
        return rng.gamma(np.maximum(up, 1e-300), ep) * (up > 0) - \
            rng.gamma(np.maximum(n - up, 1e-300), en) * ((n - up) > 0)

    r1 = p.muX1 * DT4 + p.sigma1 * sq * z1 + jumps(p.lam1, p.p1, p.eta1_pos, p.eta1_neg)
    r2 = p.muX2 * DT4 + p.sigma2 * sq * z2 + jumps(p.lam2, p.p2, p.eta2_pos, p.eta2_neg)
    zero = np.zeros((n_paths, 1))
    return np.hstack([zero, np.cumsum(r1, 1)]), np.hstack([zero, np.cumsum(r2, 1)]), r1, r2


def big_moves(r, sigma, mean):
    return int(np.sum(np.abs(r - mean) > JUMP_K * sigma * math.sqrt(DT4)))


def model_summary(p, b, books):
    out = {"kelly_breakeven": kelly_closed_form(p), "nu_model": p.mu1 - p.mu2,
           "p_liq_one_month": {name: p_liq(p, H, b) for name, (H, _) in books.items() if np.isfinite(H)}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fh-dir", default=str(ROOT / "results/fullhistory_20261204"))
    ap.add_argument("--data-dir", default=str(ROOT / "data/AAVE_full_20261203"))
    ap.add_argument("--start", default="2026-10-13 08:00")
    ap.add_argument("--in-sample-panel", default=str(ROOT / "data/AAVE_full/merged_wbtc_weth_4h_full.parquet"))
    ap.add_argument("--refit", default=None)
    args = ap.parse_args()
    fh = Path(args.fh_dir)
    p, blob, c = load_params(fh / "params_WBTC_WETH_benchmark.json")
    b = c["b"]
    rules = json.load(open(fh / "decision_rules.json"))

    books = {}
    for r in rules["liquidation_budget"]:
        books[f"p_liq<={r['p_bar']:.2f}"] = (r["H0"], r["L0"])
    for k, L in rules["optimal_leverage_at_sample_drift"].items():
        name = "kelly" if k == "kelly" else f"mean-variance a={k}"
        books[f"{name} @ sample drift"] = (b * L / (L - 1) if L > 1 + 1e-9 else np.inf, L)
    for L in (1.0, 1.25, 2.0):
        books[f"fixed L0={L}"] = (b * L / (L - 1) if L > 1 else np.inf, L)
    books["fixed H0=1.16 (paper example)"] = (1.16, 1.16 / (1.16 - b))

    df, x1, x2 = realised_paths(Path(args.data_dir), args.start)
    end = df.index[-1]
    t_month = df.index[0] + pd.Timedelta(days=30)
    out = {"frozen_params_file": str(fh / "params_WBTC_WETH_benchmark.json"), "b": b,
           "window": [str(df.index[0]), str(end)], "n_hours": len(df),
           "legs": {"WBTC_return": float(df.s1.iloc[-1] / df.s1.iloc[0] - 1),
                    "WETH_return": float(df.s2.iloc[-1] / df.s2.iloc[0] - 1),
                    "WBTC_max_drawdown": float((1 - df.s1 / df.s1.cummax()).max()),
                    "WETH_max_drawdown": float((1 - df.s2 / df.s2.cummax()).max()),
                    "spread_logchange_incl_carry": float(x1.iloc[-1] - x2.iloc[-1]),
                    "spread_min_logchange": float((x1 - x2).min())},
           "frozen_model": model_summary(p, b, books), "books": {}}

    paths = {}
    for name, (H0, L0) in books.items():
        H0r, hf, w, t_liq, mdd = book_path(x1, x2, L0, b)
        wm = w.loc[:t_month]
        paths[name] = (hf, w)
        out["books"][name] = {
            "H0": None if not np.isfinite(H0r) else H0r, "L0": L0,
            "liquidated": t_liq is not None, "t_liq": None if t_liq is None else str(t_liq),
            "min_HF": None if not np.isfinite(H0r) else float(hf.min()),
            "t_min_HF": None if not np.isfinite(H0r) else str(hf.idxmin()),
            "W_one_month": float(wm.iloc[-1]), "W_end": float(w.iloc[-1]),
            "max_drawdown_one_month": float((1 - wm / wm.cummax()).max()), "max_drawdown_end": mdd}

    # ---- overlapping 30-day windows started daily: realised liquidation vs model ----------------
    starts = pd.date_range(df.index[0], end - pd.Timedelta(days=30), freq="1D")
    win = {}
    for name, (H0, L0) in books.items():
        if not np.isfinite(H0):
            continue
        hits = []
        for s in starts:
            seg = (x1 - x2).loc[s:s + pd.Timedelta(days=30)]
            hits.append(bool((math.log(H0) + seg - seg.iloc[0] < 0).any()))
        win[name] = {"n_windows": len(starts), "realised_liq_freq": float(np.mean(hits)) if hits else None,
                     "model_p_liq": out["frozen_model"]["p_liq_one_month"][name]}
    out["rolling_30d"] = win

    # ---- model tail checks by simulation (frozen params) ------------------------------------------
    rng = np.random.default_rng(SEED)
    n4 = int(round((end - df.index[0]).total_seconds() / (4 * 3600)))
    X1, X2, R1, R2 = simulate(p, n4, rng)
    real4 = pd.DataFrame({"x1": x1, "x2": x2}).resample("4h").last().dropna()
    rr1, rr2 = np.diff(real4.x1.values), np.diff(real4.x2.values)
    real = {"WBTC_logret": float(x1.iloc[-1]), "WETH_logret": float(x2.iloc[-1]),
            "spread_logret": float(x1.iloc[-1] - x2.iloc[-1]),
            "spread_min": float((x1 - x2).min()),
            "WBTC_min": float(x1.min()), "WETH_min": float(x2.min())}
    sim = {"WBTC_logret": X1[:, -1], "WETH_logret": X2[:, -1], "spread_logret": X1[:, -1] - X2[:, -1],
           "spread_min": (X1 - X2).min(1), "WBTC_min": X1.min(1), "WETH_min": X2.min(1)}
    tails = {}
    for k, v in real.items():
        tails[k] = {"realised": v, "model_P_at_most": float(np.mean(sim[k] <= v)),
                    "model_q01": float(np.quantile(sim[k], 0.01)), "model_q50": float(np.median(sim[k]))}
    for name, (H0, L0) in books.items():
        Wsim = L0 * np.exp(X1) - (L0 - 1) * np.exp(X2)
        if np.isfinite(H0):
            dead = np.maximum.accumulate((math.log(H0) + X1 - X2) < 0, axis=1)
            first = np.where(dead.any(1), dead.argmax(1), Wsim.shape[1] - 1)
            Wsim = np.where(dead, Wsim[np.arange(len(Wsim)), first][:, None], Wsim)
        dd = (1 - Wsim / np.maximum.accumulate(Wsim, axis=1)).max(1)
        rb = out["books"][name]
        rb["model_P_drawdown_at_least"] = float(np.mean(dd >= rb["max_drawdown_end"]))
        rb["model_P_W_end_at_most"] = float(np.mean(Wsim[:, -1] <= rb["W_end"]))
        rb["model_P_liq_by_end"] = float(np.mean(dead.any(1))) if np.isfinite(H0) else 0.0
    out["tails"] = tails

    # ---- large 4-hour moves vs the model ---------------------------------------------------------------
    ins = pd.read_parquet(args.in_sample_panel)
    i1, i2 = np.diff(np.log(ins.close_btc.to_numpy(float))), np.diff(np.log(ins.close_eth.to_numpy(float)))
    ok = np.isfinite(i1) & np.isfinite(i2)
    i1, i2 = i1[ok], i2[ok]
    years_in = len(i1) * DT4
    years_oos = n4 * DT4
    jm = {}
    for leg, rin, rout, R, sig, lam in (("WBTC", i1, rr1, R1, p.sigma1, p.lam1),
                                        ("WETH", i2, rr2, R2, p.sigma2, p.lam2)):
        sim_counts = np.sum(np.abs(R - R.mean()) > JUMP_K * sig * math.sqrt(DT4), axis=1)
        jm[leg] = {"threshold_4h": JUMP_K * sig * math.sqrt(DT4),
                   "in_sample_count": big_moves(rin, sig, rin.mean()), "in_sample_years": years_in,
                   "oos_count": big_moves(rout, sig, rout.mean()), "oos_years": years_oos,
                   "model_expected_count_oos": float(sim_counts.mean()),
                   "model_P_count_at_least_oos": float(np.mean(sim_counts >= big_moves(rout, sig, rout.mean()))),
                   "calibrated_lambda_per_year": lam, "lambda_times_window": lam * years_oos}
    out["large_moves"] = jm

    if args.refit:
        q, qb, qc = load_params(args.refit)
        out["refit_including_crash"] = {"params_file": args.refit,
                                        "params": {k: getattr(q, k) for k in KEYS},
                                        **model_summary(q, b, books)}

    json.dump(out, open(fh / "crash_oos.json", "w"), indent=2, default=float)

    # ---- figure ---------------------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(df.index, df.s1 / df.s1.iloc[0], label="WBTC")
    ax[0].plot(df.index, df.s2 / df.s2.iloc[0], label="WETH")
    ax[0].plot(df.index, np.exp(x1 - x2), label="spread (incl. carry)", color="k")
    ax[0].set_title("Prices since 13 Oct (rebased)"); ax[0].legend(fontsize=7)
    for name in ("p_liq<=0.01", "p_liq<=0.20", "fixed H0=1.16 (paper example)"):
        if name in paths:
            ax[1].plot(paths[name][0].index, paths[name][0].values, label=name)
    ax[1].axhline(1.0, color="r", lw=0.8); ax[1].set_title("Health factor (frozen sizing)"); ax[1].legend(fontsize=7)
    for name in ("fixed L0=1.0", "fixed L0=1.25", "kelly @ sample drift", "p_liq<=0.20"):
        if name in paths:
            ax[2].plot(paths[name][1].index, paths[name][1].values, label=name)
    ax[2].set_title("Wealth (unit initial equity, USD)"); ax[2].legend(fontsize=7)
    for a_ in ax:
        a_.tick_params(axis="x", labelrotation=30, labelsize=7)
    fig.tight_layout()
    (fh / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(fh / "figures/fig_crash_oos.pdf")
    print(json.dumps({k: out[k] for k in ("window", "legs")}, indent=1, default=float))
    for name, r in out["books"].items():
        print(f"{name:32s} L0={r['L0']:.2f} liq={r['liquidated']} minHF={r['min_HF']} "
              f"W1m={r['W_one_month']:.3f} Wend={r['W_end']:.3f} mdd={r['max_drawdown_end']:.3f} "
              f"P_mod(dd>=)={r['model_P_drawdown_at_least']:.3f}")
    print(json.dumps(out["tails"], indent=1)); print(json.dumps(out["large_moves"], indent=1))


if __name__ == "__main__":
    main()

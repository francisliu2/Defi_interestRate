"""Brier decomposition and reliability diagram for the out-of-sample test (referee comment M6).

Murphy's decomposition, Brier = reliability - resolution + uncertainty, with forecasts grouped
into five equal-width bins, for the predictors of Table 12 (results/rolling_backtest.json) and the
ECF-only and common-jump predictors of Appendix D (results/rolling_backtest_common.json). Reliability is
the calibration error (zero for a perfectly calibrated forecast); resolution is how far the
outcome frequency moves across forecast bins (zero for a constant forecast); uncertainty is
f(1 - f) for the realised frequency f, the base-rate Brier score.

Writes results/brier_decomposition.json and latex/fig_reliability.pdf.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
H0S = ("0.05", "0.1", "0.15")
EDGES = np.linspace(0.0, 1.0, 6)


def murphy(pred, obs):
    pred, obs = np.asarray(pred, float), np.asarray(obs, float)
    k = np.clip(np.digitize(pred, EDGES[1:-1]), 0, len(EDGES) - 2)
    f = obs.mean()
    rel = res = 0.0
    bins = []
    for b in range(len(EDGES) - 1):
        m = k == b
        if m.any():
            pb, ob = pred[m].mean(), obs[m].mean()
            rel += m.sum() * (pb - ob) ** 2
            res += m.sum() * (ob - f) ** 2
            bins.append({"n": int(m.sum()), "mean_pred": float(pb), "freq": float(ob)})
    n = len(obs)
    return {"brier": float(np.mean((pred - obs) ** 2)), "reliability": rel / n, "resolution": res / n,
            "uncertainty": float(f * (1 - f)), "bins": bins}


def main():
    ref = json.load(open(ROOT / "results/rolling_backtest.json"))
    com = json.load(open(ROOT / "results/rolling_backtest_common.json"))
    outcomes = ref["outcomes"]
    preds = {}
    for r in ref["rows"]:
        for var in ("pred_fitted", "pred_carry_only"):
            if r["scheme"] == "gbm_30d" and var == "pred_carry_only":
                continue
            preds.setdefault(f"{r['scheme']}/paper/{var}", {})[r["month"]] = r[var]
    for r in com["rows"]:
        for model in ("ecf_independent", "moments_common"):
            for var in ("pred_fitted", "pred_carry_only"):
                preds.setdefault(f"{r['scheme']}/{model}/{var}", {})[r["month"]] = r[model][var]
    out = {}
    for name, by_month in preds.items():
        months = sorted(by_month)
        out[name] = {h: murphy([by_month[m][h] for m in months], [outcomes[m][h] for m in months]) for h in H0S}
    for name, d in out.items():
        print(f"{name:45s} " + "  ".join(f"h0={h}: B {v['brier']:.3f} = REL {v['reliability']:.3f} - RES "
                                          f"{v['resolution']:.3f} + UNC {v['uncertainty']:.3f}" for h, v in d.items()))
    json.dump(out, open(ROOT / "results/brier_decomposition.json", "w"), indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    show = [("daily_12m/paper/pred_carry_only", "Kou, paper fit (moment-matched)", "#1f4e79", "o"),
            ("daily_12m/ecf_independent/pred_carry_only", "Kou, ECF without moment penalty", "#b03a2e", "s"),
            ("gbm_30d/paper/pred_fitted", "GBM, trailing volatility", "#7f7f7f", "^")]
    for ax, h in zip(axes, ("0.05", "0.1")):
        ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--")
        for key, lab, col, mk in show:
            b = out[key][h]["bins"]
            ax.plot([x["mean_pred"] for x in b], [x["freq"] for x in b], marker=mk, color=col, label=lab)
            for x in b:
                ax.annotate(str(x["n"]), (x["mean_pred"], x["freq"]), fontsize=7, color=col,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_title(rf"$h_0={float(h):.2f}$")
        ax.set_xlabel("mean forecast in bin")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("realised frequency")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "latex/fig_reliability.pdf")
    print("SAVED results/brier_decomposition.json, latex/fig_reliability.pdf")


if __name__ == "__main__":
    main()

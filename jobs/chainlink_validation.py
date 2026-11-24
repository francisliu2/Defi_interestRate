"""Validate the TVL-implied prices against the Chainlink feeds Aave liquidates on (referee comment M5).

Inputs: data/chainlink/{sources,feeds}.csv (jobs/fetch_chainlink_history.py) and the hourly reserve
snapshots of data/AAVE_full (prices = TVL / supplied balance, as everywhere in the paper).

The Chainlink price of each asset is rebuilt at every feed update from the source in force at the
time (a proxy, or WBTC/BTC x BTC/USD for the WBTC adapter), and the WBTC/WETH log spread Z is formed
at every update of either asset, which is when the protocol's health factor can change. Reported:

* level agreement of the two spreads at the hourly marks (basis points);
* hourly returns: correlation, volatility ratio and lag-one autocorrelation of each series;
* daily second moments (variances, covariance, spread variance) and the realised Kelly break-even;
* the out-of-sample outcomes of Table 12 (does the spread fall by h0 within 30 days of each month
  start, 2024-01 onward) read from (a) the TVL four-hourly path, as in the paper, (b) Chainlink at
  four-hour marks, (c) Chainlink at every update, i.e. the protocol's own monitoring.

Writes results/chainlink_validation.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from optimal_long_short.full_history import hourly_leg  # noqa: E402

H0S = (0.05, 0.10, 0.15)
START, END = "2023-01-28", "2026-10-13"


def asset_price(asset, sources, feeds):
    """Step series of the asset's oracle price at each update time of its components."""
    src = sources[sources.asset == asset].sort_values("from_time").reset_index(drop=True)
    parts = []
    for i, s in src.iterrows():
        t0 = pd.Timestamp(s.from_time)
        t1 = pd.Timestamp(src.from_time[i + 1]) if i + 1 < len(src) else pd.Timestamp.max.tz_localize(None)
        comps = s.feeds.split("|")
        series = []
        for f in comps:
            x = feeds[feeds.feed == f].set_index("updated_at")["answer"].sort_index()
            series.append(x[~x.index.duplicated(keep="last")])
        idx = series[0].index
        for x in series[1:]:
            idx = idx.union(x.index)
        val = np.ones(len(idx))
        for x in series:
            val *= x.reindex(idx, method="ffill").to_numpy()
        p = pd.Series(val, idx)
        parts.append(p[(p.index >= t0) & (p.index < t1)])
    p = pd.concat(parts).dropna()
    return p[~p.index.duplicated(keep="last")]


def tvl_spread():
    a, b = hourly_leg("wbtc"), hourly_leg("weth")
    ok = a.fresh & b.fresh
    z = np.log(a.price / b.price).where(ok)
    return z.loc[START:END].dropna(), a.price.where(a.fresh), b.price.where(b.fresh)


def moments(r1, r2, per_year):
    return {"var1": float(r1.var() * per_year), "var2": float(r2.var() * per_year),
            "cov": float(np.cov(r1, r2)[0, 1] * per_year), "corr": float(np.corrcoef(r1, r2)[0, 1]),
            "var_spread": float((r1 - r2).var() * per_year)}


def kelly_breakeven(r1, r2, per_year):
    nu = (math.log(np.mean(np.exp(r1))) - math.log(np.mean(np.exp(r2)))) * per_year
    return float(nu + math.log(np.mean(np.exp(r2 - r1))) * per_year)


def crossing(path, h0):
    return bool(path.min() - path.iloc[0] <= -h0) if len(path) > 1 else None


def main():
    sources = pd.read_csv(ROOT / "data/chainlink/sources.csv")
    feeds = pd.read_csv(ROOT / "data/chainlink/feeds.csv", parse_dates=["updated_at"])
    feeds["updated_at"] = feeds["updated_at"].dt.tz_localize(None)
    sources["from_time"] = pd.to_datetime(sources["from_time"])
    p1, p2 = asset_price("WBTC", sources, feeds), asset_price("WETH", sources, feeds)
    idx = p1.index.union(p2.index)
    cl = pd.DataFrame({"p1": p1.reindex(idx, method="ffill"), "p2": p2.reindex(idx, method="ffill")}).dropna()
    zc = np.log(cl.p1 / cl.p2).loc[START:END]
    zt, pt1, pt2 = tvl_spread()
    out = {"sources": sources.astype(str).to_dict("records"),
           "n_updates": {"WBTC": int(len(p1)), "WETH": int(len(p2)), "spread_events": int(len(zc))}}
    gaps = pd.Series(zc.index).diff().dt.total_seconds() / 60
    out["spread_update_gap_minutes"] = {"median": float(gaps.median()), "p90": float(gaps.quantile(0.9)),
                                        "max": float(gaps.max())}

    # level agreement at the hourly marks
    zc_h = zc.reindex(zt.index, method="ffill")
    d = (zt - zc_h).dropna() * 1e4
    out["level_bps"] = {"mean": float(d.mean()), "mean_abs": float(d.abs().mean()),
                        "p99_abs": float(d.abs().quantile(0.99)), "max_abs": float(d.abs().max())}

    # hourly returns on common fresh hours
    rt = zt.diff()
    rc = zc_h.diff()
    both = pd.concat({"tvl": rt, "cl": rc}, axis=1).dropna()
    both = both[(both.index.to_series().diff() == pd.Timedelta(hours=1))]
    out["hourly"] = {"corr": float(both.tvl.corr(both.cl)),
                     "vol_ratio_tvl_over_cl": float(both.tvl.std() / both.cl.std()),
                     "ac1_tvl": float(both.tvl.autocorr(1)), "ac1_cl": float(both.cl.autocorr(1)),
                     "vol_tvl": float(both.tvl.std() * math.sqrt(8760)), "vol_cl": float(both.cl.std() * math.sqrt(8760))}

    # daily second moments and break-even
    day = {}
    for lab, a, b in (("tvl", pt1, pt2), ("chainlink", cl.p1, cl.p2)):
        x = pd.DataFrame({"a": a, "b": b}).loc[START:END].dropna().resample("1D").last().dropna()
        r = np.log(x).diff().dropna()
        day[lab] = {**moments(r.a, r.b, 365), "kelly_breakeven": kelly_breakeven(r.a.values, r.b.values, 365),
                    "n_days": int(len(r))}
    out["daily"] = day

    # out-of-sample outcomes of Table 12
    ref = json.load(open(ROOT / "results/rolling_backtest.json"))
    z4c = zc.resample("4h").last().dropna()
    months, res = ref["months"], {"tvl_4h": {}, "chainlink_4h": {}, "chainlink_updates": {}}
    for m in months:
        a, b = pd.Timestamp(m), pd.Timestamp(m) + pd.Timedelta(days=30)
        for h in H0S:
            res["tvl_4h"].setdefault(str(h), []).append(ref["outcomes"][m][str(h) if h != 0.1 else "0.1"])
            res["chainlink_4h"].setdefault(str(h), []).append(crossing(z4c.loc[a:b], h))
            res["chainlink_updates"].setdefault(str(h), []).append(crossing(zc.loc[a:b], h))
    out["oos_outcomes"] = {k: {h: float(np.mean([x for x in v if x is not None])) for h, v in d_.items()}
                           for k, d_ in res.items()}
    out["oos_disagreements"] = {h: int(sum(a != b for a, b in zip(res["tvl_4h"][h], res["chainlink_updates"][h])))
                                for h in map(str, H0S)}
    json.dump(out, open(ROOT / "results/chainlink_validation.json", "w"), indent=2, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "sources"}, indent=1, default=str))
    print("SAVED results/chainlink_validation.json")


if __name__ == "__main__":
    main()

"""Build a full-history WBTC/WETH 4-hour panel in the format of ``build_merged_4h.py``.

The headline panel (``data/AAVE/merged_wbtc_weth_4h.parquet``) covers the 140-day window
2026-03-17 to 2026-08-04.  This job writes the same columns over the full Aave v3 Ethereum
history in ``data/AAVE_full`` (default 2023-01-28 to 2026-10-13), for the full-history
re-run of every table (stage 1 of the headline swap, 4 Dec 2026).

Staleness is handled as in :func:`optimal_long_short.full_history.pair_panel`: a bar takes
the last *real* (non-forward-filled) hourly price inside it, a bar is fresh only if both
legs had a real snapshot in it, and the close of a non-fresh bar is set to NaN.  Every
return touching a stale bar is therefore non-finite and is dropped by the consumers
(``compute_returns`` in ``jobs/calibrate_btc_eth.py`` and :func:`finite_returns` below),
which reproduces ``pair_panel``'s fresh-to-fresh rule.  In the 140-day window there are no
stale bars, so the masking is a no-op there.

Usage: python jobs/build_full_4h.py [--start ...] [--end ...] [--data-dir ...] [--out PATH]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

LEGS = [("wbtc", "btc", 8), ("weth", "eth", 18)]


def build(start: str, end: str, data_dir: Path, freq: str = "4h") -> pd.DataFrame:
    cols, fresh = {}, []
    for fname, sfx, decimals in LEGS:
        h = pd.read_parquet(data_dir / f"hourly_{fname}.parquet")
        h.index = h.index.tz_convert(None)
        h = h.loc[:end]
        real = h["n_snapshots"] > 0
        bal = h["token_balance"].astype(float) / 10.0**decimals
        price = (h["TVL_USD"] / bal.where(bal > 0)).where(real)
        last_real = price.resample(freq).last()
        fresh.append(last_real.notna())
        cols[f"close_{sfx}"] = last_real.ffill()
        cols[f"supply_apr_{sfx}"] = h["lender_variable_apr"].resample(freq).mean()
        cols[f"variable_borrow_apr_{sfx}"] = h["borrower_variable_apr"].resample(freq).mean()
    order = ["close_btc", "close_eth", "supply_apr_btc", "variable_borrow_apr_btc",
             "supply_apr_eth", "variable_borrow_apr_eth"]
    df = pd.DataFrame(cols)[order]
    df["fresh"] = fresh[0] & fresh[1]
    df = df.loc[start:end].dropna(subset=order)
    df.loc[~df["fresh"], ["close_btc", "close_eth"]] = np.nan
    df["block"] = range(len(df))
    df.index.name = "datetime"
    return df.reset_index()


def finite_returns(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Log returns of both legs with every return touching a stale (NaN) bar dropped."""
    r1 = np.diff(np.log(df["close_btc"].to_numpy(float)))
    r2 = np.diff(np.log(df["close_eth"].to_numpy(float)))
    ok = np.isfinite(r1) & np.isfinite(r2)
    return r1[ok], r2[ok]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--start", default="2023-01-28 00:00:00")
    ap.add_argument("--end", default="2026-10-13 08:00:00")
    ap.add_argument("--data-dir", default=str(ROOT / "data" / "AAVE_full"))
    ap.add_argument("--out", default=str(ROOT / "data" / "AAVE_full" / "merged_wbtc_weth_4h_full.parquet"))
    args = ap.parse_args()
    df = build(args.start, args.end, Path(args.data_dir))
    df.to_parquet(args.out, index=False)
    r1, r2 = finite_returns(df)
    print(f"wrote {args.out}: {len(df)} bars, {int((~df.fresh).sum())} stale, {len(r1)} fresh returns, "
          f"{df.datetime.iloc[0]} -> {df.datetime.iloc[-1]}")

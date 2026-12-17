"""Hourly BTC-USD and ETH-USD candles from Coinbase Exchange for the stress windows (M4(b)).

Public endpoint, no key: https://api.exchange.coinbase.com/products/{pair}/candles
(granularity 3600 s, at most 300 candles per request). Windows: the March 2020 crash, the
May--June 2022 Terra/3AC sell-off and the November 2022 FTX collapse, each with about two
months of surrounding data.

Writes data/cex_stress/{BTC-USD,ETH-USD}_1h.csv (UTC open time, open, high, low, close, volume).
"""
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/cex_stress"
WINDOWS = {"covid_2020": ("2020-02-01", "2020-04-30"),
           "terra_2022": ("2022-04-15", "2022-07-15"),
           "ftx_2022": ("2022-10-01", "2022-12-31")}
URL = "https://api.exchange.coinbase.com/products/{pair}/candles?granularity=3600&start={s}&end={e}"


def fetch(pair, start, end):
    rows, t = [], start
    while t < end:
        u = min(t + timedelta(hours=299), end)
        req = urllib.request.Request(URL.format(pair=pair, s=t.isoformat(), e=u.isoformat()),
                                     headers={"User-Agent": "research-script"})
        for attempt in range(5):
            try:
                rows += json.load(urllib.request.urlopen(req, timeout=30))
                break
            except Exception:  # noqa: BLE001
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"failed {pair} {t}")
        t = u + timedelta(hours=1)
        time.sleep(0.4)
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    return df.drop_duplicates("time").sort_values("time")[["time", "open", "high", "low", "close", "volume"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for pair in ("BTC-USD", "ETH-USD"):
        parts = []
        for name, (s, e) in WINDOWS.items():
            d = fetch(pair, datetime.fromisoformat(s).replace(tzinfo=timezone.utc),
                      datetime.fromisoformat(e).replace(tzinfo=timezone.utc) + timedelta(days=1))
            d["window"] = name
            parts.append(d)
            print(f"{pair} {name}: {len(d)} hours", flush=True)
        pd.concat(parts).to_csv(OUT / f"{pair}_1h.csv", index=False)
    print(f"SAVED {OUT}")


if __name__ == "__main__":
    main()

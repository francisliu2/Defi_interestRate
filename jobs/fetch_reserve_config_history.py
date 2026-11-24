"""Full history of Aave v3 Ethereum collateral parameters from on-chain events.

Every change of a reserve's LTV, liquidation threshold or liquidation bonus emits
``CollateralConfigurationChanged(address indexed asset, uint256 ltv,
uint256 liquidationThreshold, uint256 liquidationBonus)`` from the PoolConfigurator.
The PoolConfigurator is resolved on-chain from the market's PoolAddressesProvider.
(The official subgraph's ``reserveConfigurationHistoryItems`` was found to disagree
with the current on-chain configuration for several reserves, so events are used.)

Archive ``eth_getLogs`` is needed; free public endpoints that serve it are tried in
turn. Bonus is stored as in the protocol (10500 = 5% bonus) and converted.

Writes results/reserve_config_history.csv: block, timestamp (UTC), asset, symbol,
ltv, liquidation_threshold, liquidation_bonus (decimal, e.g. 0.05).
"""
import csv
import datetime as dt
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
PROVIDER = "0x2f39d218133afab8f2b819b1066c7e434ad94e9e"     # Aave v3 Ethereum PoolAddressesProvider
GET_CONFIGURATOR = "0x631adfca"                             # getPoolConfigurator()
TOPIC = "0x637febbda9275aea2e85c0ff690444c8d87eb2e8339bbede9715abcc89cb0995"
START_BLOCK = 16_291_000                                    # Aave v3 Ethereum deployment, Jan 2023
CHUNK = 500_000
RPCS = ["https://gateway.tenderly.co/public/mainnet", "https://rpc.mevblocker.io"]


def rpc(method, params):
    last = None
    for url in RPCS:
        for attempt in range(4):
            try:
                r = requests.post(url, json={"jsonrpc": "2.0", "id": 1, "method": method,
                                             "params": params}, timeout=60).json()
                if "result" in r:
                    return r["result"]
                last = r.get("error")
            except requests.RequestException as e:
                last = str(e)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"{method} failed on all endpoints: {last}")


def symbols():
    """Asset address -> symbol from the stored reserve configurations."""
    out = {}
    for path in (ROOT / "data/AAVE_full/reserve_configs_v3_eth.csv", ROOT / "data/AAVE/reserve_configs_v3_eth.csv"):
        if path.exists():
            for row in csv.DictReader(open(path)):
                out[row["underlyingAsset"].lower()] = row["symbol"]
    return out


def main():
    configurator = "0x" + rpc("eth_call", [{"to": PROVIDER, "data": GET_CONFIGURATOR}, "latest"])[-40:]
    latest = int(rpc("eth_blockNumber", []), 16)
    print(f"PoolConfigurator {configurator}; blocks {START_BLOCK}..{latest}", flush=True)
    logs = []
    for lo in range(START_BLOCK, latest + 1, CHUNK):
        hi = min(lo + CHUNK - 1, latest)
        logs += rpc("eth_getLogs", [{"address": configurator, "topics": [TOPIC],
                                     "fromBlock": hex(lo), "toBlock": hex(hi)}])
    print(f"{len(logs)} CollateralConfigurationChanged events", flush=True)
    stamps, sym = {}, symbols()
    rows = []
    for lg in logs:
        b = int(lg["blockNumber"], 16)
        if b not in stamps:
            stamps[b] = int(rpc("eth_getBlockByNumber", [hex(b), False])["timestamp"], 16)
        asset = "0x" + lg["topics"][1][-40:]
        data = lg["data"][2:]
        ltv, lt, bonus = (int(data[i:i + 64], 16) for i in (0, 64, 128))
        rows.append({"block": b,
                     "timestamp": dt.datetime.fromtimestamp(stamps[b], dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                     "asset": asset, "symbol": sym.get(asset, ""),
                     "ltv": ltv / 1e4, "liquidation_threshold": lt / 1e4,
                     "liquidation_bonus": round(bonus / 1e4 - 1, 6) if bonus else 0.0})
    rows.sort(key=lambda r: (r["block"], r["asset"]))
    out = ROOT / "results/reserve_config_history.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"SAVED {out} ({len(rows)} rows)")


if __name__ == "__main__":
    sys.exit(main())

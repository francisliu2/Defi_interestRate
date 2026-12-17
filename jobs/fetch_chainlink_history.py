"""Chainlink prices that Aave v3 Ethereum liquidates against, for WBTC and WETH (referee comment M5).

The AaveOracle (resolved from the PoolAddressesProvider) maps each asset to a price source; the
history of that mapping is in its ``AssetSourceUpdated(address indexed asset, address indexed source)``
events. A source is either a Chainlink proxy (``phaseId``/``phaseAggregators``) or an adapter that
multiplies an asset-to-peg feed by a peg-to-USD feed (``ASSET_TO_PEG``/``PEG_TO_BASE``, as for
WBTC = WBTC/BTC x BTC/USD). Every underlying aggregator's
``AnswerUpdated(int256 indexed current, uint256 indexed roundId, uint256 updatedAt)`` events are
collected, so each feed is known at its true update times.

Writes data/chainlink/feeds.csv (feed proxy, aggregator, updatedAt UTC, answer, block) and
data/chainlink/sources.csv (asset, source, kind, component feeds, active-from block and time).
"""
import csv
import datetime as dt
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "jobs"))
from fetch_reserve_config_history import PROVIDER, START_BLOCK, rpc  # noqa: E402

OUT = ROOT / "data/chainlink"
ASSETS = {"WBTC": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",
          "WETH": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"}
_SEL = {}


def sel(sig):
    if sig not in _SEL:
        _SEL[sig] = rpc("web3_sha3", ["0x" + sig.encode().hex()])[:10]
    return _SEL[sig]


def topic(sig):
    return rpc("web3_sha3", ["0x" + sig.encode().hex()])


def call(to, data, block="latest"):
    """eth_call that returns None on revert instead of retrying."""
    import requests
    from fetch_reserve_config_history import RPCS
    for url in RPCS:
        try:
            r = requests.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "eth_call",
                                         "params": [{"to": to, "data": data}, block]}, timeout=60).json()
        except requests.RequestException:
            continue
        if "result" in r and r["result"] not in ("0x", None):
            return r["result"]
        if "error" in r and "revert" in str(r["error"]).lower():
            return None
    return None


def addr(word):
    return "0x" + word[-40:]


def get_logs(address, topics, lo, hi):
    """eth_getLogs with adaptive splitting when a range returns too many results."""
    out, stack = [], [(lo, hi)]
    while stack:
        a, b = stack.pop()
        try:
            out += rpc("eth_getLogs", [{"address": address, "topics": topics,
                                         "fromBlock": hex(a), "toBlock": hex(b)}])
        except RuntimeError:
            if b - a < 2_000:
                raise
            m = (a + b) // 2
            stack += [(m + 1, b), (a, m)]
    return out


def proxy_aggregators(proxy):
    n = call(proxy, sel("phaseId()"))
    if n is None:
        return []
    aggs = []
    for i in range(1, int(n, 16) + 1):
        r = call(proxy, sel("phaseAggregators(uint16)") + hex(i)[2:].rjust(64, "0"))
        if r and int(r, 16):
            aggs.append(addr(r))
    return aggs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    latest = int(rpc("eth_blockNumber", []), 16)
    oracle = addr(call(PROVIDER, sel("getPriceOracle()")))
    t_src = topic("AssetSourceUpdated(address,address)")
    t_ans = topic("AnswerUpdated(int256,uint256,uint256)")
    src_logs = get_logs(oracle, [t_src], START_BLOCK - 200_000, latest)
    print(f"oracle {oracle}: {len(src_logs)} AssetSourceUpdated events", flush=True)
    sources, feeds = [], {}
    for name, asset in ASSETS.items():
        ev = sorted((int(lg["blockNumber"], 16), addr(lg["topics"][2])) for lg in src_logs
                    if addr(lg["topics"][1]) == asset)
        if not ev:                                    # source set before the window: take the current one
            ev = [(START_BLOCK, addr(call(oracle, sel("getSourceOfAsset(address)") + asset[2:].rjust(64, "0"))))]
        for blk, src in ev:
            peg = call(src, sel("ASSET_TO_PEG()"))
            if peg:
                comps = [addr(peg), addr(call(src, sel("PEG_TO_BASE()")))]
                kind = "adapter"
            else:
                comps, kind = [src], "proxy"
            ts = int(rpc("eth_getBlockByNumber", [hex(max(blk, 1)), False])["timestamp"], 16)
            sources.append({"asset": name, "source": src, "kind": kind, "feeds": "|".join(comps),
                            "from_block": blk, "from_time": dt.datetime.fromtimestamp(ts, dt.timezone.utc)
                            .strftime("%Y-%m-%d %H:%M:%S")})
            for f in comps:
                feeds.setdefault(f, None)
        print(name, [(s["from_time"], s["kind"], s["feeds"]) for s in sources if s["asset"] == name], flush=True)
    rows = []
    for proxy in feeds:
        aggs = proxy_aggregators(proxy)
        dec = call(proxy, sel("decimals()"))
        dec = int(dec, 16) if dec else 8
        for agg in aggs:
            t0 = time.time()
            logs = get_logs(agg, [t_ans], START_BLOCK - 200_000, latest)
            for lg in logs:
                v = int(lg["topics"][1], 16)
                if v >= 2 ** 255:
                    v -= 2 ** 256
                rows.append({"feed": proxy, "aggregator": agg, "block": int(lg["blockNumber"], 16),
                             "updated_at": dt.datetime.fromtimestamp(int(lg["data"][2:66], 16), dt.timezone.utc)
                             .strftime("%Y-%m-%d %H:%M:%S"), "answer": v / 10 ** dec})
            print(f"  feed {proxy} aggregator {agg}: {len(logs)} updates ({time.time() - t0:.0f}s)", flush=True)
    with open(OUT / "sources.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(sources[0]))
        w.writeheader()
        w.writerows(sources)
    with open(OUT / "feeds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["feed", "aggregator", "block", "updated_at", "answer"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["feed"], r["block"])))
    print(f"SAVED {OUT}/sources.csv, feeds.csv ({len(rows)} updates)")


if __name__ == "__main__":
    main()

"""Free on-chain and stablecoin history, frozen to data/external/ (for the single LLM agent).

CoinMetrics Community API (no key, CC BY-NC): daily BTC metrics since 2009.
    AdrActCnt    active addresses            TxCnt        transactions
    HashRate     mean hash rate              CapMVRVCur   market value / realized value
    FlowInExNtv  BTC sent to exchanges       FlowOutExNtv BTC withdrawn from exchanges
    SplyExNtv    BTC held on exchanges       SplyCur      circulating supply
DefiLlama (no key): total stablecoin supply in USD, daily.

Availability: CoinMetrics publishes day D at about 02:00 UTC on D+1 (checked 2026-11-29), so a
value for day D may only be used from D + AVAILABLE_AFTER. Exchange flows are first published as
"flash" estimates and may be revised; the frozen file holds the values as downloaded.

    python -m src.data.onchain            # download and freeze both files
"""

from __future__ import annotations

import time

import pandas as pd
import requests

from src import config
from src.atomic import atomic_path

CM_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
LLAMA_URL = "https://stablecoins.llama.fi/stablecoincharts/all"
CM_METRICS = ["AdrActCnt", "TxCnt", "HashRate", "CapMVRVCur", "FlowInExNtv", "FlowOutExNtv", "SplyExNtv", "SplyCur"]
AVAILABLE_AFTER = pd.Timedelta("27h")  # day D (00:00) + 27h = 03:00 UTC on D+1
ONCHAIN_PATH = config.DATA_DIR / "external" / "btc_onchain.parquet"
STABLE_PATH = config.DATA_DIR / "external" / "stablecoin_supply.parquet"


def fetch_coinmetrics(start: str = "2017-01-01", session: requests.Session | None = None) -> pd.DataFrame:
    s = session or requests.Session()
    params = {
        "assets": "btc",
        "metrics": ",".join(CM_METRICS),
        "frequency": "1d",
        "start_time": start,
        "page_size": 10_000,
    }
    rows, url = [], CM_URL
    while url:
        resp = s.get(url, params=params, timeout=60)
        resp.raise_for_status()
        body = resp.json()
        rows += body["data"]
        url, params = body.get("next_page_url"), None
        time.sleep(0.7)  # community limit: 10 requests / 6 s
    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df["time"], utc=True).dt.floor("D")
    out = df.set_index("day")[CM_METRICS].apply(pd.to_numeric, errors="coerce")
    return out.sort_index()


def fetch_stablecoins(session: requests.Session | None = None) -> pd.DataFrame:
    s = session or requests.Session()
    resp = s.get(LLAMA_URL, timeout=60)
    resp.raise_for_status()
    rows = [
        {
            "day": pd.Timestamp(int(r["date"]), unit="s", tz="UTC").floor("D"),
            "stablecoin_usd": float(r["totalCirculatingUSD"].get("peggedUSD", 0.0)),
        }
        for r in resp.json()
    ]
    return pd.DataFrame(rows).drop_duplicates("day", keep="last").set_index("day").sort_index()


def load_onchain() -> pd.DataFrame:
    return pd.read_parquet(ONCHAIN_PATH)


def load_stablecoins() -> pd.DataFrame:
    return pd.read_parquet(STABLE_PATH)


def main() -> None:
    ONCHAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cm = fetch_coinmetrics()
    with atomic_path(ONCHAIN_PATH) as tmp:
        cm.to_parquet(tmp)
    st = fetch_stablecoins()
    with atomic_path(STABLE_PATH) as tmp:
        st.to_parquet(tmp)
    print(
        f"on-chain: {len(cm)} days {cm.index.min():%Y-%m-%d} -> {cm.index.max():%Y-%m-%d}; "
        f"stablecoins: {len(st)} days -> {ONCHAIN_PATH.parent}"
    )


if __name__ == "__main__":
    main()

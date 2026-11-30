"""Every number the LLM may see, per decision candle, using only data known at that candle's close.

A row is indexed by the candle's open time t; its decision is made at the close c = t + interval.
Availability rules:
    trend        last completed 4h / 1D candle at c (SMA200 of 200 candles)
    returns      hourly closes up to c
    on-chain     CoinMetrics day D usable from D + 27h (src.data.onchain.AVAILABLE_AFTER)
    stablecoins  day D usable from D + 1 day
    Fear & Greed day D usable from D + 1 day
    funding      8h payments with time <= c
    news         headlines whose seen_at is in [c - 24h, c)
    P(up)        1h LightGBM on the hourly candle closing at c (trained before the window start)
    bands        4h quantile models on the last completed 4h candle (trained before the window start)
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from src import config
from src.data.external import load_fear_greed, load_funding
from src.data.news import load_headlines
from src.data.onchain import AVAILABLE_AFTER, load_onchain, load_stablecoins
from src.evaluation.agent_backtest import MarketData, with_quant

PRICE_CHOICE_PATH = config.PROJECT_ROOT / "src" / "modeling" / "selected_price_model.json"
CAL_SHARE = 0.15
MAX_HEADLINES = 10


# --------------------------------------------------------------------------- helpers
def asof(series: pd.Series, available_at: pd.DatetimeIndex, when: pd.DatetimeIndex) -> np.ndarray:
    """Value of `series` (re-indexed by the time each value becomes available) as known at each `when`."""
    s = pd.Series(series.to_numpy(), index=available_at).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    pos = s.index.searchsorted(when, side="right") - 1
    out = np.where(pos >= 0, s.to_numpy()[np.clip(pos, 0, None)], np.nan)
    return out.astype(float)


def sma200_distance_pct(data: MarketData, interval: str, when: pd.DatetimeIndex) -> np.ndarray:
    """Distance (%) of the last completed `interval` candle's close to its SMA200, as known at each `when`.

    The brief's trend input; the trend-rule control (evidence.py) reads the very same numbers."""
    t = data.table(interval, "llm")
    dist = (t["close"] / t["sma200"] - 1) * 100
    return asof(dist, t.index + pd.Timedelta(interval), when)


def zscore(s: pd.Series, window: int = 365) -> pd.Series:
    m, sd = s.rolling(window, min_periods=90).mean(), s.rolling(window, min_periods=90).std()
    return (s - m) / sd


_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_SCRUB = [
    (re.compile(r"\b(19|20)\d{2}s?\b"), "[year]"),
    (re.compile(rf"\b({_MONTHS})\b\.?", re.I), "[month]"),
    (re.compile(r"\bQ[1-4]\b"), "[quarter]"),
    (re.compile(r"[$€£]?\s?\d[\d,.]*\s?(k|m|bn|b|t|million|billion|trillion|%|x)?\b", re.I), " # "),
]


def scrub(title: str) -> str:
    """Remove years, months, quarters and every number (prices, sizes, dates) from a headline."""
    for pat, rep in _SCRUB:
        title = pat.sub(rep, title)
    return re.sub(r"\s+", " ", title).strip()


# --------------------------------------------------------------------------- 4h range bands
def train_band_models(bars4: pd.DataFrame, feats: pd.DataFrame, cutoff: pd.Timestamp, seed: int = 0) -> dict:
    """Six LightGBM quantile models (high/low x 10/50/90%) fitted on 4h candles before `cutoff`,
    each shifted on the last 15% (split conformal), with the team's saved settings."""
    from src.modeling.price_targets import price_targets, quantile_model

    choice = json.loads(PRICE_CHOICE_PATH.read_text())["models"]
    targets = price_targets(bars4, 4).reindex(feats.index)
    out = {}
    for side, target in (("high", "high_next"), ("low", "low_next")):
        spec = choice[f"4h_{target}"]
        cols = spec["band_features"]
        y = targets[target]
        keep = (feats.index < cutoff - pd.Timedelta("4h")) & y.notna() & feats[cols].notna().all(axis=1)
        X, y = feats.loc[keep, cols], y[keep]
        split = int(len(X) * (1 - CAL_SHARE))
        for a in (0.1, 0.5, 0.9):
            m = quantile_model(a, spec["band_params"], seed).fit(X.iloc[:split], y.iloc[:split])
            shift = float(np.quantile(y.iloc[split:].to_numpy() - m.predict(X.iloc[split:]), a))
            out[(side, a)] = (m, cols, shift)
    return out


def band_table(models: dict, feats: pd.DataFrame) -> pd.DataFrame:
    cols = {}
    for (side, a), (m, fcols, shift) in models.items():
        X = feats[fcols]
        ok = X.notna().all(axis=1)
        s = pd.Series(np.nan, index=feats.index)
        s[ok] = m.predict(X[ok]) + shift
        cols[f"{side}_q{int(a * 100)}"] = s
    return pd.DataFrame(cols)


# --------------------------------------------------------------------------- the input table
class AgentInputs:
    """Builds the per-candle input table for one decision interval and one window start."""

    def __init__(self, data: MarketData | None = None):
        self.data = data or MarketData.build(intervals=("1h", "4h", "1D"), scorers=("llm",))
        self.hourly = self.data.frames["1h"].dropna(subset=["close"])
        self.onchain = load_onchain()
        self.stable = load_stablecoins()
        self.funding = load_funding()
        self.fng = load_fear_greed()
        self.headlines = load_headlines()
        from src.features.short_term import candidate_pool
        from src.modeling.price_targets import range_features

        self.bars4 = self.data.frames["4h"].dropna(subset=["close"])
        self.feats4 = candidate_pool(self.bars4, self.hourly, 4).join(range_features(self.bars4, 4))
        self.feats4 = self.feats4.replace([np.inf, -np.inf], np.nan)
        self._cache: dict = {}

    def _ml(self, start: pd.Timestamp) -> tuple[pd.Series, pd.DataFrame]:
        if start not in self._cache:
            ind1 = self.data.table("1h", "llm")
            p_up = with_quant(ind1, self.data.frames["1h"], start)["p_up"]
            bands = band_table(train_band_models(self.bars4, self.feats4, start), self.feats4)
            self._cache[start] = (p_up, bands)
        return self._cache[start]

    def table(self, interval: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        ind = self.data.table(interval, "llm").loc[start:end]
        idx = ind.index
        close_t = idx + pd.Timedelta(interval)
        out = pd.DataFrame(index=idx)
        out["close"] = ind["close"]

        # trend: last completed 4h and 1D candles
        for iv in ("4h", "1D"):
            out[f"dist_sma200_{iv}_pct"] = sma200_distance_pct(self.data, iv, close_t)
        hc = self.hourly["close"]
        hclose_known = hc.index + pd.Timedelta("1h")
        for days in (7, 30):
            past = asof(hc, hclose_known, close_t - pd.Timedelta(days=days))
            out[f"ret_{days}d_pct"] = (out["close"].to_numpy() / past - 1) * 100

        # on-chain (day D usable from D + 27h)
        oc = self.onchain
        avail = oc.index + AVAILABLE_AFTER
        derived = pd.DataFrame(
            {
                "active_addresses_z": zscore(oc["AdrActCnt"].rolling(7).mean()),
                "tx_count_z": zscore(oc["TxCnt"].rolling(7).mean()),
                "hash_rate_30d_chg_pct": (oc["HashRate"].rolling(7).mean().pct_change(30)) * 100,
                "mvrv": oc["CapMVRVCur"],
                "mvrv_30d_chg": oc["CapMVRVCur"].diff(30),
                "exchange_netflow_7d_pct_of_reserve": (
                    (oc["FlowInExNtv"] - oc["FlowOutExNtv"]).rolling(7).sum() / oc["SplyExNtv"]
                )
                * 100,
                "exchange_reserve_30d_chg_pct": oc["SplyExNtv"].pct_change(30) * 100,
            }
        )
        for col in derived:
            out[col] = asof(derived[col], avail, close_t)

        # sentiment and stablecoins
        st = self.stable["stablecoin_usd"]
        out["stablecoin_supply_30d_chg_pct"] = asof(st.pct_change(30) * 100, st.index + pd.Timedelta("1D"), close_t)
        fr = self.funding * 100
        out["funding_rate_pct_8h"] = asof(fr, fr.index, close_t)
        out["funding_rate_7d_avg_pct_8h"] = asof(fr.rolling(21).mean(), fr.index, close_t)
        fg = self.fng
        out["fear_greed"] = asof(fg, fg.index + pd.Timedelta("1D"), close_t)

        # ML models (trained on candles before `start`)
        p_up, bands = self._ml(start)
        p_known = p_up.index + pd.Timedelta("1h")
        out["p_up_latest"] = asof(p_up, p_known, close_t)
        out["p_up_24h_avg"] = asof(p_up.rolling(24, min_periods=12).mean(), p_known, close_t)
        b_known = bands.index + pd.Timedelta("4h")
        for col in bands:
            out[f"next4h_{col}_pct"] = asof((np.exp(bands[col]) - 1) * 100, b_known, close_t)

        # news: scrubbed headlines seen in the 24 h before the decision
        h = self.headlines.sort_values("seen_at")
        seen = pd.DatetimeIndex(pd.to_datetime(h["seen_at"], utc=True))
        titles = h["title"].astype(str).to_numpy()
        lo_pos = seen.searchsorted(close_t - pd.Timedelta("24h"), side="left")
        hi_pos = seen.searchsorted(close_t, side="left")
        news = [[scrub(t) for t in titles[lo:hi][:MAX_HEADLINES]] for lo, hi in zip(lo_pos, hi_pos, strict=False)]
        out["headlines"] = news
        from src.agents.news_sentiment import load_sentiment

        ns = load_sentiment("llm")
        if len(ns):
            ns = ns.set_index(pd.DatetimeIndex(pd.to_datetime(ns["day"], utc=True))).sort_index()
            days = pd.date_range(ns.index.min(), ns.index.max(), freq="1D", tz="UTC")
            score = ns["score"].reindex(days).fillna(0.0)
            count = ns["n_headlines"].reindex(days).fillna(0.0)
            known = days + pd.Timedelta("1D")
            out["news_score_1d"] = asof(score, known, close_t)
            out["news_score_3d"] = asof(score.rolling(3).mean(), known, close_t)
            out["news_count_1d"] = asof(count, known, close_t)
        return out

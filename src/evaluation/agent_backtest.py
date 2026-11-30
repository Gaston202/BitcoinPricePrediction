"""Backtest the agent team on fixed windows, from frozen inputs only (CRISP-DM Phase 5).

Everything here is reproducible: prices come from the frozen Binance snapshot, sentiment and
news from data/external/, and the quant analyst's LightGBM is retrained on candles strictly
before each window starts.

Evaluation protocol
-------------------
* DEVELOPMENT (2023-01-01 -> 2025-06-30) is the only period used to choose anything: the
  interval presets (`scripts/run_agent_evaluation.py tune`) and which analyst team is "the" agent.
* The four walk-forward windows of the modeling phase are then reported. Two of them overlap
  the development period, so they are labelled in-sample; only 2022_bear and the test window
  are genuinely out-of-sample for the agent.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src import config
from src.agents.config import config_for
from src.agents.graph import run_backtest
from src.agents.market_data import attach_news, attach_sentiment, compute_indicators
from src.agents.news_sentiment import load_sentiment
from src.data.clean import fill_gaps
from src.data.external import load_fear_greed, load_funding
from src.data.update import load_snapshot
from src.features.returns import resample_ohlcv
from src.modeling.walk_forward import WINDOWS as MODEL_WINDOWS

DEVELOPMENT = (pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2025-06-30 23:59", tz="UTC"))

_LAST_CANDLE = pd.Timedelta("23h59min")  # window ends are dates: include that whole day


def _window(name: str, note: str) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    start, end = MODEL_WINDOWS[name]
    return start, end + _LAST_CANDLE, note


# name -> (start, end, how it relates to the development period)
WINDOWS: dict[str, tuple[pd.Timestamp, pd.Timestamp, str]] = {
    "2022_bear": _window("2022_bear", "out-of-sample"),
    "2023_bull": _window("2023_bull", "in-sample (development)"),
    "2025_range": _window("2025_range", "half in development"),
    "test": _window("original", "out-of-sample (test)"),
}
INTERVALS = ("1h", "4h", "1D")

# The analyst teams compared. "core" is the team reported on the marouen branch.
CORE = ["trend", "momentum", "volatility", "volume"]
TEAMS: dict[str, list[str]] = {
    "core": CORE,
    "core+sentiment": CORE + ["sentiment"],
    "hybrid_llm": CORE + ["sentiment", "news"],
    "hybrid_lexicon": CORE + ["sentiment", "news"],
}
TEAM_NEWS_SCORER = {"hybrid_llm": "llm", "hybrid_lexicon": "lexicon"}
# What the dashboard, the report and the slides call each team; the code names stay in tooltips and files.
TEAM_LABELS = {
    "core": "Rules only",
    "core+sentiment": "Rules + market sentiment",
    "hybrid_llm": "Rules + sentiment + news (AI-scored)",
    "hybrid_lexicon": "Rules + sentiment + news (word list)",
}


def available_teams() -> tuple[str, ...]:
    """Every team whose news scores exist (without LLM scores, hybrid_llm would silently
    equal core+sentiment, so it is left out instead of reported twice)."""
    return tuple(t for t in TEAMS if t not in TEAM_NEWS_SCORER or len(load_sentiment(TEAM_NEWS_SCORER[t])))


def price_frames() -> dict[str, pd.DataFrame]:
    """Cleaned 1h / 4h / 1D candles of the frozen snapshot (never the live updates)."""
    return frames_from_raw(load_snapshot())


def frames_from_raw(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Apply the gap policy to raw hourly candles and resample them to every agent interval."""
    hourly = fill_gaps(raw)
    frames = {"1h": hourly}
    for rule in config.RESAMPLE_INTERVALS:
        frames[rule] = resample_ohlcv(hourly, rule)
    return frames


@dataclass
class MarketData:
    """Indicator tables per interval, with sentiment and both news scores attached."""

    frames: dict[str, pd.DataFrame]
    tables: dict[tuple[str, str], pd.DataFrame]  # (interval, news scorer) -> indicators
    p_up: dict[pd.Timestamp, pd.Series] = field(default_factory=dict)  # window start -> 1h quant P(up)

    @classmethod
    def build(cls, intervals=INTERVALS, scorers=("llm", "lexicon")) -> MarketData:
        """The frozen evaluation inputs: price snapshot + data/external/."""
        news = {scorer: load_sentiment(scorer) for scorer in scorers}
        return cls.from_inputs(price_frames(), load_funding(), load_fear_greed(), news, intervals)

    @classmethod
    def from_inputs(
        cls,
        frames: dict[str, pd.DataFrame],
        funding: pd.Series,
        fear_greed: pd.Series,
        news: dict[str, pd.DataFrame],
        intervals=INTERVALS,
    ) -> MarketData:
        """Indicator tables from explicit inputs, so other periods (the forward test) reuse this exact path."""
        tables = {}
        for iv in intervals:
            base = attach_sentiment(compute_indicators(frames[iv].dropna(subset=["close"])), funding, fear_greed)
            for scorer, sentiment in news.items():
                tables[(iv, scorer)] = attach_news(base, sentiment)
        return cls(frames, tables)

    def table(self, interval: str, scorer: str = "llm") -> pd.DataFrame:
        return self.tables[(interval, scorer)]


def with_quant(ind: pd.DataFrame, hourly: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Add the LightGBM's P(up) to a 1h table, trained only on candles before `start`."""
    from src.agents.session import add_quant

    out = ind.copy()
    add_quant(out, start, hourly, strict=True)
    return out


def window_bounds(window: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start and end of a named window ("development" or a key of WINDOWS)."""
    return DEVELOPMENT if window == "development" else WINDOWS[window][:2]


def window_table(
    data: MarketData, interval: str, window: str, team: str = "core", use_quant: bool = True
) -> pd.DataFrame:
    """The indicator rows of one named window, ready for the agent and the baselines."""
    start, end = window_bounds(window)
    return segment(data, interval, start, end, team, use_quant)


def segment(
    data: MarketData,
    interval: str,
    start: pd.Timestamp,
    end: pd.Timestamp | None,
    team: str = "core",
    use_quant: bool = True,
) -> pd.DataFrame:
    """The indicator rows of [start, end] (end=None: up to the last candle).

    On 1h the quant model is trained on candles strictly before `start`.
    """
    ind = data.table(interval, TEAM_NEWS_SCORER.get(team, "llm"))
    if interval == "1h" and use_quant:
        # The features and model depend only on the start, not on the team: compute them once.
        if start not in data.p_up:
            data.p_up[start] = with_quant(ind, data.frames["1h"], start)["p_up"]
        ind = ind.assign(p_up=data.p_up[start])
    return ind.loc[start:end]


def agent_config(interval: str, team: str, **overrides) -> dict:
    """Interval preset + the team's analysts (+ the quant on 1h) + any overrides.

    An explicit `analysts` override (used by the ablation) is taken as is.
    """
    if "analysts" not in overrides:
        overrides["analysts"] = list(TEAMS[team]) + (["quant"] if interval == "1h" else [])
    return config_for(interval, **overrides)


def run_agent(seg: pd.DataFrame, interval: str, team: str = "core", **overrides):
    """Run the agent on one window. Returns (graph, per-candle table like simulate_exposure's)."""
    graph, steps = run_backtest(seg, agent_config(interval, team, **overrides), interval)
    sim = steps[["price", "exposure", "equity", "fees", "trades"]].copy()
    return graph, sim


def trade_targets(graph, index: pd.DatetimeIndex) -> pd.Series:
    """The agent's executed targets as a sparse series (NaN = no trade on that candle)."""
    trades = pd.DataFrame(graph.wallet.trades)
    out = pd.Series(float("nan"), index=index)
    if len(trades):
        ts = pd.to_datetime(trades["timestamp"], utc=True)
        last = trades.assign(ts=ts).groupby("ts")["target"].last()
        out.loc[last.index] = last.to_numpy()
    return out

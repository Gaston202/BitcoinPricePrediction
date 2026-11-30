"""Forward test: the frozen agent on data nobody had seen when anything was chosen.

Every choice (interval presets, analyst teams) was made on the development period and saved in
reports/results/agent/selection.json before October 2026. The forward window starts right after the price
snapshot (2026-10-01 00:00 UTC) and ends at the last candle synced from Binance when the inputs were frozen.

Three steps, each committed separately, so git shows that the settings were fixed before the run:

1. freeze_config   record the commit and every setting the agents will use  -> forward_config.json
2. freeze_inputs   copy the new candles, funding, Fear & Greed and lexicon-scored Hacker News headlines
                   into data/external/forward/ (committed, so reruns give the same numbers)
3. run             the frozen agents and the baselines on the forward window -> forward_*.csv

Nothing here selects or tunes anything: `check_frozen` stops the run if today's settings differ from the
recorded ones. hybrid_llm is not forward-tested: it was not selected, and scoring the new days with the LLM
would spend API quota for a team that plays no part in the verdict.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pandas as pd

from src import config
from src.agents.news_sentiment import LexiconScorer, load_sentiment, score_all
from src.atomic import atomic_path
from src.data import external, news, update
from src.evaluation.agent_backtest import MarketData, agent_config, frames_from_raw, run_agent, segment, trade_targets
from src.evaluation.agent_experiments import RESULTS_DIR, load_selection
from src.evaluation.portfolio import (
    STRATEGIES,
    bar_returns,
    performance,
    run_baseline,
    sharpe_difference_test,
    simulate_exposure,
)

FORWARD_START = external.SNAPSHOT_END  # first candle after the frozen snapshot
FORWARD_DIR = config.DATA_DIR / "external" / "forward"
CANDLES_FILE = FORWARD_DIR / f"{config.SYMBOL.lower()}_1h.parquet"
FUNDING_FILE = FORWARD_DIR / f"{config.SYMBOL.lower()}_funding.parquet"
FEAR_GREED_FILE = FORWARD_DIR / "fear_greed.parquet"
HEADLINES_FILE = FORWARD_DIR / "news_headlines.parquet"
SENTIMENT_FILE = FORWARD_DIR / "news_sentiment_lexicon.parquet"

CONFIG_FILE = RESULTS_DIR / "forward_config.json"
METRICS_FILE = RESULTS_DIR / "forward_metrics.csv"
TESTS_FILE = RESULTS_DIR / "forward_sharpe_tests.csv"
CURVES_FILE = RESULTS_DIR / "forward_equity_curves.parquet"

NEWS_SOURCE = "hn"
NEWS_SCORER = "lexicon"  # the only news scorer a selected team uses (4h hybrid_lexicon)
COMPARED_WITH = ("buy_and_hold", "sma200_filter")
# docs/13 §7: the 1D result depends on filling at the decision candle's close, so every agent is also
# re-priced one candle later; the verdict counts only results that hold under both.
NEXT_CANDLE = 1
NOT_TESTED = {
    "hybrid_llm": "not selected on the development period; scoring the new days would spend OpenRouter quota",
}


class FrozenConfigChanged(RuntimeError):
    """The code's current agent settings differ from the ones recorded before the forward test."""


# --------------------------------------------------------------------------- 1. config
def _json_ready(obj):
    """Round-trip through JSON so recorded and current settings compare equal (tuples -> lists)."""
    return json.loads(json.dumps(obj, default=str))


def current_settings(selection: dict) -> dict[str, dict]:
    """interval -> the full agent configuration the selected team runs with today."""
    return {iv: _json_ready(agent_config(iv, team)) for iv, team in sorted(selection["team"].items())}


def freeze_config(commit: str, selection: dict | None = None) -> dict:
    """The record written before any forward data is used: what runs, and from which commit."""
    selection = selection or load_selection()
    return {
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "commit": commit,
        "forward_start": FORWARD_START.isoformat(),
        "selection": selection,
        "agent_config": current_settings(selection),
        "news_scorer": NEWS_SCORER,
        "not_tested": NOT_TESTED,
    }


def write_config(record: dict, path: Path = CONFIG_FILE) -> Path:
    """Save the frozen config once. Overwriting it would defeat the point of freezing it."""
    if path.exists():
        raise FileExistsError(f"{path} already exists: the forward-test config is frozen")
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(record, indent=2) + "\n")
    return path


def load_config(path: Path = CONFIG_FILE) -> dict:
    return json.loads(path.read_text())


def check_frozen(record: dict) -> None:
    """Raise if any interval would run with settings other than the recorded ones."""
    current = current_settings(record["selection"])
    changed = {
        iv: sorted(k for k in set(cfg) | set(current[iv]) if cfg.get(k) != current[iv].get(k))
        for iv, cfg in record["agent_config"].items()
    }
    changed = {iv: keys for iv, keys in changed.items() if keys}
    if changed:
        raise FrozenConfigChanged(f"settings changed since the forward test was frozen: {changed}")


# --------------------------------------------------------------------------- 2. inputs
def _after_snapshot(series_or_frame):
    """Rows from FORWARD_START on. A missing live file loads as an empty series without a time index."""
    if not isinstance(series_or_frame.index, pd.DatetimeIndex):
        return series_or_frame.iloc[:0]
    return series_or_frame[series_or_frame.index >= FORWARD_START]


def freeze_inputs(last_news_day: pd.Timestamp) -> dict[str, int]:
    """Copy the synced data after the snapshot into data/external/forward/ and score its news.

    Prices, funding and Fear & Greed come from data/live/ (run `python -m src.data.update` first).
    Headlines are downloaded from Hacker News up to `last_news_day` and scored with the lexicon.
    """
    FORWARD_DIR.mkdir(parents=True, exist_ok=True)
    candles = _after_snapshot(update.load_live_candles())
    if candles.empty:
        raise ValueError("no live candles after the snapshot: run `python -m src.data.update` first")
    with atomic_path(CANDLES_FILE) as tmp:
        candles.to_parquet(tmp)
    with atomic_path(FUNDING_FILE) as tmp:
        _after_snapshot(update.load_funding()).to_frame("funding_rate").to_parquet(tmp)
    with atomic_path(FEAR_GREED_FILE) as tmp:
        _after_snapshot(update.load_fear_greed()).to_frame("fear_greed").to_parquet(tmp)
    news.download(f"{FORWARD_START:%Y-%m-%d}", f"{last_news_day:%Y-%m-%d}", NEWS_SOURCE)
    headlines = news.build_snapshot(NEWS_SOURCE, HEADLINES_FILE, start=FORWARD_START, end=last_news_day)
    one_batch = max(1, len(headlines))  # the lexicon is local: no reason to split the days into requests
    scores = score_all(headlines, LexiconScorer(), batch_days=one_batch, path=SENTIMENT_FILE)
    return {"candles": len(candles), "headlines": len(headlines), "news_days": len(scores)}


def extend_frozen(frozen: pd.Series, path: Path, column: str) -> pd.Series:
    """The snapshot's series followed by the frozen forward rows in `path` (forward wins on overlap)."""
    forward = pd.read_parquet(path)[column]
    joined = pd.concat([frozen, forward])
    return joined[~joined.index.duplicated(keep="last")].sort_index()


def seed_live_data() -> int:
    """Give a fresh install the frozen post-snapshot data as if it had been synced; return the candles added.

    data/live/ is not in git, so a new clone or a Docker image would otherwise start at the snapshot and Replay
    could not show the forward-test months without Binance. Funding and Fear & Greed get the snapshot history
    plus the forward rows, like a real sync. Nothing happens once a real sync has run (it may have written
    funding or Fear & Greed without new candles), and the candle file, which marks a finished seed, is written
    last, so an interrupted seed is simply redone.
    """
    if update.LIVE_CANDLES.exists() or update.read_status().last_sync:
        return 0
    if not CANDLES_FILE.exists():
        raise FileNotFoundError(f"{CANDLES_FILE} is missing: the frozen forward-test data must be committed")
    candles = pd.read_parquet(CANDLES_FILE)
    funding = extend_frozen(external.load_funding(), FUNDING_FILE, "funding_rate")
    fear_greed = extend_frozen(external.load_fear_greed(), FEAR_GREED_FILE, "fear_greed")
    update.rebuild_latest(update.combined_raw(live=candles))
    update.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    with atomic_path(update.FUNDING_FILE) as tmp:
        funding.to_frame("funding_rate").to_parquet(tmp)
    with atomic_path(update.FEAR_GREED_FILE) as tmp:
        fear_greed.to_frame("fear_greed").to_parquet(tmp)
    # No last_sync: the header then shows the data's real age instead of claiming a download happened.
    update.write_status(update.SyncStatus(last_candle=candles.index.max().isoformat(), live_candles=len(candles)))
    with atomic_path(update.LIVE_CANDLES) as tmp:
        candles.to_parquet(tmp)
    return len(candles)


def load_market_data(record: dict) -> MarketData:
    """The evaluation's indicator tables over snapshot + forward data (warm-up comes from the snapshot).

    The intervals come from `record`, the same frozen config `run` checks.
    """
    raw = update.combined_raw(update.load_snapshot(), pd.read_parquet(CANDLES_FILE))
    funding = extend_frozen(external.load_funding(), FUNDING_FILE, "funding_rate")
    fear_greed = extend_frozen(external.load_fear_greed(), FEAR_GREED_FILE, "fear_greed")
    news_scores = {
        NEWS_SCORER: pd.concat([load_sentiment(NEWS_SCORER), pd.read_parquet(SENTIMENT_FILE)], ignore_index=True),
        # Teams without a news analyst read the "llm" table by default; its news columns go unused. The LLM
        # scores are not extended, so they stop at the snapshot (see NOT_TESTED).
        "llm": load_sentiment("llm"),
    }
    intervals = tuple(record["selection"]["team"])
    return MarketData.from_inputs(frames_from_raw(raw), funding, fear_greed, news_scores, intervals)


# --------------------------------------------------------------------------- 3. run
def _row(interval: str, seg: pd.DataFrame, strategy: str, execution: str, sim: pd.DataFrame) -> dict:
    return {
        "interval": interval,
        "start": seg.index.min().isoformat(),
        "end": seg.index.max().isoformat(),
        "candles": len(seg),
        "strategy": strategy,
        "execution": execution,
        **performance(sim, interval),
    }


def _curve(sim: pd.DataFrame, interval: str, strategy: str) -> pd.DataFrame:
    return sim["equity"].rename("equity").to_frame().assign(interval=interval, strategy=strategy)


def run(record: dict, data: MarketData) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(metrics, Sharpe tests, equity curves) of the frozen agents and the baselines on the forward window."""
    check_frozen(record)
    metrics, tests, curves = [], [], []
    for interval, team in sorted(record["selection"]["team"].items()):
        # On 1h the frozen procedure refits the quant model on the candles before FORWARD_START, as the
        # test-window run refit it before the test window; no forward candle reaches the model.
        seg = segment(data, interval, FORWARD_START, None, team)
        graph, sim = run_agent(seg, interval, team)
        agent = f"agent:{team}"
        metrics.append(_row(interval, seg, agent, "same candle", sim))
        curves.append(_curve(sim, interval, agent))
        delayed = simulate_exposure(seg["close"], trade_targets(graph, seg.index), delay_bars=NEXT_CANDLE)
        metrics.append(_row(interval, seg, agent, "next candle", delayed))

        executions = {"same candle": bar_returns(sim["equity"]), "next candle": bar_returns(delayed["equity"])}
        returns = {}
        base_seg = segment(data, interval, FORWARD_START, None, "core")
        for name in STRATEGIES:
            base = run_baseline(name, base_seg, interval)
            if base is None:
                continue
            metrics.append(_row(interval, base_seg, name, "same candle", base))
            curves.append(_curve(base, interval, name))
            returns[name] = bar_returns(base["equity"])
        for (execution, agent_returns), other in itertools.product(executions.items(), COMPARED_WITH):
            tests.append(
                {
                    "interval": interval,
                    "agent": agent,
                    "execution": execution,
                    "versus": other,
                    **sharpe_difference_test(agent_returns, returns[other], interval),
                }
            )
    curves_df = pd.concat(curves).rename_axis("timestamp").reset_index()
    return pd.DataFrame(metrics), pd.DataFrame(tests), curves_df

"""Everything the dashboard's Overview tab shows, computed from the up-to-date data.

The official verdict comes from the committed result files (dashboard/results.py). This module adds what only
the live data can show: replays of the selected teams on recent candles, the team's current view, and how fresh
the price, sentiment and news inputs are.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.agents.config import config_for
from src.agents.graph import run_backtest
from src.agents.market_data import attach_news, attach_sentiment, compute_indicators
from src.agents.news_sentiment import is_unrated, load_sentiment
from src.agents.session import period_start, sentiment_series
from src.data import update
from src.evaluation import forward_test, portfolio
from src.evaluation.agent_backtest import TEAM_NEWS_SCORER, TEAMS
from src.evaluation.agent_experiments import load_selection
from src.evaluation.baselines import periods_per_year

OVERVIEW_INTERVALS = ("4h", "1D")  # the candle sizes whose replay is fast enough to rebuild on every sync
NOW_WARMUP_CANDLES = 500  # the "agents now" view warms up on this many recent 4h candles
NEWS_STALE_DAYS = 2  # a news score of day D is usable from D+1; more than this behind the data is stale

FIGURE_CAPTIONS = {
    "02_gaps": "Missing hourly candles in the raw snapshot and how the gap policy fills them.",
    "02_outliers": "Robust z-score outlier check on returns.",
    "03_price_vs_returns": "Price is non-stationary; log returns are stationary.",
    "03_return_distribution": "Fat-tailed returns compared with a normal curve.",
    "03_acf": "Autocorrelation: direction barely predictable, volatility clusters.",
    "03_correlation": "Correlation of candidate predictors with the forward return.",
    "03_class_balance": "Up / flat / down balance for candidate horizons and thresholds.",
    "03_bh_sharpe_by_year": "Buy-and-hold Sharpe ratio by year.",
    "03_volume_test": "Does volume carry information about the next move?",
    "04_selected_features": "Features kept after train-only selection.",
    "04_selection_funnel": "How many candidate features survive each selection step.",
    "04_split_timeline": "Chronological train / validation / test split.",
    "05_walk_forward": "Walk-forward evaluation windows.",
    "06_sign_auc_heatmap": "Sign-AUC of every model, horizon and window.",
    "06_model_vs_baselines_1h": "1h model vs. the baselines.",
    "07_pipeline": "The final modeling pipeline.",
    "07_lift_by_iteration": "Improvement over the baselines, iteration by iteration.",
}
SECTIONS = {
    "02": "Data quality",
    "03": "EDA",
    "04": "Features",
    "05": "Modeling",
    "06": "Evaluation",
    "07": "Iteration",
}


def _series(s: pd.Series, digits: int = 2) -> list[dict]:
    return [{"t": t.isoformat(), "v": round(float(v), digits)} for t, v in s.dropna().items()]


def _sharpe(equity: pd.Series, interval: str, initial_cash: float) -> float:
    """The evaluation's Sharpe (portfolio.sharpe), so the dashboard matches metrics.csv."""
    return portfolio.sharpe(portfolio.bar_returns(equity, initial_cash).to_numpy(), periods_per_year(interval))


def selected_teams(intervals=OVERVIEW_INTERVALS) -> dict[str, str]:
    """The team chosen on the development period per candle size ("core" where no selection was saved)."""
    try:
        chosen = load_selection()["team"]
    except (OSError, ValueError, KeyError):
        chosen = {}
    return {iv: chosen.get(iv, "core") for iv in intervals}


def team_analysts(team: str) -> list[str]:
    return list(TEAMS.get(team, TEAMS["core"]))


def news_scores(scorer: str) -> pd.DataFrame:
    """Frozen daily news scores, plus the forward-test days when that scorer has them (the lexicon)."""
    frozen = load_sentiment(scorer)
    if scorer != forward_test.NEWS_SCORER or not forward_test.SENTIMENT_FILE.exists():
        return frozen
    forward = pd.read_parquet(forward_test.SENTIMENT_FILE)
    return pd.concat([frozen, forward], ignore_index=True).drop_duplicates("day", keep="last")


def news_status(scores: pd.DataFrame, scorer: str, last_candle: pd.Timestamp) -> dict:
    """How far the news analyst's scores lag the price data; the analyst abstains on unscored days.

    Days the LLM left unrated are placeholders, not scores, so they do not count as fresh.
    """
    if len(scores) and "reason" in scores and "confidence" in scores:
        scores = scores[~is_unrated(scores)]
    if scores.empty:
        return {"scorer": scorer, "last_day": None, "days_behind": None, "stale": True}
    last_day = pd.to_datetime(scores["day"]).max().tz_localize(None).normalize()
    behind = int((last_candle.tz_localize(None).normalize() - last_day).days)
    return {
        "scorer": scorer,
        "last_day": last_day.date().isoformat(),
        "days_behind": behind,
        "stale": behind > NEWS_STALE_DAYS,
    }


def team_indicators(ind: pd.DataFrame, team: str, scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    scorer = TEAM_NEWS_SCORER.get(team)
    return attach_news(ind, scores[scorer]) if scorer else ind


def backtest_row(
    ind: pd.DataFrame, interval: str, team: str, start: pd.Timestamp, label: str
) -> tuple[dict, pd.DataFrame, Any]:
    seg = ind.loc[ind.index >= start]
    graph, df = run_backtest(seg, config_for(interval, analysts=team_analysts(team)), interval)
    s = graph.summary()
    return (
        {
            "period": label,
            "interval": interval,
            "team": team,
            "from": seg.index.min().isoformat(),
            "to": seg.index.max().isoformat(),
            "candles": len(seg),
            "agent_pct": s["pnl_pct"],
            "bh_pct": s["bh_pnl_pct"],
            "agent_sharpe": _sharpe(df["equity"], interval, graph.cfg["initial_cash"]),
            "bh_sharpe": _sharpe(df["bh_equity"], interval, graph.cfg["initial_cash"]),
            "trades": s["n_trades"],
            "fees": s["fees_paid"],
            "max_dd_pct": s["max_drawdown_pct"],
            "rating_accuracy": s["rating_accuracy"],
        },
        df,
        graph,
    )


def figures() -> list[dict]:
    out = []
    for p in sorted(config.FIGURES_DIR.glob("*.png")):
        m = re.match(r"(\d\d)_(.*)", p.stem)
        section = SECTIONS.get(m.group(1), "Other") if m else "Other"
        caption = FIGURE_CAPTIONS.get(p.stem, (m.group(2) if m else p.stem).replace("_", " ").capitalize())
        out.append({"file": p.name, "section": f"{m.group(1) if m else ''} {section}".strip(), "caption": caption})
    return out


def team_model() -> dict:
    path = config.PROJECT_ROOT / "src" / "modeling" / "selected_model.json"
    try:
        choice = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {
        k: choice.get(k)
        for k in (
            "model",
            "horizon",
            "target",
            "features",
            "decided",
            "walk_forward_cal_sign_auc",
            "walk_forward_cal_f1",
            "calibration",
        )
    }


def build_overview() -> dict[str, Any]:
    status = update.read_status()
    hourly = update.load_latest("1h")
    daily = update.load_latest("1D")
    close_d = daily["close"]
    log_ret = np.log(close_d / close_d.shift(1))
    sent = sentiment_series()
    last = hourly.dropna(subset=["close"])
    teams = selected_teams()
    used = {TEAM_NEWS_SCORER[team] for team in teams.values() if team in TEAM_NEWS_SCORER}
    scores = {scorer: news_scores(scorer) for scorer in sorted(used)}

    indicators = {}
    for iv in OVERVIEW_INTERVALS:
        candles = update.load_latest(iv).dropna(subset=["close"])
        ind = attach_sentiment(compute_indicators(candles), sent["funding"], sent["fear_greed"])
        indicators[iv] = team_indicators(ind, teams[iv], scores)

    # Replays on recent data only: the unseen-test-window numbers come from the committed results.
    rows = []
    new_start = config.CUTOFF_DATE + pd.Timedelta("1h")
    for iv, ind in indicators.items():
        row, _df, _g = backtest_row(ind, iv, teams[iv], period_start("90d", ind.index), "Last 90 days")
        rows.append(row)
        if (ind.index >= new_start).sum() >= 6:
            row, _df, _g = backtest_row(ind, iv, teams[iv], new_start, "Since the snapshot")
            rows.append(row)

    # The 4h team's current view: warm up on recent candles, report the final state.
    graph, _ = run_backtest(
        indicators["4h"].iloc[-NOW_WARMUP_CANDLES:], config_for("4h", analysts=team_analysts(teams["4h"])), "4h"
    )
    now_state = graph.last_state.to_dict() if graph.last_state else None
    day_ago = last["close"].asof(last.index.max() - pd.Timedelta("24h"))
    last_candle = last.index.max()

    return {
        "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data": {
            "snapshot_end": config.CUTOFF_DATE.isoformat(),
            "first": hourly.index.min().isoformat(),
            "last": last_candle.isoformat(),
            "hourly_rows": int(len(hourly)),
            "new_candles": int((hourly.index > config.CUTOFF_DATE).sum()),
            "last_price": float(last["close"].iloc[-1]),
            "change_24h_pct": float((last["close"].iloc[-1] / day_ago - 1) * 100) if day_ago else None,
            "status": status.__dict__,
            "funding_rows": int(len(sent["funding"])),
            "fear_greed_rows": int(len(sent["fear_greed"])),
            "fear_greed_last": sent["fear_greed"].index.max().isoformat() if len(sent["fear_greed"]) else None,
        },
        "teams": {
            iv: {"team": team, "analysts": team_analysts(team), "news_scorer": TEAM_NEWS_SCORER.get(team)}
            for iv, team in teams.items()
        },
        "news": {scorer: news_status(table, scorer, last_candle) for scorer, table in scores.items()},
        "price": _series(close_d),
        "volatility": _series(log_ret.rolling(30).std() * np.sqrt(365) * 100, 1),
        "fear_greed": _series(sent["fear_greed"], 0),
        "backtests": rows,
        "agent_now": now_state,
        "agent_now_team": teams["4h"],
        "agent_now_memory": {"hit_rates": graph.memory.hit_rates(), "lessons": graph.memory.lessons},
        "team_model": team_model(),
        "figures": figures(),
    }

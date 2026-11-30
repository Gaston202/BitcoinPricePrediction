"""Everything the dashboard's Overview tab shows, computed from the up-to-date data.

The official verdict comes from the committed result files (dashboard/results.py). This module adds what only
the live data can show: replays of the selected teams on recent candles, the team's current view, and how fresh
the price, sentiment and news inputs are.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src import config
from src.agents.config import config_for
from src.agents.graph import run_backtest
from src.agents.market_data import attach_news, attach_sentiment, compute_indicators
from src.agents.news_sentiment import is_unrated
from src.agents.session import news_scores, period_start, sentiment_series
from src.data import update
from src.evaluation import portfolio
from src.evaluation.agent_backtest import TEAM_LABELS, TEAM_NEWS_SCORER, TEAMS
from src.evaluation.agent_experiments import load_selection
from src.evaluation.baselines import periods_per_year

OVERVIEW_INTERVALS = ("4h", "1D")  # the candle sizes whose replay is fast enough to rebuild on every sync
NOW_WARMUP_CANDLES = 500  # the "agents now" view warms up on this many recent 4h candles
NEWS_STALE_DAYS = 2  # a news score of day D is usable from D+1; more than this behind the data is stale

PRICE_STALE_HOURS = 3  # the last closed hourly candle should never be older than this
FEAR_GREED_STALE_DAYS = 2  # a daily index
BALANCED_DEBATE = 0.05  # below this conviction neither side leads the debate
FALLBACK_TEAM = "core"  # a candle size with no saved selection (the live 1m-15m ones) runs the rules only
MIN_NEW_CANDLES = 6  # fewer candles since the snapshot than this: no "Since the snapshot" replay


def _series(s: pd.Series, digits: int = 2) -> list[dict]:
    return [{"t": t.isoformat(), "v": round(float(v), digits)} for t, v in s.dropna().items()]


def _sharpe(equity: pd.Series, interval: str, initial_cash: float) -> float:
    """The evaluation's Sharpe (portfolio.sharpe), so the dashboard matches metrics.csv."""
    return portfolio.sharpe(portfolio.bar_returns(equity, initial_cash).to_numpy(), periods_per_year(interval))


def chosen_teams() -> dict[str, str]:
    """interval -> the team chosen on the development period (empty when no selection was saved).

    A team the current code no longer defines (a selection.json older than the team list) counts as not chosen.
    """
    try:
        chosen = load_selection()["team"]
    except (OSError, ValueError, KeyError):
        return {}
    return {iv: team for iv, team in chosen.items() if team in TEAMS}


def selected_teams(intervals=OVERVIEW_INTERVALS) -> dict[str, str]:
    """The team chosen per candle size, FALLBACK_TEAM where none was."""
    chosen = chosen_teams()
    return {iv: chosen.get(iv, FALLBACK_TEAM) for iv in intervals}


def team_analysts(team: str) -> list[str]:
    return list(TEAMS.get(team, TEAMS[FALLBACK_TEAM]))


def team_card(team: str) -> dict[str, Any]:
    """What the page shows and a session needs about a team: its name, label, analysts and news scorer."""
    return {
        "team": team,
        "label": TEAM_LABELS.get(team, team),
        "analysts": team_analysts(team),
        "news_scorer": TEAM_NEWS_SCORER.get(team),
    }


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


def backtest_row(ind: pd.DataFrame, interval: str, team: str, start: pd.Timestamp, label: str) -> dict:
    """One row of the Overview's recent-replays table: the team from `start` to the last candle."""
    seg = ind.loc[ind.index >= start]
    graph, df = run_backtest(seg, config_for(interval, analysts=team_analysts(team)), interval)
    s = graph.summary()
    return {
        "period": label,
        "interval": interval,
        "team": team,
        "team_label": TEAM_LABELS.get(team, team),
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
    }


def _recent_replays(indicators: dict[str, pd.DataFrame], teams: dict[str, str]) -> list[dict]:
    """The last 90 days, and the candles since the snapshot once there are enough of them.

    Recent data only: the unseen-test-window numbers come from the committed results.
    """
    rows = []
    for iv, ind in indicators.items():
        rows.append(backtest_row(ind, iv, teams[iv], period_start("90d", ind.index), "Last 90 days"))
        new_start = period_start("new", ind.index)
        if (ind.index >= new_start).sum() >= MIN_NEW_CANDLES:
            rows.append(backtest_row(ind, iv, teams[iv], new_start, "Since the snapshot"))
    return rows


def _main_point(summary: str) -> str:
    point = summary.split("Main point: ", 1)[-1].strip().rstrip(".")
    return point[:1].upper() + point[1:]


def now_summary(state: dict, team: str, conviction: float) -> dict:
    """The agent's current position in one line: its rating, BTC share and the strongest reason.

    The reason is the main point of the analyst with the largest confident score, plus which side leads the
    bull/bear debate, so a jury can read why without opening the pipeline. `conviction` is the smoothed
    conviction the rating is made from (the last candle's raw value can point the other way).
    """
    plan, decision = state["plan"], state["decision"]
    leaning = [r for r in state["reports"] if abs(r["score"]) * r["confidence"] > 0]
    strongest = max(leaning, key=lambda r: abs(r["score"]) * r["confidence"], default=None)
    debate = (
        "the debate is balanced"
        if abs(conviction) < BALANCED_DEBATE
        else f"{'bulls' if conviction > 0 else 'bears'} lead the debate ({conviction:+.2f})".replace("-", "\u2212")
    )
    why = f"{_main_point(strongest['summary'])}; {debate}." if strongest else f"No analyst has a signal; {debate}."
    return {
        "time": state["timestamp"],
        "rating": plan["rating"],
        "btc_share": decision["target_exposure"],
        "why": why,
        "team": team,
        "team_label": TEAM_LABELS.get(team, team),
    }


def current_freshness(overview: dict, now: pd.Timestamp | None = None) -> list[dict]:
    """Freshness of a built overview, aged to `now`: the overview is rebuilt only when new candles arrive,
    so a value computed at build time would keep saying "fresh" after the data stops coming."""
    data = overview["data"]
    fear_greed_last = pd.Timestamp(data["fear_greed_last"]) if data.get("fear_greed_last") else None
    teams = {iv: t["team"] for iv, t in overview["teams"].items()}
    return freshness(
        pd.Timestamp(data["last"]), fear_greed_last, overview["news"], teams, now or pd.Timestamp.now(tz="UTC")
    )


def _age_hours(last: pd.Timestamp, now: pd.Timestamp) -> float:
    return (now - last).total_seconds() / 3600


def freshness(
    last_candle: pd.Timestamp,
    fear_greed_last: pd.Timestamp | None,
    news: dict[str, dict],
    teams: dict[str, str],
    now: pd.Timestamp,
) -> list[dict]:
    """How old each input is, and what the analyst that reads it does when it is stale."""
    items = [
        {
            "name": "Prices",
            "last": last_candle.isoformat(),
            "state": "stale" if _age_hours(last_candle, now) > PRICE_STALE_HOURS else "ok",
            "note": "Last closed hourly candle from Binance.",
        }
    ]
    if fear_greed_last is None:
        items.append(
            {"name": "Fear & Greed", "last": None, "state": "off", "note": "No data: the sentiment analyst abstains."}
        )
    else:
        stale = _age_hours(fear_greed_last, now) > 24 * FEAR_GREED_STALE_DAYS
        items.append(
            {
                "name": "Fear & Greed",
                "last": fear_greed_last.isoformat(),
                "state": "stale" if stale else "ok",
                "note": "Daily market-mood index read by the sentiment analyst.",
            }
        )
    for iv, team in teams.items():
        scorer = TEAM_NEWS_SCORER.get(team)
        if scorer is None:
            continue
        st = news[scorer]
        if st["last_day"] is None:
            state, note = "off", "No news scores: the news analyst abstains."
        elif st["stale"]:
            day = pd.Timestamp(st["last_day"])
            state, note = "stale", f"Stale since {day.day} {day:%b %Y}: the news analyst abstains on newer candles."
        else:
            state, note = "ok", "Daily headline scores are up to date."
        items.append({"name": f"News ({iv} agent)", "last": st["last_day"], "state": state, "note": note})
    return items


def build_overview() -> dict[str, Any]:
    """Everything the Overview tab shows that depends on the current data (rebuilt when new candles arrive)."""
    hourly = update.load_latest("1h")
    close_d = update.load_latest("1D")["close"]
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

    # The 4h team's current view: warm up on recent candles, report the final state.
    graph, _ = run_backtest(
        indicators["4h"].iloc[-NOW_WARMUP_CANDLES:], config_for("4h", analysts=team_analysts(teams["4h"])), "4h"
    )
    now_state = graph.last_state.to_dict() if graph.last_state else None
    day_ago = last["close"].asof(last.index.max() - pd.Timedelta("24h"))
    last_candle = last.index.max()
    news = {scorer: news_status(table, scorer, last_candle) for scorer, table in scores.items()}
    fear_greed_last = sent["fear_greed"].index.max() if len(sent["fear_greed"]) else None

    return {
        "built_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data": {
            "snapshot_end": config.CUTOFF_DATE.isoformat(),
            "first": hourly.index.min().isoformat(),
            "last": last_candle.isoformat(),
            "new_candles": int((hourly.index > config.CUTOFF_DATE).sum()),  # the one count the header shows
            "fear_greed_last": fear_greed_last.isoformat() if fear_greed_last is not None else None,
            "last_price": float(last["close"].iloc[-1]),
            "change_24h_pct": float((last["close"].iloc[-1] / day_ago - 1) * 100) if day_ago else None,
        },
        "teams": {iv: team_card(team) for iv, team in teams.items()},
        "news": news,
        "price": _series(close_d),
        "fear_greed": _series(sent["fear_greed"], 0),
        "backtests": _recent_replays(indicators, teams),
        "now": now_summary(now_state, teams["4h"], graph.smoothed) if now_state else None,
        "now_missing": None
        if now_state
        else f"no 4-hour candles with indicators in {update.latest_path('4h').relative_to(config.PROJECT_ROOT)}",
        "agent_now": now_state,
    }

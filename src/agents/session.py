"""Background replay / live sessions of the agent graph, polled by the dashboard.

replay  walks through stored candles (snapshot + every synced Binance update) one by one.
        Periods: the new data since the frozen snapshot, the last N days, or the team's
        unseen test window. Indicators are computed on the full history, so the first
        candle of the period already has its 200-candle context.
live    polls Binance: the price every few seconds (wallet marked to market, stop-loss
        enforced intrabar) and the full agent pipeline each time a candle closes.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from typing import Any

import pandas as pd

from src import config as project_config
from src.agents import quant
from src.agents.config import config_for
from src.agents.graph import TradingAgentsGraph, buy_and_hold
from src.agents.market_data import WARMUP_BARS, attach_news, attach_sentiment, compute_indicators
from src.agents.news_sentiment import best_available, load_sentiment
from src.data import binance as binance_mod
from src.data import update
from src.evaluation import forward_test
from src.modeling.walk_forward import WINDOWS as MODEL_WINDOWS

logger = logging.getLogger(__name__)

REPLAY_INTERVALS = ("1h", "4h", "1D")
LIVE_INTERVALS = ("1m", "5m", "15m", "1h", "4h")
# "new": the candles after the frozen snapshot; "test": the models' unseen test window; else the last N days
PERIODS = {"new": None, "30d": 30, "90d": 90, "180d": 180, "365d": 365, "test": MODEL_WINDOWS["original"][0]}
NO_NEW_DATA_DAYS = 30  # "new" with nothing synced yet replays this many recent days instead
MIN_SPEED, MAX_SPEED = 0.2, 500.0  # replay candles per second
LIVE_CANDLES = 600  # candles fetched per live decision: SMA200 plus its warm-up, with room to spare
MAX_CONSECUTIVE_ERRORS = 5
KEEP_STATES = 600  # full decision states kept per session for the timeline (older ones are dropped)
QUANT_ABSTAINS = "Quant analyst abstains: the team's model is trained for 1h candles."


def period_start(period: str, index: pd.DatetimeIndex) -> pd.Timestamp:
    """First candle of a replay period; index is the stored candles (the "last N days" count back from its end)."""
    if period not in PERIODS:
        raise ValueError(f"period must be one of {list(PERIODS)}")
    if period == "new":
        return project_config.CUTOFF_DATE + pd.Timedelta(project_config.BASE_INTERVAL)
    if period == "test":
        return PERIODS["test"]
    return index.max() - pd.Timedelta(days=PERIODS[period])


def sentiment_series(live_ratio: bool = False, market=binance_mod) -> dict:
    """Funding and Fear & Greed as synced; live sessions also try the crowd long/short ratio (Binance keeps
    only 30 days of it, so it has no stored history)."""
    out = {"funding": update.load_funding(), "fear_greed": update.load_fear_greed(), "long_short": None}
    if live_ratio:
        try:
            out["long_short"] = market.fetch_long_short_ratio()["long_short_ratio"]
        except Exception as exc:  # optional
            logger.info("long/short ratio unavailable: %s", exc)
    return out


def lightgbm_available() -> bool:
    """LightGBM imports only where its OpenMP runtime (libgomp / libomp) is installed."""
    try:
        import lightgbm  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


def add_quant(ind: pd.DataFrame, cutoff: pd.Timestamp, hourly: pd.DataFrame | None = None, strict: bool = False) -> str:
    """Fill ind['p_up'] with the LightGBM probabilities (1h candles only). Returns a status note.

    The dashboard runs without the quant analyst when training fails; with strict=True
    (the reproducible evaluation) the error is raised instead.
    """
    if not strict and not lightgbm_available():
        ind["p_up"] = float("nan")
        return "quant analyst off: LightGBM could not be loaded on this server"
    try:
        hourly = update.load_latest("1h") if hourly is None else hourly
        feats = quant.hourly_features(hourly)
        model = quant.get_model(hourly, cutoff, feats)
        ind["p_up"] = model.p_up(feats).reindex(ind.index)
        return f"quant model trained on {model.n_train:,} candles before {model.cutoff:%Y-%m-%d}"
    except Exception as exc:
        if strict:
            raise
        logger.warning("Quant analyst unavailable: %s", exc)
        ind["p_up"] = float("nan")
        return f"quant analyst off ({type(exc).__name__})"


def news_scores(scorer: str) -> pd.DataFrame:
    """Frozen daily news scores, plus the forward-test days when that scorer has them (the lexicon)."""
    frozen = load_sentiment(scorer)
    if scorer != forward_test.NEWS_SCORER or not forward_test.SENTIMENT_FILE.exists():
        return frozen
    forward = pd.read_parquet(forward_test.SENTIMENT_FILE)
    return pd.concat([frozen, forward], ignore_index=True).drop_duplicates("day", keep="last")


# Sessions prepare their data one at a time: preparing (indicators over the full history, the quant features) is
# each session's memory peak, and a 512 MB host can't hold several at once.
_PREPARE_LOCK = threading.Lock()


class TradingSession:
    def __init__(
        self,
        mode: str = "replay",
        interval: str = "4h",
        period: str = "90d",
        speed: float = 20.0,
        cfg: dict | None = None,
        poll_seconds: float = 3.0,
        market=binance_mod,
        news_scorer: str | None = None,
    ) -> None:
        """news_scorer: whose daily news scores the news analyst reads (the selected team's); None = the best
        cached ones."""
        if mode not in ("replay", "live"):
            raise ValueError("mode must be 'replay' or 'live'")
        allowed = REPLAY_INTERVALS if mode == "replay" else LIVE_INTERVALS
        if interval not in allowed:
            raise ValueError(f"{mode} interval must be one of {list(allowed)}")
        if mode == "replay" and period not in PERIODS:
            raise ValueError(f"period must be one of {list(PERIODS)}")
        self.mode, self.interval, self.period = mode, interval, period
        self.speed = min(max(float(speed), MIN_SPEED), MAX_SPEED)
        self.poll_seconds = poll_seconds
        self.market = market
        self.graph = TradingAgentsGraph(config_for(interval, **(cfg or {})), interval)
        self.status, self.message, self.error = "starting", "Preparing data...", None
        self.total_steps: int | None = None
        self.history: list[dict] = []
        self.records: list[dict] = []
        self.states: OrderedDict[int, dict] = OrderedDict()
        self.notes: list[str] = []
        self.news_scorer = news_scorer
        self._news: tuple[str, pd.DataFrame] | None = None
        self.started_at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="agent-session")

    # ------------------------------------------------------------------ control
    def start(self) -> TradingSession:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self.status in ("starting", "running"):
            self.status, self.message = "stopped", "Stopped by user"

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def _run(self) -> None:
        try:
            (self._run_replay if self.mode == "replay" else self._run_live)()
        except Exception as exc:
            logger.exception("Session failed")
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"
            self.message = self.error

    # ------------------------------------------------------------------ recording
    def _decide(self, row: dict, ts) -> None:
        state = self.graph.propagate(row, ts)
        with self._lock:
            idx = len(self.records)
            d = state.decision
            self.records.append(
                {
                    "i": idx,
                    "timestamp": state.timestamp,
                    "price": state.price,
                    "is_decision": True,
                    "rating": state.plan.rating,
                    "conviction": state.plan.conviction,
                    "smoothed": self.graph.smoothed,
                    "action": d.action,
                    "approved": d.approved,
                    "target": d.target_exposure,
                    "previous": d.previous_exposure,
                    "exposure": self.graph.wallet.exposure(state.price),
                    "equity": self.graph.wallet.value(state.price),
                    "bh_equity": self._bh(state.price),
                    "reason": d.reasons[-1] if d.reasons else "",
                    "bull": state.plan.bull_strength,
                    "bear": state.plan.bear_strength,
                    "stop_loss": self.graph.ms.stop_loss,
                }
            )
            self.states[idx] = state.to_dict()
            while len(self.states) > KEEP_STATES:
                self.states.popitem(last=False)

    def _tick(self, price: float, ts) -> None:
        out = self.graph.mark(price, ts)
        with self._lock:
            self.records.append(
                {
                    "i": len(self.records),
                    "timestamp": pd.Timestamp(ts).isoformat(),
                    "price": price,
                    "is_decision": False,
                    "action": "SELL" if out["trade"] else "HOLD",
                    "reason": out["trade"]["reason"] if out["trade"] else "",
                    "exposure": self.graph.wallet.exposure(price),
                    "equity": self.graph.wallet.value(price),
                    "bh_equity": self._bh(price),
                    "stop_loss": self.graph.ms.stop_loss,
                }
            )

    def _bh(self, price: float) -> float:
        g = self.graph
        return buy_and_hold(g.cfg["initial_cash"], g.cfg["fee"], price, g.first_price or price)

    def _with_news(self, ind: pd.DataFrame) -> pd.DataFrame:
        """Attach the cached daily news scores; the news analyst abstains where there are none."""
        if "news" not in self.graph.cfg["analysts"]:
            return ind
        if self._news is None:  # the cache is a frozen file: read it once per session
            scorer = self.news_scorer or best_available()[0]
            self._news = scorer, news_scores(scorer)
        name, table = self._news
        note = (
            f"News analyst uses the {name} news scores (up to {pd.to_datetime(table['day']).max():%Y-%m-%d})."
            if len(table)
            else "News analyst abstains: no news scores yet (python -m src.agents.news_sentiment)."
        )
        if note not in self.notes:
            self.notes.append(note)
        return attach_news(ind, table)

    # ------------------------------------------------------------------ replay
    def _run_replay(self) -> None:
        with _PREPARE_LOCK:
            if self._stop.is_set():  # replaced or closed while it waited: never load anything
                return
            seg = self._prepare_replay()
        self._play(seg)

    def _prepare_replay(self) -> pd.DataFrame:
        """Candles, indicators, news and quant probabilities for the replay period (the memory-heavy part)."""
        bars = update.load_latest(self.interval).dropna(subset=["close"])
        start = period_start(self.period, bars.index)
        if self.period == "new" and (bars.index >= start).sum() < 2:
            start = bars.index.max() - pd.Timedelta(days=NO_NEW_DATA_DAYS)
            self.notes.append(
                f"No new candles synced yet - showing the last {NO_NEW_DATA_DAYS} days instead. "
                "Press 'Sync now' with internet access to download them."
            )
        sent = sentiment_series()
        ind = attach_sentiment(compute_indicators(bars), sent["funding"], sent["fear_greed"])
        ind = self._with_news(ind)
        if "quant" in self.graph.cfg["analysts"]:
            if self.interval == "1h":
                self.notes.append(add_quant(ind, start))
            else:
                self.notes.append(QUANT_ABSTAINS)
        seg = ind.loc[ind.index >= start]
        before = len(ind) - len(seg)
        if before < WARMUP_BARS:  # keep the first 200 candles as indicator warm-up
            seg = seg.iloc[WARMUP_BARS - before :]
        if seg.empty:
            raise ValueError("no candles in the selected period")
        return seg

    def _play(self, seg: pd.DataFrame) -> None:
        self.total_steps = len(seg)
        self.status = "running"
        self.message = (
            f"Replaying {len(seg):,} {self.interval} candles, {seg.index[0]:%Y-%m-%d %H:%M} -> "
            f"{seg.index[-1]:%Y-%m-%d %H:%M} UTC"
        )
        step = pd.Timedelta(self.interval)
        delay = 1.0 / self.speed
        for ts, row in zip(seg.index, seg.to_dict("records"), strict=True):
            if self._stop.is_set():
                return
            self._decide(row, ts + step)  # decided when the candle closes
            time.sleep(delay)
        self.status, self.message = "finished", f"Replay finished: {len(seg):,} candles traded."

    # ------------------------------------------------------------------ live
    def _closed_candles(self) -> pd.DataFrame:
        k = self.market.fetch_klines(self.interval, limit=LIVE_CANDLES)
        now = pd.Timestamp.now(tz="UTC")
        return k[k["close_time"] < now]

    def _live_indicators(self, candles: pd.DataFrame, sent: dict, quant_on: bool) -> pd.DataFrame:
        """The indicator table of the fetched candles, with sentiment, news and (1h only) the quant model."""
        ind = attach_sentiment(compute_indicators(candles), sent["funding"], sent["fear_greed"], sent["long_short"])
        ind = self._with_news(ind)
        if quant_on:
            # The model trains on the full stored history, topped up with the candles just fetched.
            stored = update.load_latest("1h")
            hourly = pd.concat([stored[candles.columns], candles])
            hourly = hourly[~hourly.index.duplicated(keep="last")].sort_index()
            note = add_quant(ind, candles.index.max(), hourly)
            if not self.notes or self.notes[-1] != note:
                self.notes.append(note)
        return ind

    def _run_live(self) -> None:
        errors, last_closed, sent = 0, None, None
        step = pd.Timedelta(binance_mod.INTERVAL_STEP[self.interval])
        quant_on = "quant" in self.graph.cfg["analysts"] and self.interval == "1h"
        if "quant" in self.graph.cfg["analysts"] and not quant_on:
            self.notes.append(QUANT_ABSTAINS)
        while not self._stop.is_set():
            try:
                now = pd.Timestamp.now(tz="UTC")
                if last_closed is None or now >= last_closed + 2 * step:
                    candles = self._closed_candles()
                    newest = candles.index.max()
                    if last_closed is None or newest > last_closed:
                        if sent is None or newest.minute == 0:  # sentiment changes hourly at most
                            sent = sentiment_series(live_ratio=True, market=self.market)
                        ind = self._live_indicators(candles, sent, quant_on)
                        if last_closed is None:
                            self.history = [
                                {"timestamp": (t + step).isoformat(), "price": float(c)}
                                for t, c in candles["close"].iloc[:-1].items()
                            ]
                        self._decide(ind.iloc[-1].to_dict(), newest + step)
                        last_closed = newest
                price = self.market.fetch_price()
                self._tick(price, pd.Timestamp.now(tz="UTC"))
                errors = 0
                self.status = "running"
                nxt = (last_closed + 2 * step) if last_closed is not None else now
                self.message = (
                    f"Live paper trading on Binance BTCUSDT {self.interval} candles - price every "
                    f"{self.poll_seconds:.0f}s, next agent decision after {nxt:%H:%M} UTC"
                )
            except Exception as exc:
                errors += 1
                self.message = f"Market data error ({errors}/{MAX_CONSECUTIVE_ERRORS}): {exc}"
                logger.warning(self.message)
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    self.status, self.error = "error", self.message
                    return
            self._stop.wait(self.poll_seconds)

    # ------------------------------------------------------------------ state for the dashboard
    def snapshot(self, since: int = 0) -> dict[str, Any]:
        with self._lock:
            records = self.records[since:]
            n = len(self.records)
            last_decision = max(self.states) if self.states else None
            latest_state = self.states[last_decision] if last_decision is not None and since <= last_decision else None
            summary = self.graph.summary(self.records[-1]["price"] if self.records else None)
        return {
            "mode": self.mode,
            "interval": self.interval,
            "period": self.period,
            "speed": self.speed,
            "status": self.status,
            "message": self.message,
            "error": self.error,
            "notes": self.notes,
            "started_at": self.started_at,
            "total_steps": self.total_steps,
            "next_index": n,
            "records": records,
            "summary": summary,
            "config": self.graph.cfg,
            "latest_state": latest_state,
            "latest_state_index": last_decision,
            "history": self.history if since == 0 else [],
        }

    def state_at(self, i: int) -> dict | None:
        with self._lock:
            return self.states.get(i)

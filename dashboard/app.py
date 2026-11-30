"""Admin dashboard: project charts, live data sync and the rule-based multi-agent trader.

Run from the project root:
    python -m dashboard            # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import dataclasses
import logging
import math
import os
import re
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dashboard.results import LLM_RESULTS_DIR, default_teams, evaluation_summary, final_pick_replay
from src import config
from src.agents.config import DEFAULT_CONFIG, INTERVAL_PRESETS
from src.agents.news_sentiment import best_available
from src.agents.overview import build_overview, current_freshness, news_status
from src.agents.session import (
    LIVE_INTERVALS,
    MAX_SPEED,
    NO_NEW_DATA_DAYS,
    PERIODS,
    REPLAY_INTERVALS,
    TradingSession,
    news_scores,
    period_start,
)
from src.data import binance, update
from src.evaluation import forward_test
from src.evaluation.agent_experiments import RESULTS_DIR

logger = logging.getLogger("dashboard")
STATIC_DIR = Path(__file__).parent / "static"
SYNC_EVERY = float(os.getenv("BTC_SYNC_EVERY", "300"))
SYNC_ENABLED = os.getenv("BTC_SYNC", "1") != "0"
# A public demo (the Docker image) is read-only: no visitor can start a Binance download that changes the
# data every other visitor sees.
SYNC_ALLOWED = os.getenv("BTC_ALLOW_SYNC", "1") != "0"
STARTED_AT = pd.Timestamp.now(tz="UTC")  # failures of sync attempts made before this are not this server's
LIVE_OFF = "Live mode runs locally; this demo uses Replay"  # the read-only demo has no Live sessions either
PREVIEW_POINTS = 1500  # price points sent for the chart before Start: smooth at any width, small to send
LIVE_PREVIEW = pd.Timedelta(days=7)  # stored history shown before a Live session
GZIP_MIN_BYTES = 2048  # compress larger answers: the final-pick replay is ~0.5 MB of JSON, ~5x smaller gzipped


CODE_SUFFIXES = (".py", ".js", ".css", ".html")


def files_fingerprint(roots: tuple[Path, ...], suffixes: tuple[str, ...]) -> tuple:
    """(path, modified time, size) of every file under `roots` with one of `suffixes`: changes when any of them does."""
    out = []
    for f in (f for root in roots for f in root.rglob("*") if f.suffix in suffixes):
        try:
            st = f.stat()
        except OSError:  # removed while a pull or an editor's save swaps it: the next call sees the new state
            continue
        out.append((str(f), st.st_mtime_ns, st.st_size))
    return tuple(sorted(out))


def code_fingerprint(roots: tuple[Path, ...] = (Path(__file__).parent, config.PROJECT_ROOT / "src")) -> tuple:
    """(path, modified time, size) of every source and page file the server serves or runs.

    The server keeps the Python it imported at startup but serves dashboard/static from disk on every request, so
    after a `git pull` or a branch switch an old server sends new pages to an API they no longer match. Comparing
    this with the startup value lets the page say "restart the server" instead of rendering half-empty.
    """
    return files_fingerprint(roots, CODE_SUFFIXES)


STARTUP_CODE = code_fingerprint()


def _clean(obj: Any) -> Any:
    """JSON can't carry NaN/inf; send null instead."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item"):  # numpy scalar
        return _clean(obj.item())
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def ok(payload: Any) -> JSONResponse:
    """A JSON response with NaN/inf as null and timestamps as ISO strings."""
    return JSONResponse(_clean(payload))


# ---------------------------------------------------------------- overview (rebuilt when data changes)
_overview: dict[str, Any] = {"status": "loading"}
_overview_lock = threading.Lock()
_data_ready = threading.Event()  # set once the startup seeding is done: sessions read the files it writes
DATA_READY_TIMEOUT = 60.0  # seconds a session start waits for the startup seeding


def _seed_offline_data() -> None:
    """Rebuild the frozen October-November data from committed files on a fresh disk.

    A host with an ephemeral disk (Render, a new clone) starts with the snapshot only; seeding at startup, in a
    background thread, keeps the port binding instant and needs no build step. It does nothing once data/live
    exists.
    """
    try:
        added = forward_test.seed_live_data()
        if added:
            logger.info("Seeded %d forward-test candles", added)
    except Exception:
        logger.exception("Could not seed the forward-test data: the dashboard shows the snapshot only")


def _load_overview() -> None:
    global _overview
    if not _overview_lock.acquire(blocking=False):
        return  # a rebuild is already running
    try:
        _overview = {"status": "ready", **build_overview()}
    except Exception as exc:
        logger.exception("Overview failed")
        _overview = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        _overview_lock.release()


_evaluation_cache: tuple[tuple, dict[str, Any]] | None = None  # (results fingerprint, summary)


def _evaluation() -> dict[str, Any]:
    """The committed results, read on request: they depend on no session and no overview build.

    Re-read whenever a results file changes (a `make agent` run), cached otherwise. A file that cannot be read costs
    only this section, and the error is not cached: the next request reads again.
    """
    global _evaluation_cache
    key = files_fingerprint((RESULTS_DIR, LLM_RESULTS_DIR), (".csv", ".json", ".parquet"))
    if _evaluation_cache and _evaluation_cache[0] == key:
        return _evaluation_cache[1]
    try:
        summary = evaluation_summary()
    except Exception as exc:
        logger.exception("Evaluation results unreadable")
        return {"error": f"{type(exc).__name__}: {exc}"}
    _evaluation_cache = (key, summary)
    return summary


def _rebuild_overview() -> None:
    """Mark the overview as rebuilding first, so a page polling after Retry never reads the old error."""
    global _overview
    if _overview.get("status") != "ready":
        _overview = {"status": "loading"}
    threading.Thread(target=_load_overview, daemon=True).start()


updater = update.BackgroundUpdater(every=SYNC_EVERY)
updater.on_new_data(lambda _status: _rebuild_overview())
# One trading session per visitor (browser tab), so two people never stop or replace each other's session. Each
# session holds its candles and decisions in memory: past the cap, the one polled least recently is closed.
MAX_SESSIONS = max(1, int(os.getenv("BTC_MAX_SESSIONS", "3")))
SHARED_VISITOR = "shared"  # requests without a visitor id (scripts, curl, the tests) share one session
VISITOR_ID = re.compile(r"[A-Za-z0-9-]{8,64}")
MAX_CASH = 1e9  # a starting wallet above this is a typo, not a test
STATUS_ONLY = 10**9  # a `since` past every record: the snapshot carries the status and summary, no records


class Sessions:
    """visitor id -> TradingSession, least recently used first."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._by_visitor: OrderedDict[str, TradingSession] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, visitor: str) -> TradingSession | None:
        with self._lock:
            session = self._by_visitor.get(visitor)
            if session is not None:
                self._by_visitor.move_to_end(visitor)
            return session

    def replace(self, visitor: str, make) -> TradingSession:
        """Start the visitor's new session, then stop their old one and close others past the cap.

        make() runs first, so a request it rejects (ValueError) leaves every session as it was. Finished
        sessions are closed before running ones, the least recently polled first.
        """
        with self._lock:
            session = make()
            old = self._by_visitor.pop(visitor, None)
            if old is not None:
                old.stop()
            while len(self._by_visitor) >= self.limit:
                self._by_visitor.pop(self._eviction_candidate()).stop()
            self._by_visitor[visitor] = session
            return session

    def _eviction_candidate(self) -> str:
        done = [v for v, s in self._by_visitor.items() if s.status not in ("starting", "running")]
        return done[0] if done else next(iter(self._by_visitor))

    def stop_all(self) -> None:
        with self._lock:
            for session in self._by_visitor.values():
                session.stop()


_sessions = Sessions(MAX_SESSIONS)


def visitor_id(x_visitor: str | None) -> str:
    """The page sends a random id per browser tab; anything else falls back to the shared session."""
    return x_visitor if x_visitor and VISITOR_ID.fullmatch(x_visitor) else SHARED_VISITOR


def _startup() -> None:
    """Seed, then sync and build the overview: the background sync must never run while the seed writes the
    same data/live/ and cleaned-candle files."""
    _seed_offline_data()
    _data_ready.set()
    if SYNC_ENABLED:
        updater.start()
    _load_overview()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_startup, daemon=True).start()
    yield
    updater.stop()
    _sessions.stop_all()


app = FastAPI(title="BTC Multi-Agent Trader", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
# The notebooks' exported figures, shown on the Process tab (read-only).
if config.FIGURES_DIR.is_dir():
    app.mount("/figures", StaticFiles(directory=config.FIGURES_DIR), name="figures")
app.add_middleware(GZipMiddleware, minimum_size=GZIP_MIN_BYTES)


@app.middleware("http")
async def revalidate_page_files(request, call_next):
    """The page and its scripts are rechecked on every load (a 304 when unchanged).

    Without this, a browser may keep yesterday's scripts under today's page: a section the old script doesn't know
    then stays silently empty.
    """
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/overview")
def overview() -> JSONResponse:
    snapshot = _overview  # one read: a rebuild may swap it meanwhile
    if snapshot.get("status") != "ready":
        return ok({**snapshot, "evaluation": _evaluation()})  # the verdict needs no build: show it while one runs
    return ok({**snapshot, "freshness": current_freshness(snapshot), "evaluation": _evaluation()})


_replay_cache: tuple[tuple, dict | None] | None = None


@app.get("/api/final-pick/replay")
def final_pick_replay_data() -> JSONResponse:
    """The final pick's cached decisions, hour by hour, for the Overview's replay. Re-read when its files change."""
    global _replay_cache
    key = files_fingerprint((LLM_RESULTS_DIR,), (".csv",))
    if not (_replay_cache and _replay_cache[0] == key):
        _replay_cache = (key, final_pick_replay())
    if _replay_cache[1] is None:
        raise HTTPException(404, "no reports/results/llm_agent/ decisions for the final pick: run make llm")
    return ok(_replay_cache[1])


@app.post("/api/overview/refresh")
def refresh_overview() -> JSONResponse:
    _rebuild_overview()
    return ok({"status": "loading"})


# ---------------------------------------------------------------- data sync
@app.get("/api/data/status")
def data_status() -> JSONResponse:
    st = updater.status if SYNC_ENABLED else _own_failures_only(update.read_status())
    return ok(
        {
            **st.__dict__,
            "syncing": updater.running,
            "auto_sync": SYNC_ENABLED,
            "sync_allowed": SYNC_ALLOWED,
            "every_seconds": SYNC_EVERY,
            # True when the code on disk is not the code this process runs: the page asks for a restart.
            "code_changed": code_fingerprint() != STARTUP_CODE,
        }
    )


def _own_failures_only(st: update.SyncStatus) -> update.SyncStatus:
    """With auto-sync off, data/live/status.json may hold another process's failed sync (a second server, an old
    one still running): this server reports a failure only for an attempt it made itself, i.e. a "Sync now"."""
    attempted = pd.Timestamp(st.last_attempt) if st.last_attempt else None
    if st.ok or (attempted is not None and attempted >= STARTED_AT):
        return st
    return dataclasses.replace(st, ok=True, error=None)


@app.post("/api/data/sync")
def data_sync() -> JSONResponse:
    if not SYNC_ALLOWED:
        raise HTTPException(403, "Data sync is disabled on this server: it shows the stored data only")
    if SYNC_ENABLED:
        updater.sync_now()
        return ok({"started": True})
    status = update.sync()
    if status.added:
        _rebuild_overview()
    return ok({"started": True, **status.__dict__})


# ---------------------------------------------------------------- agent sessions
class StartRequest(BaseModel):
    mode: Literal["replay", "live"] = "replay"
    interval: Literal["1m", "5m", "15m", "1h", "4h", "1D"] = "4h"
    period: Literal["new", "30d", "90d", "180d", "365d", "test"] = "90d"
    speed: float = Field(20.0, gt=0, le=MAX_SPEED)
    initial_cash: float = Field(1000.0, gt=0, le=MAX_CASH)
    risk_profile: Literal["aggressive", "neutral", "conservative"] = "neutral"
    # None = the team selected for this candle size (what the page ticks by default)
    analysts: list[Literal["trend", "momentum", "volatility", "volume", "sentiment", "quant", "news"]] | None = Field(
        None, min_length=1
    )
    max_debate_rounds: int = Field(2, ge=1, le=4)
    max_risk_rounds: int = Field(1, ge=1, le=3)


@app.get("/api/agents/config")
def agents_config() -> JSONResponse:
    teams = default_teams(REPLAY_INTERVALS + LIVE_INTERVALS)
    last_candle = pd.Timestamp(update.read_status().last_candle or config.CUTOFF_DATE)
    scorers = {iv: team["news_scorer"] or best_available()[0] for iv, team in teams.items()}
    status = {s: news_status(news_scores(s), s, last_candle) for s in set(scorers.values())}
    return ok(
        {
            "news": {iv: status[s] for iv, s in scorers.items()},  # what each candle size's news analyst reads
            "defaults": DEFAULT_CONFIG,
            "default_teams": teams,
            "interval_presets": INTERVAL_PRESETS,
            "replay_intervals": REPLAY_INTERVALS,
            "live_intervals": LIVE_INTERVALS,
            "periods": list(PERIODS),
            "live_allowed": SYNC_ALLOWED,  # a read-only demo (Render) runs Replay only
        }
    )


@app.post("/api/session/start")
def start_session(req: StartRequest, x_visitor: str | None = Header(default=None)) -> JSONResponse:
    if req.mode == "live" and not SYNC_ALLOWED:
        raise HTTPException(403, LIVE_OFF)
    if not _data_ready.wait(DATA_READY_TIMEOUT):
        raise HTTPException(503, "The stored data is still being prepared: try again in a few seconds")
    team = default_teams([req.interval])[req.interval]
    cfg = {
        "initial_cash": req.initial_cash,
        "risk_profile": req.risk_profile,
        "analysts": list(req.analysts or team["analysts"]),
        "max_debate_rounds": req.max_debate_rounds,
        "max_risk_rounds": req.max_risk_rounds,
    }

    def make() -> TradingSession:
        return TradingSession(
            mode=req.mode,
            interval=req.interval,
            period=req.period,
            speed=req.speed,
            cfg=cfg,
            news_scorer=team["news_scorer"],
        ).start()

    try:
        session = _sessions.replace(visitor_id(x_visitor), make)
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc
    return ok(session.snapshot())


@app.post("/api/session/stop")
def stop_session(x_visitor: str | None = Header(default=None)) -> JSONResponse:
    if (session := _sessions.get(visitor_id(x_visitor))) is None:
        raise HTTPException(404, "no session")
    session.stop()
    return ok(session.snapshot(since=STATUS_ONLY))


@app.get("/api/session/state")
def session_state(since: int = 0, x_visitor: str | None = Header(default=None)) -> JSONResponse:
    if (session := _sessions.get(visitor_id(x_visitor))) is None:
        return ok({"status": "idle"})
    return ok(session.snapshot(since=max(since, 0)))


@app.get("/api/session/step/{i}")
def session_step(i: int, x_visitor: str | None = Header(default=None)) -> JSONResponse:
    session = _sessions.get(visitor_id(x_visitor))
    if session is None or (state := session.state_at(i)) is None:
        raise HTTPException(404, "no stored state for this step")
    return ok(state)


def _latest_close() -> tuple[pd.Timestamp, float]:
    """The last closed hourly candle and its price: the same value the Overview and the header show."""
    hourly = update.load_latest("1h")["close"].dropna()
    return hourly.index.max(), float(hourly.iloc[-1])


@app.get("/api/market/history")
def market_history(
    mode: Literal["replay", "live"] = "replay", interval: str = "4h", period: str = "90d"
) -> JSONResponse:
    """The stored price a session of these settings starts from, for the trading chart before Start.

    Replay: the closes of the candles it will trade. Live: the last days of stored hourly closes (the 1-15 minute
    candles are never stored). Thinned to PREVIEW_POINTS; `last_price` is the latest stored price.
    """
    if mode == "replay" and interval not in REPLAY_INTERVALS:
        raise HTTPException(400, f"replay interval must be one of {list(REPLAY_INTERVALS)}")
    if not _data_ready.wait(DATA_READY_TIMEOUT):  # a fresh disk is still being seeded: its files are incomplete
        raise HTTPException(503, "The stored data is still being prepared: try again in a few seconds")
    stored = interval if mode == "replay" else "1h"
    close = update.load_latest(stored)["close"].dropna()
    try:
        start = period_start(period, close.index) if mode == "replay" else close.index.max() - LIVE_PREVIEW
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if mode == "replay" and period == "new" and (close.index >= start).sum() < 2:  # as the replay itself falls back
        start = close.index.max() - pd.Timedelta(days=NO_NEW_DATA_DAYS)
    close = close.loc[close.index >= start]
    step = max(1, -(-len(close) // PREVIEW_POINTS))
    close = close.iloc[sorted({*range(0, len(close), step), len(close) - 1})]  # thinned, always ending on the newest
    last, last_price = _latest_close()
    return ok(
        {
            "interval": stored,
            "prices": [{"timestamp": t.isoformat(), "price": float(v)} for t, v in close.items()],
            "last": last.isoformat(),
            "last_price": last_price,
        }
    )


@app.get("/api/market/price")
def market_price() -> JSONResponse:
    try:
        return ok({"price": binance.fetch_price()})
    except binance.MarketDataError as exc:
        raise HTTPException(503, str(exc)) from exc

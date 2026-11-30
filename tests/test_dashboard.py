"""End-to-end: replay and live sessions and the dashboard API (needs the raw snapshot in data/raw)."""

import os
import time
from pathlib import Path

import pandas as pd
import pytest

from src import config

pytestmark = pytest.mark.skipif(not any(config.RAW_DIR.glob("*.parquet")), reason="no raw snapshot")
os.environ["BTC_SYNC"] = "0"  # never hit the network from the test suite


def test_replay_session_runs_the_whole_period():
    from src.agents.session import TradingSession

    s = TradingSession(
        mode="replay",
        interval="1D",
        period="365d",
        speed=500,
        cfg={"analysts": ["trend", "momentum", "volatility", "volume"]},
    ).start()
    s.join(timeout=120)
    st = s.snapshot()
    assert st["status"] == "finished", st["message"]
    assert st["next_index"] == st["total_steps"] > 300
    assert st["latest_state"]["plan"]["debate"] and st["latest_state"]["risk_views"]
    assert s.state_at(0)["decision"]["action"] in ("BUY", "SELL", "HOLD")


def test_live_session_with_a_fake_exchange():
    from src.agents.session import TradingSession
    from src.data import update

    h = update.load_latest("1h").dropna(subset=["close"]).iloc[-600:].copy()
    cols = [c for c in h.columns if c not in ("is_missing", "filled")]
    now = pd.Timestamp.now(tz="UTC").floor("min")
    h = h[cols]
    h.index = pd.date_range(end=now, periods=len(h), freq="1min", tz="UTC")
    h["close_time"] = h.index + pd.Timedelta("1min") - pd.Timedelta("1ms")

    class FakeExchange:
        @staticmethod
        def fetch_klines(interval, limit=600):
            return h

        @staticmethod
        def fetch_price():
            return float(h["close"].iloc[-1])

        @staticmethod
        def fetch_long_short_ratio():
            raise RuntimeError("not in tests")

    s = TradingSession(
        mode="live",
        interval="1m",
        poll_seconds=0.05,
        market=FakeExchange,
        cfg={"analysts": ["trend", "momentum", "volume"]},
    ).start()
    deadline = time.time() + 60
    while time.time() < deadline and s.snapshot()["next_index"] < 5:
        time.sleep(0.1)
    s.stop()
    st = s.snapshot()
    assert st["error"] is None, st["message"]
    assert any(r["is_decision"] for r in st["records"]) and any(not r["is_decision"] for r in st["records"])
    assert len(st["history"]) == len(h) - 2  # closed candles before the decision candle


def test_dashboard_api_smoke():
    from fastapi.testclient import TestClient

    from dashboard.app import app

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        deadline = time.time() + 150
        while client.get("/api/overview").json()["status"] == "loading" and time.time() < deadline:
            time.sleep(0.5)
        ov = client.get("/api/overview").json()
        assert ov["status"] == "ready", ov
        assert ov["backtests"] and ov["agent_now"]["plan"]["rating"] and len(ov["price"]) > 3000
        assert ov["now"]["why"] and ov["freshness"][0]["name"] == "Prices"
        assert ov["evaluation"]["verdict"] and ov["built_at"]
        assert set(ov["news"]) == {t["news_scorer"] for t in ov["teams"].values() if t["news_scorer"]}
        assert {row["team"] for row in ov["backtests"]} == {ov["teams"][iv]["team"] for iv in ov["teams"]}
        assert client.get("/api/agents/config").json()["news"]["4h"]["scorer"] == "lexicon"  # the 4h team's scorer
        assert "last_candle" in client.get("/api/data/status").json()

        r = client.post(
            "/api/session/start",
            json={"mode": "replay", "interval": "1D", "period": "90d", "speed": 500, "analysts": ["trend", "momentum"]},
        )
        assert r.status_code == 200, r.text
        time.sleep(2)
        st = client.get("/api/session/state?since=0").json()
        assert st["next_index"] > 0 and st["records"]
        assert "previous" in next(r for r in st["records"] if r["is_decision"])  # the timeline's "from" share
        assert client.get("/api/session/step/0").status_code == 200
        assert client.post("/api/session/stop").status_code == 200
        bad = client.post("/api/session/start", json={"mode": "replay", "interval": "1m"})
        assert bad.status_code == 400
        assert client.post("/api/session/start", json={"analysts": []}).status_code == 422
        other = {"X-Visitor": "another-visitor-0001"}
        assert client.get("/api/session/state", headers=other).json() == {"status": "idle"}  # not the shared one


def test_market_price_is_a_503_when_binance_is_unreachable(monkeypatch):
    from fastapi.testclient import TestClient

    from dashboard.app import app
    from src.data import binance

    def unreachable():
        raise binance.MarketDataError("network down")

    monkeypatch.setattr(binance, "fetch_price", unreachable)
    with TestClient(app) as client:
        r = client.get("/api/market/price")
        assert r.status_code == 503 and "network down" in r.text
        assert client.get("/").status_code == 200  # the page itself still loads


def test_retry_after_a_failed_overview_reports_loading_not_the_old_error(monkeypatch):
    import dashboard.app as dash

    monkeypatch.setattr(dash, "_overview", {"status": "error", "error": "boom"})
    monkeypatch.setattr(dash.threading, "Thread", lambda **_kw: type("T", (), {"start": lambda self: None})())
    dash._rebuild_overview()
    assert dash._overview == {"status": "loading"}


def test_a_read_only_server_refuses_to_sync(monkeypatch):
    from fastapi.testclient import TestClient

    import dashboard.app as dash
    from src.data import update

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("sync must not run on a read-only server")

    monkeypatch.setattr(dash, "SYNC_ALLOWED", False)
    monkeypatch.setattr(update, "sync", must_not_run)
    with TestClient(dash.app) as client:
        assert client.post("/api/data/sync").status_code == 403
        assert client.get("/api/data/status").json()["sync_allowed"] is False


class _FakeSession:
    def __init__(self, name: str) -> None:
        self.name, self.stopped, self.status = name, False, "running"

    def stop(self) -> None:
        self.stopped = True


def test_each_visitor_keeps_their_own_session():
    """One visitor starting or stopping a replay never touches another visitor's session."""
    from dashboard.app import Sessions

    sessions = Sessions(limit=3)
    a = sessions.replace("visitor-a", lambda: _FakeSession("a 1h"))
    b = sessions.replace("visitor-b", lambda: _FakeSession("b 4h"))
    assert sessions.get("visitor-a") is a and sessions.get("visitor-b") is b and not a.stopped
    a2 = sessions.replace("visitor-a", lambda: _FakeSession("a 4h"))  # a restarts: only a's old session stops
    assert a.stopped and not b.stopped and sessions.get("visitor-a") is a2


def test_past_the_cap_the_least_recently_polled_session_closes():
    from dashboard.app import Sessions

    sessions = Sessions(limit=2)
    old = sessions.replace("visitor-a", lambda: _FakeSession("a"))
    sessions.replace("visitor-b", lambda: _FakeSession("b"))
    sessions.get("visitor-a")  # a polls, so b is now the least recently used
    sessions.replace("visitor-c", lambda: _FakeSession("c"))
    assert sessions.get("visitor-b") is None and sessions.get("visitor-a") is old and not old.stopped


def test_a_visitor_id_must_look_like_one():
    from dashboard.app import SHARED_VISITOR, visitor_id

    assert visitor_id("3f2b9c1e-0d4a-4b7e-9a51-2c6f8e0b1d37") == "3f2b9c1e-0d4a-4b7e-9a51-2c6f8e0b1d37"
    assert visitor_id(None) == visitor_id("x;rm") == visitor_id("a" * 65) == SHARED_VISITOR


def test_a_new_session_starts_with_the_selected_team_and_no_quant_model():
    from dashboard.results import default_teams
    from src.evaluation.agent_experiments import load_selection

    teams = default_teams(("1m", "1h", "4h", "1D"))
    for iv, name in load_selection()["team"].items():
        assert teams[iv]["team"] == name and teams[iv]["selected"]
        assert "quant" not in teams[iv]["analysts"]  # so the default demo never trains the LightGBM model
    assert teams["1m"] == {**teams["1m"], "team": "core", "selected": False, "news_scorer": None}


def test_a_rejected_start_leaves_every_session_running():
    from dashboard.app import Sessions

    sessions = Sessions(limit=1)
    running = sessions.replace("visitor-a", lambda: _FakeSession("a"))

    def invalid():
        raise ValueError("replay interval must be one of ['1h', '4h', '1D']")

    with pytest.raises(ValueError):
        sessions.replace("visitor-b", invalid)
    with pytest.raises(ValueError):
        sessions.replace("visitor-a", invalid)
    assert sessions.get("visitor-a") is running and not running.stopped


def test_finished_sessions_close_before_running_ones():
    from dashboard.app import Sessions

    sessions = Sessions(limit=2)
    running = sessions.replace("visitor-a", lambda: _FakeSession("a"))
    running.status = "running"
    done = sessions.replace("visitor-b", lambda: _FakeSession("b"))
    done.status = "finished"
    sessions.get("visitor-b")  # b polled more recently, but it is finished
    sessions.replace("visitor-c", lambda: _FakeSession("c"))
    assert sessions.get("visitor-b") is None and sessions.get("visitor-a") is running


def test_the_4h_team_reads_the_word_list_scores_with_the_forward_days():
    """The selected 4h team was evaluated on lexicon scores: a session must not swap in the LLM ones."""
    from dashboard.results import default_teams
    from src.agents.session import news_scores

    assert default_teams(["4h"])["4h"]["news_scorer"] == "lexicon"
    lexicon = news_scores("lexicon")
    assert pd.to_datetime(lexicon["day"]).max() >= pd.Timestamp("2026-11-01", tz="UTC")  # covers the "new" replay


def test_a_session_stopped_while_waiting_to_prepare_loads_nothing(monkeypatch):
    """Sessions prepare one at a time (the memory peak); one replaced while it waits must not prepare at all."""
    from src.agents import session

    prepared = []
    monkeypatch.setattr(session.TradingSession, "_prepare_replay", lambda self: prepared.append(self))
    with session._PREPARE_LOCK:  # another session is preparing
        waiting = session.TradingSession(mode="replay", interval="4h", period="new").start()
        waiting.stop()
    waiting.join(timeout=10)
    assert prepared == [] and waiting.snapshot()["status"] == "stopped"


CHART_FIELDS = ("agent_sharpe", "bh_sharpe", "sma_sharpe", "agent_max_dd", "bh_max_dd", "sma_max_dd")


def test_the_final_pick_matches_its_committed_metrics():
    # The Overview's headline result is docs/15's final pick, read from the files `run_llm_agent.py evaluate` wrote;
    # its wallet is redrawn from the cached decisions and must end where metrics.csv says.
    from dashboard import results

    fp = results.final_pick()
    assert fp is not None
    m = pd.read_csv(results.LLM_RESULTS_DIR / f"metrics_{results.FINAL_PICK['tag']}.csv").set_index("strategy")
    row = m.loc[results.FINAL_PICK["strategy"]]
    assert (fp["model"], fp["interval"], fp["window"]) == ("Inkling-2-Mini", "1h", "test")
    assert fp["sharpe"] == pytest.approx(row["sharpe"]) and fp["trades"] == row["trades"]
    assert fp["curves"]["agent"][-1]["v"] == pytest.approx(1000 * (1 + row["total_return"]), abs=0.01)
    bh = next(r for r in fp["rivals"] if r["key"] == "buy_and_hold")
    assert fp["passed"] and fp["sharpe"] > bh["sharpe"] and bh["p_value"] < 0.05


def test_the_final_pick_is_none_without_its_files(tmp_path):
    from dashboard import results

    assert results.final_pick(tmp_path) is None


def test_overview_has_the_verdict_and_chart_data_for_a_fresh_visitor():
    # What the Overview's verdict cards and its Sharpe / worst-loss charts read, asked for by a page that has
    # never started a session and sends no visitor id (a new jury member's first load).
    from fastapi.testclient import TestClient

    from dashboard.app import app

    with TestClient(app) as client:
        deadline = time.time() + 150
        while (ov := client.get("/api/overview").json())["status"] == "loading" and time.time() < deadline:
            time.sleep(0.5)
        assert ov["status"] == "ready", ov
        ev = ov["evaluation"]
        assert "error" not in ev, ev.get("error")
        assert [row["interval"] for row in ev["verdict"]] == ["1h", "4h", "1D"]
        for row in ev["verdict"]:
            assert row["headline"] and row["team_label"]
            assert all(row[field] is not None for field in CHART_FIELDS), row
        assert ev["headline"]["title"]
        assert all(len(ev["test_curves_4h"][key]) > 10 for key in ("agent", "bh", "sma"))
        assert ev["final_pick"]["model"] == "Inkling-2-Mini" and len(ev["final_pick"]["curves"]["agent"]) > 10
        assert ov["now"]["rating"] and ov["now"]["why"]


def test_data_status_says_sync_is_off_and_the_code_is_current():
    from fastapi.testclient import TestClient

    from dashboard.app import app

    with TestClient(app) as client:
        st = client.get("/api/data/status").json()
    assert st["auto_sync"] is False  # the page shows "live sync off", not an error
    assert st["code_changed"] is False


def test_the_code_fingerprint_changes_when_a_served_file_changes(tmp_path):
    from dashboard.app import code_fingerprint

    page = tmp_path / "overview.js"
    page.write_text("old")
    before = code_fingerprint((tmp_path,))
    page.write_text("new page")
    assert code_fingerprint((tmp_path,)) != before
    (tmp_path / "notes.txt").write_text("not code")
    assert code_fingerprint((tmp_path,)) == code_fingerprint((tmp_path,))


def test_a_selected_team_the_code_no_longer_defines_falls_back_to_the_rules(monkeypatch):
    from dashboard import results
    from src.agents import overview

    monkeypatch.setattr(
        overview, "load_selection", lambda: {"team": {"4h": "hybrid_lexicon", "1D": "team_since_removed"}}
    )
    teams = results.default_teams(["4h", "1D"])
    assert teams["4h"]["team"] == "hybrid_lexicon" and teams["4h"]["selected"] is True
    assert teams["1D"]["team"] == overview.FALLBACK_TEAM and teams["1D"]["selected"] is False
    assert overview.selected_teams(("1D",)) == {"1D": overview.FALLBACK_TEAM}


def test_the_code_fingerprint_skips_a_file_that_vanishes_mid_walk(tmp_path):
    from dashboard.app import code_fingerprint

    (tmp_path / "kept.py").write_text("x = 1")
    (tmp_path / "gone.py").symlink_to(tmp_path / "no_such_file.py")  # listed by the walk, fails on stat
    assert [Path(p).name for p, *_ in code_fingerprint((tmp_path,))] == ["kept.py"]


def test_an_unreadable_results_file_heals_on_the_next_request(monkeypatch):
    from dashboard import app as dash

    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("half-written metrics.csv")
        return {"verdict": [{"interval": "4h"}]}

    monkeypatch.setattr(dash, "evaluation_summary", flaky)
    monkeypatch.setattr(dash, "_evaluation_cache", None)
    assert "half-written" in dash._evaluation()["error"]  # an error is never cached
    assert dash._evaluation()["verdict"] and dash._evaluation()["verdict"] and len(calls) == 2  # then cached


def test_the_verdict_is_served_while_the_overview_is_still_building(monkeypatch):
    from fastapi.testclient import TestClient

    from dashboard import app as dash

    monkeypatch.setattr(dash, "_overview", {"status": "loading"})
    body = TestClient(dash.app).get("/api/overview").json()
    assert body["status"] == "loading" and len(body["evaluation"]["verdict"]) == 3


def test_market_history_gives_the_replay_period_and_the_latest_price():
    from fastapi.testclient import TestClient

    from dashboard import app as dash

    client = TestClient(dash.app)
    h = client.get("/api/market/history", params={"interval": "4h", "period": "30d"}).json()
    assert h["interval"] == "4h" and 150 <= len(h["prices"]) <= dash.PREVIEW_POINTS
    from src.data import update

    assert h["last_price"] == float(update.load_latest("1h")["close"].dropna().iloc[-1])  # what the Overview shows
    assert h["prices"][0]["price"] > 1000
    live = client.get("/api/market/history", params={"mode": "live", "interval": "5m"}).json()
    assert live["interval"] == "1h" and live["prices"]
    assert client.get("/api/market/history", params={"period": "2y"}).status_code == 400
    # A long period is thinned, and still ends on the newest stored close.
    long = client.get("/api/market/history", params={"interval": "1h", "period": "test"}).json()
    newest = update.load_latest("1h")["close"].dropna()
    assert len(long["prices"]) <= dash.PREVIEW_POINTS + 1
    assert pd.Timestamp(long["prices"][-1]["timestamp"]) == newest.index.max()


def test_live_sessions_are_refused_where_sync_is_disabled(monkeypatch):
    from fastapi.testclient import TestClient

    from dashboard import app as dash

    monkeypatch.setattr(dash, "SYNC_ALLOWED", False)
    client = TestClient(dash.app)
    assert client.get("/api/agents/config").json()["live_allowed"] is False
    r = client.post("/api/session/start", json={"mode": "live", "interval": "5m"})
    assert r.status_code == 403 and "Replay" in r.json()["detail"]


def test_with_sync_off_another_process_failed_sync_is_not_reported(monkeypatch):
    from dashboard import app as dash
    from src.data import update

    before = (dash.STARTED_AT - pd.Timedelta("1h")).isoformat()
    after = (dash.STARTED_AT + pd.Timedelta("1s")).isoformat()
    old = update.SyncStatus(ok=False, error="certifi missing", last_attempt=before)
    assert dash._own_failures_only(old).ok is True  # an old server's failure: not this server's error
    mine = update.SyncStatus(ok=False, error="Binance unreachable", last_attempt=after)
    assert dash._own_failures_only(mine).error == "Binance unreachable"  # its own "Sync now" failed


def _final_pick_copy(tmp_path: Path) -> Path:
    from dashboard import results

    for path in results._final_files(results.LLM_RESULTS_DIR):
        (tmp_path / path.name).write_bytes(path.read_bytes())
    return tmp_path


def test_the_final_pick_reads_only_its_own_interval_and_window(tmp_path):
    # `evaluate` writes one row per strategy for every (interval, window) with decisions: a development run of the
    # same model adds rows that must not be mistaken for the test result.
    from dashboard import results

    d = _final_pick_copy(tmp_path)
    for name in ("metrics", "sharpe_tests"):
        path = d / f"{name}_{results.FINAL_PICK['tag']}.csv"
        df = pd.read_csv(path)
        pd.concat([df, df.assign(window="development", sharpe=-9.0)]).to_csv(path, index=False)
    assert results.final_pick(d)["sharpe"] == pytest.approx(results.final_pick()["sharpe"])


def test_a_broken_final_pick_file_leaves_the_multi_agent_verdict_intact(tmp_path, monkeypatch):
    from dashboard import results

    d = _final_pick_copy(tmp_path)
    path = d / f"metrics_{results.FINAL_PICK['tag']}.csv"
    df = pd.read_csv(path)
    df[df["strategy"] != "buy_and_hold"].to_csv(path, index=False)
    monkeypatch.setattr(results, "LLM_RESULTS_DIR", d)
    monkeypatch.setattr(results.final_pick, "__defaults__", (d,))
    summary = results.evaluation_summary()
    assert "buy_and_hold" in summary["final_pick"]["error"] and summary["verdict"]


def test_a_new_final_pick_result_refreshes_the_cached_evaluation(tmp_path, monkeypatch):
    # `make llm` rewrites reports/results/llm_agent/ while the server runs: the Overview must show the new numbers.
    from dashboard import app as dash

    calls = []
    monkeypatch.setattr(dash, "evaluation_summary", lambda: calls.append(1) or {"verdict": []})
    monkeypatch.setattr(dash, "LLM_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(dash, "_evaluation_cache", None)
    dash._evaluation()
    dash._evaluation()
    (tmp_path / "metrics_v1-x.csv").write_text("interval,window\n")
    dash._evaluation()
    assert len(calls) == 2


def test_the_page_and_its_scripts_are_revalidated_on_every_load():
    # A cached old overview.js under a new index.html left the final-pick section silently empty.
    from fastapi.testclient import TestClient

    from dashboard.app import app

    client = TestClient(app)
    for path in ("/", "/static/overview.js"):
        assert client.get(path).headers["cache-control"] == "no-cache", path


def test_the_final_pick_replay_has_every_hour_and_every_position_change():
    from fastapi.testclient import TestClient

    from dashboard import results
    from dashboard.app import app

    r = TestClient(app).get("/api/final-pick/replay")
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"
    d = r.json()
    assert len(d["t"]) == len(d["close"]) == len(d["agent"]) == len(d["bh"]) == 10_752
    fp = results.final_pick()
    assert d["agent"][-1] == pytest.approx(1000 * (1 + fp["return"]), abs=0.01)
    assert len(d["changes"]) == fp["position_changes"] == 13
    assert d["changes"][0]["from"] == "FLAT" and all(c["reason"] for c in d["changes"])


def test_the_final_pick_carries_its_deflated_sharpe_and_works_without_it(tmp_path):
    import json
    import shutil

    from dashboard import results

    fp = results.final_pick()
    saved = json.loads((results.LLM_RESULTS_DIR / results.DEFLATED_FILE).read_text())
    assert fp["deflated"] == {"dsr": pytest.approx(saved["dsr"]), "n_trials": saved["n_trials"]}
    for f in results._final_files(results.LLM_RESULTS_DIR):
        shutil.copy(f, tmp_path / f.name)
    assert results.final_pick(tmp_path)["deflated"] is None  # evidence not run yet: the verdict still shows


def test_a_nan_deflated_sharpe_is_left_out_not_sent_as_invalid_json(tmp_path):
    import json

    from dashboard import results

    (tmp_path / results.DEFLATED_FILE).write_text(json.dumps({"dsr": float("nan"), "n_trials": 10}))
    assert results._deflated(tmp_path) is None


def test_the_process_tab_figures_are_served_and_all_exist():
    import re

    from fastapi.testclient import TestClient

    from dashboard.app import STATIC_DIR, app

    files = sorted(set(re.findall(r'"([0-9]{2}_[a-z0-9_]+\.png)"', (STATIC_DIR / "process.js").read_text("utf-8"))))
    assert len(files) >= 16
    client = TestClient(app)
    for name in files:
        r = client.get(f"/figures/{name}")
        assert r.status_code == 200 and r.headers["content-type"] == "image/png", name
    assert client.get("/figures/../src/config.py").status_code == 404

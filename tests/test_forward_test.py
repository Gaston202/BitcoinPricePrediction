"""Forward test: the config is frozen once, any later settings change stops the run, nothing peeks back."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.news_sentiment import SENTIMENT_COLUMNS
from src.evaluation import forward_test as ft
from src.evaluation.agent_backtest import MarketData

SELECTION = {"team": {"4h": "core", "1D": "core"}, "presets": {}}


def _bars(n: int, freq: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    vol = rng.uniform(100, 200, n)
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.006,
            "low": close * 0.994,
            "close": close,
            "volume": vol,
            "taker_buy_base_volume": vol / 2,
        },
        index=idx,
    )


@pytest.fixture
def market() -> MarketData:
    frames = {"4h": _bars(1500, "4h"), "1D": _bars(400, "1D", seed=1)}
    no_news = pd.DataFrame(columns=SENTIMENT_COLUMNS)
    return MarketData.from_inputs(
        frames, pd.Series(dtype=float), pd.Series(dtype=float), {"llm": no_news}, ("4h", "1D")
    )


def test_the_config_is_written_once(tmp_path):
    path = tmp_path / "forward_config.json"
    record = ft.freeze_config("abc123", SELECTION)
    ft.write_config(record, path)
    assert ft.load_config(path)["commit"] == "abc123"
    with pytest.raises(FileExistsError):
        ft.write_config(record, path)


def test_a_changed_setting_stops_the_run():
    record = ft.freeze_config("abc123", SELECTION)
    ft.check_frozen(record)  # unchanged: passes
    record["agent_config"]["4h"]["conviction_smoothing"] += 1
    with pytest.raises(ft.FrozenConfigChanged, match="conviction_smoothing"):
        ft.check_frozen(record)


def test_run_uses_only_the_forward_window(market, monkeypatch):
    start = pd.Timestamp("2024-09-01", tz="UTC")
    monkeypatch.setattr(ft, "FORWARD_START", start)
    metrics, tests, curves = ft.run(ft.freeze_config("abc123", SELECTION), market)

    assert (pd.to_datetime(metrics["start"]) >= start).all()
    assert (curves["timestamp"] >= start).all()
    agent = metrics[metrics["strategy"] == "agent:core"]
    assert sorted(agent["execution"]) == ["next candle", "next candle", "same candle", "same candle"]
    assert {"buy_and_hold", "sma200_filter"} <= set(metrics["strategy"])
    # every agent is tested against every baseline under both fill timings
    assert len(tests) == 2 * len(ft.COMPARED_WITH) * len(SELECTION["team"])
    assert set(tests["execution"]) == {"same candle", "next candle"}
    assert tests["p_value"].between(0, 1).all()


def test_a_missing_live_file_gives_an_empty_forward_table():
    missing = pd.Series(dtype=float)  # what update.load_funding() returns when the file does not exist
    assert ft._after_snapshot(missing).empty


# --------------------------------------------------------------------------- seeding a fresh install
@pytest.fixture
def fresh_install(tmp_path, monkeypatch):
    """A project with a 2-day snapshot, frozen forward files and an empty data/live/."""
    from src import config
    from src.data import external, update

    hours = pd.date_range("2026-09-29", periods=48 + 24, freq="1h", tz="UTC", name="open_time")
    bars = _bars(len(hours), "1h").set_index(hours)
    bars["number_of_trades"] = 10
    bars["quote_asset_volume"] = bars["volume"] * bars["close"]
    bars["taker_buy_quote_volume"] = bars["taker_buy_base_volume"] * bars["close"]
    bars["close_time"] = hours + pd.Timedelta("1h") - pd.Timedelta("1ms")
    snapshot, forward = bars.iloc[:48], bars.iloc[48:]
    raw = tmp_path / "raw"
    raw.mkdir()
    snapshot.to_parquet(raw / "btcusdt_1h_20260929_20260930.parquet")
    monkeypatch.setattr(config, "RAW_DIR", raw)
    monkeypatch.setattr(config, "INTERIM_DIR", tmp_path / "interim")

    frozen = tmp_path / "forward"
    frozen.mkdir()
    forward.to_parquet(frozen / "c.parquet")
    day = pd.Timestamp("2026-10-01", tz="UTC")
    pd.DataFrame({"funding_rate": [0.0002]}, index=pd.Index([day], name="time")).to_parquet(frozen / "f.parquet")
    pd.DataFrame({"fear_greed": [40.0]}, index=pd.Index([day], name="time")).to_parquet(frozen / "g.parquet")
    for name, file in {"CANDLES_FILE": "c", "FUNDING_FILE": "f", "FEAR_GREED_FILE": "g"}.items():
        monkeypatch.setattr(ft, name, frozen / f"{file}.parquet")
    old = pd.Timestamp("2026-09-30", tz="UTC")
    monkeypatch.setattr(external, "load_funding", lambda: pd.Series([0.0001], index=[old], name="funding_rate"))
    monkeypatch.setattr(external, "load_fear_greed", lambda: pd.Series([55.0], index=[old], name="fear_greed"))

    live = tmp_path / "live"
    for name, file in {"LIVE_CANDLES": "c", "FUNDING_FILE": "f", "FEAR_GREED_FILE": "g"}.items():
        monkeypatch.setattr(update, name, live / f"{file}.parquet")
    monkeypatch.setattr(update, "LIVE_DIR", live)
    monkeypatch.setattr(update, "STATUS_FILE", live / "s.json")
    return forward


def test_seeding_gives_a_fresh_install_the_frozen_forward_data(fresh_install):
    from src.data import update

    assert ft.seed_live_data() == len(fresh_install)
    assert update.load_latest("1h").index.max() == fresh_install.index.max()  # replay reaches the forward months
    status = update.read_status()
    assert status.last_candle == fresh_install.index.max().isoformat()
    assert status.last_sync is None  # nothing was downloaded, so the header must not claim a sync


def test_seeding_keeps_the_history_before_the_forward_window(fresh_install):
    from src.data import update

    ft.seed_live_data()
    assert update.load_funding().tolist() == [0.0001, 0.0002]
    assert update.load_fear_greed().tolist() == [55.0, 40.0]


def test_seeding_never_overwrites_synced_data(fresh_install):
    from src.data import update

    synced = fresh_install.iloc[:5]
    update.LIVE_DIR.mkdir(parents=True)
    synced.to_parquet(update.LIVE_CANDLES)
    assert ft.seed_live_data() == 0
    assert len(update.load_live_candles()) == len(synced)


def test_seeding_fails_loudly_without_the_frozen_data(fresh_install, tmp_path, monkeypatch):
    monkeypatch.setattr(ft, "CANDLES_FILE", tmp_path / "missing.parquet")
    with pytest.raises(FileNotFoundError):
        ft.seed_live_data()


def test_seeding_never_overwrites_a_sentiment_only_sync(fresh_install):
    from src.data import update

    update.LIVE_DIR.mkdir(parents=True)
    downloaded = pd.DataFrame({"funding_rate": [0.0009]}, index=pd.Index([pd.Timestamp("2026-11-29", tz="UTC")]))
    downloaded.to_parquet(update.FUNDING_FILE)
    update.write_status(update.SyncStatus(last_sync="2026-11-29T18:00:00+00:00"))
    assert ft.seed_live_data() == 0
    assert update.load_funding().tolist() == [0.0009]


def test_an_interrupted_seed_is_redone(fresh_install, monkeypatch):
    from src.data import update

    real_write = update.write_status

    def crash(_status):
        raise OSError("disk full")

    monkeypatch.setattr(update, "write_status", crash)
    with pytest.raises(OSError):
        ft.seed_live_data()
    assert not update.LIVE_CANDLES.exists()  # the marker of a finished seed is written last
    monkeypatch.setattr(update, "write_status", real_write)
    assert ft.seed_live_data() > 0  # so the next run redoes it

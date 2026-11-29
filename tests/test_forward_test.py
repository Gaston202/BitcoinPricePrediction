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

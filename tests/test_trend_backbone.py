"""Trend-backbone experiment: the filter vetoes, the agent sizes, and only the development period is used."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.agents.news_sentiment import SENTIMENT_COLUMNS
from src.evaluation import agent_experiments as ex
from src.evaluation.agent_backtest import DEVELOPMENT, MarketData


def test_backbone_target_is_flat_below_the_trend_and_floored_above_it():
    trend_on = pd.Series([0.0, 1.0, 1.0, 1.0, 0.0])
    agent = pd.Series([1.0, 0.0, 0.4, 1.0, 1.0])
    floored = ex.backbone_target(trend_on, agent, 0.5)
    assert floored.tolist() == pytest.approx([0.0, 0.5, 0.7, 1.0, 0.0])


def test_backbone_trades_only_when_the_agent_or_the_trend_changes():
    """A held level gives NaN (no trade), so price drift is never rebalanced away."""
    trend_on = pd.Series([1.0, 1.0, 1.0, 0.0, 0.0, 1.0])
    agent = pd.Series([0.6, 0.6, 0.6, 0.6, 0.6, 0.6])
    target = ex.backbone_target(trend_on, agent, 0.0)
    assert target.isna().tolist() == [False, True, True, False, True, False]
    assert target.dropna().tolist() == [0.6, 0.0, 0.6]


def test_trend_backbone_reports_the_development_period_only():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2022-01-01", "2025-08-31", freq="1D", tz="UTC")
    close = 30_000 * np.exp(np.cumsum(rng.normal(0.0005, 0.03, len(idx))))
    vol = rng.uniform(100, 200, len(idx))
    bars = pd.DataFrame(
        {"open": close, "high": close * 1.02, "low": close * 0.98, "close": close, "volume": vol},
        index=idx,
    ).assign(taker_buy_base_volume=vol / 2)
    no_news = pd.DataFrame(columns=SENTIMENT_COLUMNS)
    data = MarketData.from_inputs(
        {"1D": bars}, pd.Series(dtype=float), pd.Series(dtype=float), {"llm": no_news}, ("1D",)
    )

    table = ex.trend_backbone(data, {"1D": "core"}, intervals=("1D",))

    assert set(table["window"]) == {ex.DEV}
    assert set(table["variant"]) == {"agent alone", "sma200 filter alone", "backbone, floor 0%", "backbone, floor 50%"}
    # The synthetic candles run past the development period; none of those later candles may be used.
    assert idx[-1] > DEVELOPMENT[1]
    assert (table["start"] >= DEVELOPMENT[0]).all() and (table["end"] <= DEVELOPMENT[1]).all()

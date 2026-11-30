import numpy as np
import pandas as pd
import pytest

from src.llm_agent.inputs import asof, scrub
from src.llm_agent.llm import parse_action
from src.llm_agent.simulate import action_to_positions, simulate_positions


def _close(vals, freq="1D"):
    return pd.Series(vals, index=pd.date_range("2025-01-01", periods=len(vals), freq=freq, tz="UTC"), dtype=float)


def test_actions_map_to_positions_and_hold_keeps():
    a = pd.Series(["HOLD", "LONG", "HOLD", "SHORT", "HOLD", "FLAT"])
    assert action_to_positions(a).tolist() == [0, 1, 1, -1, -1, 0]
    assert action_to_positions(a, long_only=True).tolist() == [0, 1, 1, 0, 0, 0]


def test_short_profits_when_price_falls_and_pays_fees_once():
    close = _close([100, 90, 80])
    sim = simulate_positions(close, pd.Series(-1.0, index=close.index), "1D", fee=0.001)
    assert sim["trades"].iloc[-1] == 1                      # no rebalancing while the short is held
    eq0 = 1000 * (1 - 0.001)
    assert sim["equity"].iloc[-1] == pytest.approx(1000 + 1000 * (100 - 80) / 100 - 1000 * 0.001, rel=1e-6)
    assert sim["exposure"].iloc[0] == pytest.approx(-1000 / eq0, rel=1e-3)


def test_short_receives_positive_funding():
    close = _close([100, 100, 100])
    fund = pd.Series([0.001], index=[close.index[1] + pd.Timedelta("12h")])   # inside the 2nd candle
    sim = simulate_positions(close, pd.Series(-1.0, index=close.index), "1D", funding=fund, fee=0.0)
    assert sim["equity"].iloc[-1] == pytest.approx(1001.0)


def test_short_is_liquidated_when_price_doubles():
    close = _close([100, 210, 100])
    sim = simulate_positions(close, pd.Series(-1.0, index=close.index), "1D", fee=0.0)
    assert sim["equity"].iloc[1] == 0 and sim["equity"].iloc[2] == 0


def test_flip_long_to_short_trades_twice_the_wallet():
    close = _close([100, 100])
    sim = simulate_positions(close, pd.Series([1.0, -1.0], index=close.index), "1D", fee=0.001)
    assert sim["fees"].iloc[-1] == pytest.approx(1.0 + 2 * 999 * 0.001, rel=1e-3)


def test_asof_uses_only_available_values():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2025-01-01", "2025-01-02"], utc=True))
    avail = s.index + pd.Timedelta("27h")
    when = pd.to_datetime(["2025-01-02 02:00", "2025-01-02 03:00", "2025-01-03 03:00"], utc=True)
    out = asof(s, avail, when)
    assert np.isnan(out[0]) and out[1] == 1.0 and out[2] == 2.0


def test_scrub_removes_dates_and_numbers():
    s = scrub("Bitcoin hits $100,000 in December 2024 as ETF inflows top 1.2bn, Q4 record")
    assert not any(ch.isdigit() for ch in s) and "December" not in s


def test_parse_action_falls_back_to_hold():
    assert parse_action('{"action": "short", "reason": "x"}') == ("SHORT", "x", True)
    assert parse_action("garbage")[0] == "HOLD" and not parse_action("garbage")[2]

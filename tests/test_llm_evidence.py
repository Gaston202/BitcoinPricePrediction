"""The final pick's evidence (src/llm_agent/evidence.py): trend control, trial count, deflated Sharpe."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.evaluation.deflated_sharpe import deflated_sharpe
from src.llm_agent import evidence as ev

HOURS = pd.date_range("2024-01-01", periods=8, freq="1h", tz="UTC")


def _dist(values) -> pd.Series:
    return pd.Series(values, index=HOURS[: len(values)], dtype=float)


def test_the_control_starts_in_cash_and_waits_for_the_trend_to_clear_the_band():
    pos = ev.trend_control_positions(_dist([np.nan, 0.5, 3.0, 1.0, -1.0, -3.0]), band_pct=2.0, min_hold=0)
    assert pos.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, -1.0]


def test_no_qualifying_configuration_is_an_error_not_a_silent_pick():
    flat = _FakeData()
    flat.hourly["close"] = 30_000.0
    flat.daily["close"], flat.daily["sma200"] = 30_000.0, 30_000.0
    with pytest.raises(ValueError, match="trades about as often"):
        ev.tune_trend_control(flat, pd.Series(dtype=float), changes_per_hour=13 / 10_752)


def test_the_control_keeps_a_position_for_the_minimum_hold():
    pos = ev.trend_control_positions(_dist([1, -1, -1, -1, 1, 1]), band_pct=0.0, min_hold=3)
    # long at hour 0, may only switch 3 hours later; then short until the hold allows the next switch
    assert pos.tolist() == [1.0, 1.0, 1.0, -1.0, -1.0, -1.0]
    assert ev.position_changes(pos) == 2


class _FakeData:
    """Hourly and daily tables: a price that trends up then down, so the trend rule has something to follow."""

    def __init__(self):
        hours = pd.date_range("2022-06-01", "2025-07-01", freq="1h", tz="UTC")
        wave = 30_000 * (1 + 0.5 * np.sin(np.arange(len(hours)) / 300))  # a ~78-day cycle
        self.hourly = pd.DataFrame({"close": wave}, index=hours)
        daily = self.hourly["close"].resample("1D").last()
        self.daily = pd.DataFrame({"close": daily, "sma200": daily.rolling(200).mean()})
        self.hourly["sma200"] = self.hourly["close"].rolling(200).mean()

    def table(self, interval: str, scorer: str) -> pd.DataFrame:
        return self.hourly if interval == "1h" else self.daily


def test_the_control_is_chosen_on_development_by_sharpe_among_agent_like_trade_rates():
    grid = ev.tune_trend_control(_FakeData(), pd.Series(dtype=float), changes_per_hour=13 / 10_752)
    assert len(grid) == len(ev.CONTROL_BANDS_PCT) * len(ev.CONTROL_MIN_HOLD_HOURS) and grid["chosen"].sum() == 1
    chosen = grid[grid["chosen"]].iloc[0]
    assert chosen["qualifies"] and chosen["sharpe"] == grid[grid["qualifies"]]["sharpe"].max()
    assert ev.chosen_control(grid) == (chosen["band_pct"], chosen["min_hold_hours"])


def _trials() -> pd.DataFrame:
    rows = [("a", "1D", s, True, x) for s, x in (("llm:long_short", 1.0), ("llm:long_only", 0.3))]
    rows += [("b", "1h", "llm:long_short", False, 9.0)]  # a short, stopped run: counted, not in the spread
    t = pd.DataFrame(rows, columns=["model", "interval", "strategy", "complete", "sharpe"])
    t["sharpe_per_hour"] = t["sharpe"] / np.sqrt(8760)
    return t


def test_every_trial_is_counted_but_only_full_window_trials_set_the_noise_level():
    returns = np.random.default_rng(0).normal(0.0005, 0.01, 5000)
    out = ev.final_pick_dsr(returns, _trials())
    complete = _trials().query("complete")["sharpe_per_hour"].to_numpy()
    assert out["n_trials"] == 3 and out["trials_in_spread"] == 2
    assert out["dsr"] == pytest.approx(deflated_sharpe(returns, complete, 3)["dsr"])
    assert out["dsr_spread_all_trials"] < out["dsr"]


def test_the_breaking_trial_count_is_the_first_one_below_95_percent():
    returns = np.random.default_rng(1).normal(0.00022, 0.01, 8000)  # PSR just above 95%, like the final pick
    spread = _trials().query("complete")["sharpe_per_hour"].to_numpy()
    n = ev.trials_to_break(returns, spread)
    linear = next(k for k in range(2, 10_000) if deflated_sharpe(returns, spread, k)["dsr"] < ev.DSR_CONFIDENCE)
    assert n == linear


def test_the_delay_stress_test_is_not_counted_as_a_trial():
    m = pd.DataFrame(
        {
            "interval": ["4h"] * 4,
            "window": ["test", "test", "test", "development"],
            "strategy": ["llm:long_short", "llm:long_short (1-candle delay)", "buy_and_hold", "llm:long_only"],
            "sharpe": [1.0, 0.9, -0.3, 0.5],
        }
    )
    trials = ev.test_window_trials({"m": m}, {}, pd.Series(dtype=float))
    assert trials["strategy"].tolist() == ["llm:long_short"]


def test_the_forward_window_is_the_multi_agent_forward_tests_frozen_window():
    from src.evaluation import forward_test
    from src.llm_agent import agent

    start, end = agent.bounds("forward")
    assert start == forward_test.FORWARD_START and start < end


def test_the_evidence_script_refuses_any_prompt_but_the_frozen_v1():
    env = {"LLM_AGENT_PROMPT": "v2", "PATH": ""}
    cmd = [sys.executable, "scripts/llm_final_pick_evidence.py", "dsr"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "frozen on prompt v1" in r.stderr


def test_agreement_is_matched_by_strategy_name_not_row_order():
    close = pd.Series(np.linspace(100, 110, 8), index=HOURS)
    agent = pd.Series([0, 1, 1, 1, 1, 1, 1, 1], index=HOURS, dtype=float)
    rivals = {"always_long": pd.Series(1.0, index=HOURS), "always_short": pd.Series(-1.0, index=HOURS)}
    metrics, tests = ev.compare(close, {**rivals, "agent": agent}, pd.Series(dtype=float), "w", "agent")
    agrees = metrics.set_index("strategy")["agrees_with_agent"]
    assert agrees["always_long"] == 7 / 8 and agrees["always_short"] == 0 and agrees["agent (1-candle delay)"] == 1
    assert set(tests["versus"]) == set(rivals)


def test_a_stopped_run_without_cached_decisions_is_an_error():
    empty = pd.DataFrame(columns=["close", "action"])
    with pytest.raises(ValueError, match="no cached decisions"):
        ev.test_window_trials({}, {"m": empty}, pd.Series(dtype=float))

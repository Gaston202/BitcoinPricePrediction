"""The Overview's evaluation section and input-freshness logic (no raw snapshot or network needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from dashboard import results
from src.agents.overview import NEWS_STALE_DAYS, news_status
from src.evaluation.criteria import robust_business_criterion_met


def test_verdict_rows_repeat_the_committed_results():
    metrics = pd.read_csv(results.RESULTS_DIR / "metrics.csv")
    rows = {row["interval"]: row for row in results.verdict_rows()}
    assert set(rows) == set(results.INTERVALS)
    for iv, row in rows.items():
        agent = metrics[(metrics["interval"] == iv) & (metrics["window"] == "test") & metrics["selected"]]
        assert row["agent_sharpe"] == pytest.approx(agent["sharpe"].iloc[0])
        assert row["passed"] == robust_business_criterion_met(
            row["agent_sharpe"], row["next_candle_sharpe"], row["bh_sharpe"]
        )
        assert 0 <= row["psr"] <= 1 and 0 <= row["p_value"] <= 1
    assert results.evaluation_summary()["passed_on"] == [iv for iv in results.INTERVALS if rows[iv]["passed"]]


def test_forward_rows_and_curves_are_complete_and_thinned():
    assert [row["interval"] for row in results.forward_rows()] == list(results.INTERVALS)
    curves = results.test_window_curves("4h")
    assert set(curves) == {"agent", "bh", "sma"}
    assert all(len(points) <= results.CURVE_POINTS + 2 for points in curves.values())
    full = pd.read_parquet(results.RESULTS_DIR / "equity_curves.parquet")
    last = full[(full["interval"] == "4h") & (full["window"] == "test") & (full["strategy"] == "buy_and_hold")]
    assert pd.Timestamp(curves["bh"][-1]["t"]) == last["timestamp"].max()  # thinning keeps the final value


def test_a_fresh_clone_without_results_gets_empty_sections(tmp_path):
    summary = results.evaluation_summary(tmp_path)
    assert summary == {"verdict": [], "passed_on": [], "forward": [], "test_curves_4h": {}}


def test_news_is_stale_when_its_scores_lag_the_prices():
    last_candle = pd.Timestamp("2026-11-29 16:00", tz="UTC")
    recent = pd.DataFrame({"day": [pd.Timestamp("2026-11-28")]})
    old = pd.DataFrame({"day": [pd.Timestamp("2026-11-29") - pd.Timedelta(days=NEWS_STALE_DAYS + 1)]})
    assert news_status(recent, "lexicon", last_candle) == {
        "scorer": "lexicon",
        "last_day": "2026-11-28",
        "days_behind": 1,
        "stale": False,
    }
    assert news_status(old, "llm", last_candle)["stale"]
    assert news_status(pd.DataFrame({"day": []}), "llm", last_candle)["stale"]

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
    assert (summary["verdict"], summary["passed_on"], summary["forward"], summary["test_curves_4h"]) == ([], [], [], {})
    assert summary["test_window"][0] < summary["test_window"][1]  # dates come from the code, not the page


def test_an_interrupted_forward_run_drops_only_that_interval(tmp_path):
    fwd = pd.read_csv(results.RESULTS_DIR / "forward_metrics.csv")
    partial = fwd[~((fwd["interval"] == "1D") & (fwd["strategy"] == "buy_and_hold"))]
    partial.to_csv(tmp_path / "forward_metrics.csv", index=False)
    assert [row["interval"] for row in results.forward_rows(tmp_path)] == ["1h", "4h"]


def test_test_rows_are_matched_to_the_selected_team(tmp_path):
    """Rows for other teams (as the ablation writes them) must not hide the selected team's p-value."""
    for name in ("metrics.csv", "sensitivity.csv", "deflated_sharpe.csv", "selection.json"):
        (tmp_path / name).write_bytes((results.RESULTS_DIR / name).read_bytes())
    tests = pd.read_csv(results.RESULTS_DIR / "sharpe_tests.csv")
    other_team = tests.assign(agent="agent:some_other_team", p_value=0.999)
    pd.concat([tests, other_team]).to_csv(tmp_path / "sharpe_tests.csv", index=False)
    assert [row["p_value"] for row in results.verdict_rows(tmp_path)] == [
        row["p_value"] for row in results.verdict_rows()
    ]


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


def test_days_the_llm_left_unrated_do_not_count_as_fresh():
    last_candle = pd.Timestamp("2026-11-29 16:00", tz="UTC")
    scores = pd.DataFrame(
        {
            "day": pd.to_datetime(["2026-11-10", "2026-11-28"]),
            "confidence": [0.8, 0.0],
            "reason": ["rated", "not rated by the model"],
        }
    )
    status = news_status(scores, "llm", last_candle)
    assert status["last_day"] == "2026-11-10" and status["stale"]


# --------------------------------------------------------------------------- the sentences the Overview leads with
def _row(interval="4h", same=0.1, late=0.1, hold=-0.3, p=0.39, dd=-0.2, bh_dd=-0.5, beats_sma=False, trades=50):
    row = {
        "interval": interval,
        "agent_sharpe": same,
        "next_candle_sharpe": late,
        "bh_sharpe": hold,
        "p_value": p,
        "agent_max_dd": dd,
        "bh_max_dd": bh_dd,
        "beats_sma": beats_sma,
        "trades": trades,
    }
    row["passed"] = late is not None and robust_business_criterion_met(same, late, hold)  # as verdict_rows does
    return row


def test_each_verdict_sentence_matches_its_numbers():
    assert "even when every trade fills one 4-hour candle late" in results.row_headline(_row())
    assert "Not statistically significant (p = 0.39)" in results.row_headline(_row())
    assert "Significant (p = 0.01)" in results.row_headline(_row(p=0.01))
    assert "fails if it fills one day later" in results.row_headline(_row("1D", late=-1.0))
    assert "0.1% fees on 262 trades" in results.row_headline(_row("1h", same=-1.2, late=-1.2, trades=262))


def test_a_missing_late_fill_result_is_not_reported_as_a_failure():
    sentence = results.row_headline(_row("1D", late=None))
    assert "late-fill result is missing" in sentence and "fails if" not in sentence


def test_the_headline_leads_with_the_verdict_and_its_qualifiers():
    rows = [_row("1h", same=-1, late=-1), _row("4h"), _row("1D", late=-1)]
    head = results.overall_headline(rows)
    assert head["title"] == "Passes on 4-hour candles only, and not significantly."
    assert "−20% vs −50%" in head["detail"] and "200-candle average" in head["detail"]
    assert results.overall_headline([_row(same=-1, late=-1)])["title"] == "Fails on every candle size."
    assert "SMA200" not in results.overall_headline([_row(beats_sma=True)])["detail"]
    mixed = results.overall_headline([_row("1h", p=0.01), _row("4h")])["title"]
    assert mixed == "Passes on every candle size; significantly on 1-hour only."


def test_the_committed_results_give_the_documented_verdict():
    summary = results.evaluation_summary()
    assert summary["headline"]["title"].startswith("Passes on 4-hour candles only")
    assert all(row["team_label"] and row["headline"] for row in summary["verdict"])
    assert "Holding cash beat every strategy" in summary["forward_note"]


def test_every_team_has_a_human_label():
    from src.evaluation.agent_backtest import TEAM_LABELS, TEAMS

    assert set(TEAM_LABELS) == set(TEAMS)


# --------------------------------------------------------------------------- "right now" and input freshness
def _report(name, score, confidence, point):
    return {
        "analyst": name,
        "score": score,
        "confidence": confidence,
        "summary": f"Lean ({score:+.2f}). Main point: {point}",
    }


def test_now_summary_gives_the_strongest_confident_reason():
    from src.agents.overview import now_summary

    state = {
        "timestamp": "2026-11-29T12:00:00+00:00",
        "plan": {"rating": "Sell", "conviction": -0.76},
        "decision": {"target_exposure": 0.0},
        "reports": [
            _report("trend", -0.7, 0.8, "price below its average"),
            _report("news", 0.9, 0.0, "abstains"),  # no confidence: never the reason
            _report("momentum", 0.2, 0.5, "RSI rising"),
        ],
    }
    now = now_summary(state, "hybrid_lexicon", -0.76)
    assert now["why"] == "Price below its average; bears lead the debate (\u22120.76)."
    assert (now["rating"], now["btc_share"], now["team_label"]) == ("Sell", 0.0, "Rules + sentiment + news (word list)")
    # the debate is described by the smoothed conviction the rating comes from, not the last raw value
    assert "the debate is balanced" in now_summary(state, "core", 0.01)["why"]
    assert "bears lead" in now_summary({**state, "plan": {**state["plan"], "conviction": 0.3}}, "core", -0.5)["why"]


def test_an_analyst_that_does_not_lean_is_never_the_reason():
    from src.agents.overview import now_summary

    state = {
        "timestamp": "2026-11-29T12:00:00+00:00",
        "plan": {"rating": "Hold", "conviction": 0.0},
        "decision": {"target_exposure": 0.5},
        "reports": [_report("quant", 0.0, 0.1, "too close to a coin flip - no vote")],
    }
    assert now_summary(state, "core", 0.0)["why"] == "No analyst has a signal; the debate is balanced."


def test_freshness_flags_stale_inputs_in_plain_words():
    from src.agents.overview import freshness

    now = pd.Timestamp("2026-11-29 18:00", tz="UTC")
    news = {"lexicon": {"scorer": "lexicon", "last_day": "2026-11-26", "days_behind": 3, "stale": True}}
    items = freshness(now - pd.Timedelta("1h"), None, news, {"4h": "hybrid_lexicon", "1D": "core"}, now)
    states = {item["name"]: item["state"] for item in items}
    assert states == {"Prices": "ok", "Fear & Greed": "off", "News (4h agent)": "stale"}
    assert "Stale since 26 Nov 2026" in items[-1]["note"]
    old_prices = freshness(now - pd.Timedelta("5h"), now, news, {}, now)
    assert old_prices[0]["state"] == "stale" and len(old_prices) == 2  # no news team: no news row


def test_freshness_ages_after_the_overview_was_built():
    from src.agents.overview import current_freshness

    built = {
        "data": {"last": "2026-11-29T17:00:00+00:00", "fear_greed_last": "2026-11-29T00:00:00+00:00"},
        "teams": {"1D": {"team": "core"}},
        "news": {},
    }
    soon = current_freshness(built, pd.Timestamp("2026-11-29 18:00", tz="UTC"))
    later = current_freshness(built, pd.Timestamp("2026-11-30 06:00", tz="UTC"))
    assert [i["state"] for i in soon] == ["ok", "ok"]
    assert [i["state"] for i in later] == ["stale", "ok"]  # prices: 13 h old; the daily index: 30 h


def test_figures_have_plain_sections_and_the_key_figures_flagged():
    from src.agents.overview import KEY_FIGURES, figures

    figs = figures()
    assert [f["file"][:-4] for f in figs[: len(KEY_FIGURES)]] == list(KEY_FIGURES)
    assert not any(f["key"] for f in figs[len(KEY_FIGURES) :])
    assert all(f["caption"].endswith(".") and f["section"] != "Other" for f in figs)

"""The headline numbers in the docs must match the saved agent results.

docs/13, docs/08 and the README quote Sharpe ratios, returns and p-values by hand. Without this check a rerun
of `scripts/run_agent_evaluation.py` silently leaves the prose behind (it happened once: see the review-fixes
branch). The test reads only committed files, so it needs no data download and no model training.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results" / "agent"
DOC13 = (ROOT / "docs" / "13_agent_evaluation.md").read_text()
DOC08 = (ROOT / "docs" / "08_conclusions.md").read_text()
README = (ROOT / "README.md").read_text()

INTERVALS = ("1h", "4h", "1D")
# docs/13 table rows -> strategy names in metrics.csv ("agent" = the selected team of that interval).
STRATEGY_ROWS = {
    "Agent (selected team)": "agent",
    "Buy-and-hold": "buy_and_hold",
    "SMA200 filter": "sma200_filter",
    "EMA20/50 cross": "ema20_50_cross",
    "Static 50%": "static_50",
    "Vol target": "vol_target",
}
WINDOW_COLUMNS = {"2022": "2022_bear", "test": "test"}
NUMBER = r"[−+-]?\d+(?:\.\d+)?"


def parse_number(text: str) -> float:
    """Docs use the typographic minus (U+2212) and bold markers; floats need neither."""
    return float(text.replace("*", "").replace("−", "-").replace("%", "").strip())


def markdown_table(doc: str, header_start: str) -> list[list[str]]:
    """The body rows of the first table whose header line starts with `header_start`."""
    lines = doc.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header_start))
    rows = []
    for line in lines[start + 2 :]:  # skip the header and the |---| separator
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


@pytest.fixture(scope="module")
def metrics() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "metrics.csv")


@pytest.fixture(scope="module")
def selected(metrics: pd.DataFrame) -> dict[str, str]:
    """interval -> strategy name of the team chosen on the development period."""
    chosen = metrics[metrics["selected"]].drop_duplicates("interval")
    return dict(zip(chosen["interval"], chosen["strategy"], strict=True))


def result(metrics: pd.DataFrame, interval: str, window: str, strategy: str) -> pd.Series:
    row = metrics[(metrics["interval"] == interval) & (metrics["window"] == window) & (metrics["strategy"] == strategy)]
    assert len(row) == 1, (interval, window, strategy)
    return row.iloc[0]


def sharpe_test(interval: str, versus: str = "buy_and_hold", window: str = "test") -> pd.Series:
    tests = pd.read_csv(RESULTS / "sharpe_tests.csv")
    row = tests[(tests["interval"] == interval) & (tests["window"] == window) & (tests["versus"] == versus)]
    assert len(row) == 1, (interval, window, versus)
    return row.iloc[0]


def test_every_interval_has_exactly_one_selected_team(selected: dict[str, str]) -> None:
    assert set(selected) == set(INTERVALS)


def test_sharpe_table_matches_metrics(metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    header = markdown_table(DOC13, "| Strategy | 1h 2022")
    columns = [(iv, WINDOW_COLUMNS[w]) for iv in INTERVALS for w in WINDOW_COLUMNS]
    rows = {row[0].strip("*"): row[1:] for row in header}
    assert set(rows) == set(STRATEGY_ROWS)
    for label, strategy in STRATEGY_ROWS.items():
        for (interval, window), cell in zip(columns, rows[label], strict=True):
            name = selected[interval] if strategy == "agent" else strategy
            expected = result(metrics, interval, window, name)["sharpe"]
            assert parse_number(cell) == pytest.approx(expected, abs=0.006), (label, interval, window)


def test_test_window_table_matches_the_selected_agents(metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    rows = {row[0]: row[1:] for row in markdown_table(DOC13, "| | Return | Sharpe")}
    for interval in INTERVALS:
        ret, sharpe, drawdown, trades = rows[f"Agent {interval}"]
        r = result(metrics, interval, "test", selected[interval])
        assert parse_number(ret) == pytest.approx(100 * r["total_return"], abs=0.06), interval
        assert parse_number(sharpe) == pytest.approx(r["sharpe"], abs=0.006), interval
        assert parse_number(drawdown) == pytest.approx(100 * r["max_drawdown"], abs=0.06), interval
        assert int(trades) == r["trades"], interval


def test_significance_sentence_matches_the_bootstrap() -> None:
    for interval in ("4h", "1D"):
        match = re.search(rf"{interval} ({NUMBER}) \[({NUMBER}), ({NUMBER})\],\s+p = ({NUMBER})", DOC13)
        assert match, f"no significance numbers for {interval} in docs/13"
        diff, low, high, p = (parse_number(g) for g in match.groups())
        row = sharpe_test(interval)
        assert (diff, low, high) == pytest.approx((row["sharpe_diff"], row["ci_low"], row["ci_high"]), abs=0.006)
        assert p == pytest.approx(row["p_value"], abs=0.006)


def test_verdict_table_matches_metrics(metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    for candles, verdict, significant, beats_sma in markdown_table(DOC13, "| Candles | Test window"):
        agent = result(metrics, candles, "test", selected[candles])["sharpe"]
        hold = result(metrics, candles, "test", "buy_and_hold")["sharpe"]
        sma = result(metrics, candles, "test", "sma200_filter")["sharpe"]
        quoted = [parse_number(x) for x in re.findall(NUMBER, verdict)]
        assert quoted == pytest.approx([agent, hold], abs=0.006), candles
        assert ("PASS" in verdict) == (agent > hold), candles
        assert (beats_sma == "yes") == (agent > sma), candles
        if agent > hold:
            p = parse_number(re.search(rf"p = ({NUMBER})", significant).group(1))
            assert p == pytest.approx(sharpe_test(candles)["p_value"], abs=0.006), candles
            assert significant.startswith("no") == (p >= 0.05), candles


@pytest.mark.parametrize("doc", [README, DOC08], ids=["README", "docs/08"])
def test_headline_sharpes_match_metrics(doc: str, metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    for interval in ("4h", "1D"):
        agent = result(metrics, interval, "test", selected[interval])["sharpe"]
        hold = result(metrics, interval, "test", "buy_and_hold")["sharpe"]
        quoted = f"{agent:+.2f}".replace("-", "−")
        assert quoted in doc, f"{interval} agent Sharpe {quoted} not quoted"
        assert f"{hold:+.2f}".replace("-", "−") in doc, f"{interval} buy-and-hold Sharpe not quoted"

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

from src.evaluation.criteria import robust_business_criterion_met

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports" / "results" / "agent"


def read_doc(*parts: str) -> str:
    # Explicit UTF-8: the docs use "−" and "★", which Windows' default codec (cp1252) would garble.
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


DOC13 = read_doc("docs", "13_agent_evaluation.md")
DOC08 = read_doc("docs", "08_conclusions.md")
README = read_doc("README.md")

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
# A value quoted with d decimals is correct when it is the rounded result: |quoted - actual| <= half a unit.
TWO_DECIMALS = 0.005 + 1e-9
ONE_DECIMAL = 0.05 + 1e-9


def parse_number(text: str) -> float:
    """Docs use the typographic minus (U+2212) and bold markers; floats need neither."""
    return float(text.replace("*", "").replace("−", "-").replace("%", "").strip())


def numbers(text: str) -> list[float]:
    return [parse_number(x) for x in re.findall(NUMBER, text)]


def signed(value: float) -> str:
    """How the docs print a Sharpe ratio: explicit sign, typographic minus, two decimals."""
    return f"{value:+.2f}".replace("-", "−")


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
def sharpe_tests() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "sharpe_tests.csv")


@pytest.fixture(scope="module")
def selected(metrics: pd.DataFrame) -> dict[str, str]:
    """interval -> strategy name of the team chosen on the development period."""
    teams = metrics.loc[metrics["selected"], ["interval", "strategy"]].drop_duplicates()
    assert teams["interval"].is_unique, f"more than one selected team per interval:\n{teams}"
    return dict(zip(teams["interval"], teams["strategy"], strict=True))


def result(metrics: pd.DataFrame, interval: str, window: str, strategy: str) -> pd.Series:
    row = metrics[(metrics["interval"] == interval) & (metrics["window"] == window) & (metrics["strategy"] == strategy)]
    assert len(row) == 1, (interval, window, strategy)
    return row.iloc[0]


def bootstrap(tests: pd.DataFrame, interval: str, versus: str = "buy_and_hold", window: str = "test") -> pd.Series:
    row = tests[(tests["interval"] == interval) & (tests["window"] == window) & (tests["versus"] == versus)]
    assert len(row) == 1, (interval, window, versus)
    return row.iloc[0]


def test_every_interval_has_exactly_one_selected_team(selected: dict[str, str]) -> None:
    assert set(selected) == set(INTERVALS)


def test_sharpe_table_matches_metrics(metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    columns = [(iv, WINDOW_COLUMNS[w]) for iv in INTERVALS for w in WINDOW_COLUMNS]
    rows = {row[0].strip("*"): row[1:] for row in markdown_table(DOC13, "| Strategy | 1h 2022")}
    assert set(rows) == set(STRATEGY_ROWS)
    for label, strategy in STRATEGY_ROWS.items():
        for (interval, window), cell in zip(columns, rows[label], strict=True):
            name = selected[interval] if strategy == "agent" else strategy
            expected = result(metrics, interval, window, name)["sharpe"]
            assert parse_number(cell) == pytest.approx(expected, abs=TWO_DECIMALS), (label, interval, window)


def test_test_window_table_matches_the_selected_agents(metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    rows = {row[0]: row[1:] for row in markdown_table(DOC13, "| | Return | Sharpe")}
    for interval in INTERVALS:
        ret, sharpe, drawdown, trades = rows[f"Agent {interval}"]
        r = result(metrics, interval, "test", selected[interval])
        assert parse_number(ret) == pytest.approx(100 * r["total_return"], abs=ONE_DECIMAL), interval
        assert parse_number(sharpe) == pytest.approx(r["sharpe"], abs=TWO_DECIMALS), interval
        assert parse_number(drawdown) == pytest.approx(100 * r["max_drawdown"], abs=ONE_DECIMAL), interval
        assert int(trades) == r["trades"], interval


def test_test_window_table_matches_buy_and_hold_and_sma200(metrics: pd.DataFrame) -> None:
    """Buy-and-hold is quoted as a range over the three candle sizes; SMA200 as '4h / 1D' pairs."""
    rows = {row[0]: row[1:] for row in markdown_table(DOC13, "| | Return | Sharpe")}
    hold = pd.DataFrame([result(metrics, iv, "test", "buy_and_hold") for iv in INTERVALS])
    ret, sharpe, drawdown, _trades = rows["Buy-and-hold"]
    for cell, values, digits in (
        (ret, 100 * hold["total_return"], 0),
        (sharpe, hold["sharpe"], 2),
        (drawdown, 100 * hold["max_drawdown"], 0),
    ):
        rounded = sorted({round(v, digits) for v in values})
        expected = [rounded[-1], rounded[0]] if len(rounded) > 1 else rounded  # docs write the range high to low
        assert numbers(cell) == pytest.approx(expected), (cell, values.tolist())

    ret, sharpe, drawdown, _trades = rows["SMA200 filter 4h / 1D"]
    sma = [result(metrics, iv, "test", "sma200_filter") for iv in ("4h", "1D")]
    assert numbers(ret) == pytest.approx([100 * s["total_return"] for s in sma], abs=ONE_DECIMAL)
    assert numbers(sharpe) == pytest.approx([s["sharpe"] for s in sma], abs=TWO_DECIMALS)
    assert numbers(drawdown) == pytest.approx([100 * s["max_drawdown"] for s in sma], abs=ONE_DECIMAL)


def test_significance_sentence_matches_the_bootstrap(sharpe_tests: pd.DataFrame) -> None:
    for interval in ("4h", "1D"):
        match = re.search(rf"{interval} ({NUMBER}) \[({NUMBER}), ({NUMBER})\],\s+p = ({NUMBER})", DOC13)
        assert match, f"no significance numbers for {interval} in docs/13"
        diff, low, high, p = (parse_number(g) for g in match.groups())
        row = bootstrap(sharpe_tests, interval)
        assert (diff, low, high, p) == pytest.approx(
            (row["sharpe_diff"], row["ci_low"], row["ci_high"], row["p_value"]), abs=TWO_DECIMALS
        )


def next_candle_sharpe(interval: str, window: str = "test") -> float:
    """The agent re-priced one candle after each decision, at the default fee (docs/13 §7)."""
    s = pd.read_csv(RESULTS / "sensitivity.csv")
    row = s[
        (s["interval"] == interval)
        & (s["window"] == window)
        & (s["kind"] == "execution")
        & (s["fee"] == 0.001)
        & (s["slippage_bps"] == 0)
        & (s["delay_bars"] == 1)
    ]
    assert len(row) == 1, interval
    return float(row["sharpe"].iloc[0])


def test_verdict_table_matches_metrics(
    metrics: pd.DataFrame, selected: dict[str, str], sharpe_tests: pd.DataFrame
) -> None:
    """A pass needs the agent above buy-and-hold under both fill timings (docs/13 §4)."""
    rows = markdown_table(DOC13, "| Candles | Same-candle fill")
    assert [row[0] for row in rows] == list(INTERVALS)
    for candles, same, delayed, verdict, significant, beats_sma in rows:
        agent = result(metrics, candles, "test", selected[candles])["sharpe"]
        hold = result(metrics, candles, "test", "buy_and_hold")["sharpe"]
        sma = result(metrics, candles, "test", "sma200_filter")["sharpe"]
        late = next_candle_sharpe(candles)
        assert numbers(same) == pytest.approx([agent, hold], abs=TWO_DECIMALS), candles
        assert numbers(delayed) == pytest.approx([late, hold], abs=TWO_DECIMALS), candles
        assert ("PASS" in verdict) == robust_business_criterion_met(agent, late, hold), candles
        assert (beats_sma == "yes") == (agent > sma), candles
        if agent > hold:
            p = parse_number(re.search(rf"p = ({NUMBER})", significant).group(1))
            assert p == pytest.approx(bootstrap(sharpe_tests, candles)["p_value"], abs=TWO_DECIMALS), candles
            assert significant.startswith("no") == (p >= 0.05), candles


def test_deflated_sharpe_table_matches_results() -> None:
    """Development: Sharpe, PSR, DSR (per-interval / all-interval trial counts). Test window: Sharpe, PSR."""
    dsr = pd.read_csv(RESULTS / "deflated_sharpe.csv")
    for candles, dev_sharpe, dev_psr, deflated, test_sharpe, test_psr in markdown_table(
        DOC13, "| Candles | Development Sharpe"
    ):
        dev = dsr[(dsr["interval"] == candles) & (dsr["window"] == "development")].set_index("trials_counted")
        test = dsr[(dsr["interval"] == candles) & (dsr["window"] == "test")].iloc[0]
        assert parse_number(dev_sharpe) == pytest.approx(dev["sharpe"].iloc[0], abs=TWO_DECIMALS), candles
        assert parse_number(dev_psr) == pytest.approx(dev["psr"].iloc[0], abs=TWO_DECIMALS), candles
        expected = [dev.loc["this interval", "dsr"], dev.loc["all intervals", "dsr"]]
        assert numbers(deflated) == pytest.approx(expected, abs=TWO_DECIMALS), candles
        assert parse_number(test_sharpe) == pytest.approx(test["sharpe"], abs=TWO_DECIMALS), candles
        assert parse_number(test_psr) == pytest.approx(test["psr"], abs=TWO_DECIMALS), candles


def test_forward_test_table_matches_results() -> None:
    fwd = pd.read_csv(RESULTS / "forward_metrics.csv")
    tests = pd.read_csv(RESULTS / "forward_sharpe_tests.csv")
    rows = {row[0].strip("*"): row[1:] for row in markdown_table(DOC13, "| | 1h | 4h | 1D |")}

    def metric(interval: str, strategy: str, execution: str = "same candle") -> pd.Series:
        is_agent = strategy == "agent"
        match = fwd["strategy"].str.startswith("agent:") if is_agent else fwd["strategy"] == strategy
        row = fwd[(fwd["interval"] == interval) & match & (fwd["execution"] == execution)]
        assert len(row) == 1, (interval, strategy, execution)
        return row.iloc[0]

    labels = {
        "Agent, same-candle fill": ("agent", "same candle"),
        "Agent, next-candle fill": ("agent", "next candle"),
        "Buy-and-hold": ("buy_and_hold", "same candle"),
        "SMA200 filter": ("sma200_filter", "same candle"),
        "Cash": ("cash", "same candle"),
    }
    for label, (strategy, execution) in labels.items():
        key = next(k for k in rows if k.startswith(label))
        for interval, cell in zip(("1h", "4h", "1D"), rows[key], strict=True):
            r = metric(interval, strategy, execution)
            ret, sharpe = numbers(cell)
            assert ret == pytest.approx(100 * r["total_return"], abs=ONE_DECIMAL), (label, interval)
            assert sharpe == pytest.approx(r["sharpe"], abs=TWO_DECIMALS), (label, interval)
    for versus, label in (("buy_and_hold", "Agent vs buy-and-hold"), ("sma200_filter", "Agent vs SMA200")):
        key = next(k for k in rows if k.startswith(label))
        for interval, cell in zip(("1h", "4h", "1D"), rows[key], strict=True):
            same = (tests["interval"] == interval) & (tests["versus"] == versus) & (tests["execution"] == "same candle")
            t = tests[same].iloc[0]
            expected = [t["sharpe_diff"], t["ci_low"], t["ci_high"], t["p_value"]]
            assert numbers(cell) == pytest.approx(expected, abs=TWO_DECIMALS), (label, interval)


def headline(metrics: pd.DataFrame, selected: dict[str, str], interval: str) -> tuple[str, str]:
    """(agent, buy-and-hold) test-window Sharpe ratios as the docs print them."""
    agent = result(metrics, interval, "test", selected[interval])["sharpe"]
    hold = result(metrics, interval, "test", "buy_and_hold")["sharpe"]
    return signed(agent), signed(hold)


def test_readme_headline_matches_metrics(metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    # The numbers are matched inside their sentence, so an unrelated "−0.05" elsewhere cannot satisfy the check.
    (a4, h4), (a1d, h1d) = headline(metrics, selected, "4h"), headline(metrics, selected, "1D")
    assert f"on 4h ({a4} vs {h4})" in README
    assert f"1D candles ({a1d} vs {h1d})" in README


def test_conclusions_headline_matches_metrics(metrics: pd.DataFrame, selected: dict[str, str]) -> None:
    (a4, h4), (a1d, h1d), (a1h, h1h) = (headline(metrics, selected, iv) for iv in ("4h", "1D", "1h"))
    assert f"4h {a4} and 1D {a1d} vs {h4} / {h1d} for buy-and-hold; 1h {a1h} vs {h1h}" in DOC08

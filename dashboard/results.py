"""The evaluation's committed results, shaped for the Overview tab.

The dashboard never recomputes the verdict: it reads the CSVs that `run_agent_evaluation.py` and
`run_forward_test.py` wrote, so every number on screen is the number in docs/13. Missing files give an
empty section instead of an error, because the dashboard must still start on a fresh clone.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation.agent_backtest import DEVELOPMENT, TEAM_LABELS, TEAM_NEWS_SCORER, TEAMS, WINDOWS
from src.evaluation.agent_experiments import RESULTS_DIR
from src.evaluation.criteria import robust_business_criterion_met

INTERVALS = ("1h", "4h", "1D")
TEST = "test"
DEFAULT_FEE = 0.001  # sensitivity.csv rows at the headline backtest's fee
CURVE_POINTS = 400  # enough for a smooth line, small enough for a fast page
SIGNIFICANT = 0.05  # bootstrap p-value below which a Sharpe difference counts as significant
# How one candle of delay reads in a sentence ("fails if it fills one day later").
ONE_CANDLE = {"1h": "hour", "4h": "4-hour candle", "1D": "day"}
CANDLE_NAME = {"1h": "1-hour", "4h": "4-hour", "1D": "1-day"}


def _read_csv(name: str, results: Path) -> pd.DataFrame:
    path = results / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _selected_team(results: Path) -> dict[str, str]:
    path = results / "selection.json"
    return json.loads(path.read_text())["team"] if path.exists() else {}


FALLBACK_TEAM = "core"  # candle sizes with no selected team (the live 1m-15m ones) start with the rules only


def default_teams(intervals, results: Path = RESULTS_DIR) -> dict[str, dict]:
    """interval -> the analyst team a new session starts with: the one selected on the development period.

    None of the selected teams uses the quant analyst, so a default session never trains its model.
    """
    selected = _selected_team(results)
    teams = {}
    for iv in intervals:
        name = selected.get(iv, FALLBACK_TEAM)
        if name not in TEAMS:  # a selection.json older than the team list
            name = FALLBACK_TEAM
        teams[iv] = {
            "team": name,
            "label": TEAM_LABELS[name],
            "analysts": TEAMS[name],
            "news_scorer": TEAM_NEWS_SCORER.get(name),
            "selected": selected.get(iv) == name,
        }
    return teams


def _one(df: pd.DataFrame, **match: Any) -> pd.Series | None:
    rows = df
    for column, value in match.items():
        rows = rows[rows[column] == value]
    return rows.iloc[0] if len(rows) == 1 else None


def _next_candle_sharpe(sensitivity: pd.DataFrame, interval: str) -> float | None:
    if sensitivity.empty:
        return None
    row = _one(
        sensitivity, interval=interval, window=TEST, kind="execution", fee=DEFAULT_FEE, slippage_bps=0, delay_bars=1
    )
    return None if row is None else float(row["sharpe"])


def verdict_rows(results: Path = RESULTS_DIR) -> list[dict]:
    """One row per candle size: the docs/13 §4 verdict table, plus drawdowns and the test-window PSR (§5)."""
    metrics = _read_csv("metrics.csv", results)
    tests = _read_csv("sharpe_tests.csv", results)
    sensitivity = _read_csv("sensitivity.csv", results)
    dsr = _read_csv("deflated_sharpe.csv", results)
    teams = _selected_team(results)
    if metrics.empty or not teams:
        return []
    rows = []
    for iv in INTERVALS:
        team = teams.get(iv)
        agent = _one(metrics, interval=iv, window=TEST, strategy=f"agent:{team}")
        hold = _one(metrics, interval=iv, window=TEST, strategy="buy_and_hold")
        sma = _one(metrics, interval=iv, window=TEST, strategy="sma200_filter")
        if agent is None or hold is None or sma is None:
            continue
        late = _next_candle_sharpe(sensitivity, iv)
        test = (
            None if tests.empty else _one(tests, interval=iv, window=TEST, agent=f"agent:{team}", versus="buy_and_hold")
        )
        probabilistic = None if dsr.empty else _one(dsr, interval=iv, window=TEST, team=team)
        passed = late is not None and robust_business_criterion_met(agent["sharpe"], late, hold["sharpe"])
        rows.append(
            {
                "interval": iv,
                "team": team,
                "team_label": TEAM_LABELS.get(team, team),
                "agent_sharpe": agent["sharpe"],
                "next_candle_sharpe": late,
                "bh_sharpe": hold["sharpe"],
                "sma_sharpe": sma["sharpe"],
                "agent_return": agent["total_return"],
                "bh_return": hold["total_return"],
                "agent_max_dd": agent["max_drawdown"],
                "bh_max_dd": hold["max_drawdown"],
                "sma_max_dd": sma["max_drawdown"],
                "trades": int(agent["trades"]),
                "p_value": None if test is None else test["p_value"],
                "psr": None if probabilistic is None else probabilistic["psr"],
                "passed": passed,
                "beats_sma": bool(agent["sharpe"] > sma["sharpe"]),
            }
        )
        rows[-1]["headline"] = row_headline(rows[-1])
    return rows


def _p_text(p: float | None) -> str:
    if p is None:
        return ""
    return f" Significant (p = {p:.2f})." if p < SIGNIFICANT else f" Not statistically significant (p = {p:.2f})."


def row_headline(row: dict) -> str:
    """One plain sentence per candle size, decided by the numbers so it stays true if the results change."""
    late = ONE_CANDLE.get(row["interval"], "candle")
    same_ok = row["agent_sharpe"] > row["bh_sharpe"]
    if row["next_candle_sharpe"] is None:
        verdict = "Beats" if same_ok else "Does not beat"
        return f"{verdict} buy-and-hold at the decision price; the late-fill result is missing, so it cannot pass."
    next_ok = row["next_candle_sharpe"] > row["bh_sharpe"]
    if row["passed"]:
        return f"Beats buy-and-hold even when every trade fills one {late} late." + _p_text(row["p_value"])
    if same_ok and not next_ok:
        return f"Beats buy-and-hold only if each trade fills at the decision price; fails if it fills one {late} later."
    if next_ok:
        return "Beats buy-and-hold only when trades fill late, so it does not count as a pass."
    return f"Lower Sharpe ratio than buy-and-hold after {DEFAULT_FEE:.1%} fees on {row['trades']} trades."


def _loss(fraction: float) -> str:
    """-0.2 -> "−20%", with a true minus sign as on the rest of the page."""
    return f"{fraction:.0%}".replace("-", "\u2212")


def _names(intervals: list[str]) -> str:
    names = [CANDLE_NAME.get(iv, iv) for iv in intervals]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def overall_headline(rows: list[dict]) -> dict[str, str]:
    """The Overview's lead: the verdict first, then the honest qualifiers (significance, risk, the SMA200 rule)."""
    if not rows:
        return {"title": "", "detail": ""}
    passed = [r for r in rows if r["passed"]]
    if not passed:
        title = "Fails on every candle size."
    elif len(passed) == len(rows):
        title = "Passes on every candle size"
    else:
        title = f"Passes on {_names([r['interval'] for r in passed])} candles only"
    if passed:
        significant = [r for r in passed if r["p_value"] is not None and r["p_value"] < SIGNIFICANT]
        if len(significant) == len(passed):
            title += ", and significantly."
        elif not significant:
            title += ", and not significantly."
        else:
            title += f"; significantly on {_names([r['interval'] for r in significant])} only."
    focus = passed or rows
    safer = [r for r in focus if r["agent_max_dd"] > r["bh_max_dd"]]
    detail = []
    if safer:
        losses = ", ".join(
            f"{_loss(r['agent_max_dd'])} vs {_loss(r['bh_max_dd'])}"
            + ("" if len(safer) == 1 else f" ({CANDLE_NAME[r['interval']]})")
            for r in safer
        )
        detail.append(f"Its real benefit is a smaller worst loss: {losses} for buy-and-hold.")
    sma_as_good = [r for r in rows if not r["beats_sma"]]
    if len(sma_as_good) == len(rows):
        detail.append(
            "A simple rule that holds Bitcoin only above its 200-candle average (SMA200) does as well or better."
        )
    elif sma_as_good:
        detail.append(
            f"The simple SMA200 rule does as well or better on {_names([r['interval'] for r in sma_as_good])}."
        )
    return {"title": title, "detail": " ".join(detail)}


def forward_note(rows: list[dict]) -> str:
    """What two months of new data can and cannot say."""
    if not rows:
        return ""
    market = "Bitcoin fell" if all(r["bh_return"] < 0 for r in rows) else "A rising or mixed market"
    cash_best = all(r["cash_return"] >= max(r["agent_return"], r["bh_return"], r["sma_return"]) for r in rows)
    return f"{market} over a short window: too short to confirm the verdict." + (
        " Holding cash beat every strategy." if cash_best else ""
    )


def forward_rows(results: Path = RESULTS_DIR) -> list[dict]:
    """The frozen agent on data after the snapshot (docs/13 §8): agent vs buy-and-hold, SMA200 and cash.

    An interval whose rows are incomplete (an interrupted run) is left out rather than failing the page.
    """
    fwd = _read_csv("forward_metrics.csv", results)
    if fwd.empty:
        return []
    rows = []
    for iv in INTERVALS:
        here = fwd[(fwd["interval"] == iv) & (fwd["execution"] == "same candle")]
        agent = here[here["strategy"].str.startswith("agent:")]
        if len(agent) != 1:
            continue

        hold, sma, cash = (_one(here, strategy=name) for name in ("buy_and_hold", "sma200_filter", "cash"))
        if hold is None or sma is None or cash is None:
            continue
        rows.append(
            {
                "interval": iv,
                "start": agent["start"].iloc[0],
                "end": agent["end"].iloc[0],
                "agent_return": float(agent["total_return"].iloc[0]),
                "bh_return": float(hold["total_return"]),
                "sma_return": float(sma["total_return"]),
                "cash_return": float(cash["total_return"]),
                "agent_sharpe": float(agent["sharpe"].iloc[0]),
                "bh_sharpe": float(hold["sharpe"]),
            }
        )
    return rows


def _thin(curve: pd.Series, points: int = CURVE_POINTS) -> list[dict]:
    step = max(1, math.ceil(len(curve) / points))
    kept = pd.concat([curve.iloc[::step], curve.iloc[-1:]]).loc[lambda s: ~s.index.duplicated(keep="last")]
    return [{"t": t.isoformat(), "v": round(float(v), 2)} for t, v in kept.items()]


def test_window_curves(interval: str = "4h", results: Path = RESULTS_DIR) -> dict[str, list[dict]]:
    """Equity curves of the selected agent, buy-and-hold and the SMA200 filter on the unseen test window."""
    path = results / "equity_curves.parquet"
    team = _selected_team(results).get(interval)
    if not path.exists() or team is None:
        return {}
    curves = pd.read_parquet(path)
    curves = curves[(curves["interval"] == interval) & (curves["window"] == TEST)]
    out = {}
    for key, strategy in (("agent", f"agent:{team}"), ("bh", "buy_and_hold"), ("sma", "sma200_filter")):
        one = curves[curves["strategy"] == strategy].set_index("timestamp")["equity"].sort_index()
        if len(one):
            out[key] = _thin(one)
    return out


def evaluation_summary(results: Path = RESULTS_DIR) -> dict[str, Any]:
    verdict = verdict_rows(results)
    test_start, test_end, _note = WINDOWS[TEST]
    return {
        "test_window": [test_start.date().isoformat(), test_end.date().isoformat()],
        "development": [DEVELOPMENT[0].date().isoformat(), DEVELOPMENT[1].date().isoformat()],
        "verdict": verdict,
        "passed_on": [row["interval"] for row in verdict if row["passed"]],
        "headline": overall_headline(verdict),
        "forward": (forward := forward_rows(results)),
        "forward_note": forward_note(forward),
        "test_curves_4h": test_window_curves("4h", results),
    }

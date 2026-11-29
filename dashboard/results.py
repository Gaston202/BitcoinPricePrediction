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

from src.evaluation.agent_backtest import DEVELOPMENT, WINDOWS
from src.evaluation.agent_experiments import RESULTS_DIR
from src.evaluation.criteria import robust_business_criterion_met

INTERVALS = ("1h", "4h", "1D")
TEST = "test"
DEFAULT_FEE = 0.001  # sensitivity.csv rows at the headline backtest's fee
CURVE_POINTS = 400  # enough for a smooth line, small enough for a fast page


def _read_csv(name: str, results: Path) -> pd.DataFrame:
    path = results / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _selected_team(results: Path) -> dict[str, str]:
    path = results / "selection.json"
    return json.loads(path.read_text())["team"] if path.exists() else {}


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
                "agent_sharpe": agent["sharpe"],
                "next_candle_sharpe": late,
                "bh_sharpe": hold["sharpe"],
                "sma_sharpe": sma["sharpe"],
                "agent_return": agent["total_return"],
                "bh_return": hold["total_return"],
                "agent_max_dd": agent["max_drawdown"],
                "bh_max_dd": hold["max_drawdown"],
                "p_value": None if test is None else test["p_value"],
                "psr": None if probabilistic is None else probabilistic["psr"],
                "passed": passed,
                "beats_sma": bool(agent["sharpe"] > sma["sharpe"]),
            }
        )
    return rows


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
        "forward": forward_rows(results),
        "test_curves_4h": test_window_curves("4h", results),
    }

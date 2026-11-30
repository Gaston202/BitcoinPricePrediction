"""The evaluation's committed results, shaped for the Overview tab.

The dashboard never recomputes a verdict: it reads the CSVs that `run_llm_agent.py evaluate` (the final pick,
docs/15), `run_agent_evaluation.py` and `run_forward_test.py` (the multi-agent trader, docs/13) wrote, so every
number on screen is the number in those docs. Missing files give an empty section instead of an error, because the
dashboard must still start on a fresh clone.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src import config
from src.agents.overview import FALLBACK_TEAM, chosen_teams, team_card
from src.data.external import load_funding
from src.evaluation.agent_backtest import DEVELOPMENT, TEAM_LABELS, WINDOWS
from src.evaluation.agent_experiments import RESULTS_DIR
from src.evaluation.criteria import robust_business_criterion_met
from src.llm_agent.evidence import DEFLATED_FILE
from src.llm_agent.simulate import action_to_positions, simulate_positions

INTERVALS = ("1h", "4h", "1D")
TEST = "test"
DEFAULT_FEE = 0.001  # sensitivity.csv rows at the headline backtest's fee
CURVE_POINTS = 400  # enough for a smooth line, small enough for a fast page
SIGNIFICANT = 0.05  # bootstrap p-value below which a Sharpe difference counts as significant
# How one candle of delay reads in a sentence ("fails if it fills one day later").
ONE_CANDLE = {"1h": "hour", "4h": "4-hour candle", "1D": "day"}
CANDLE_NAME = {"1h": "1-hour", "4h": "4-hour", "1D": "1-day"}

# The project's final pick (docs/15 §5-6): the single LLM agent, prompt v1, Inkling-2-Mini, hourly, long/short.
LLM_RESULTS_DIR = config.PROJECT_ROOT / "reports" / "results" / "llm_agent"
FINAL_PICK = {
    "tag": "v1-Inkling-2-Mini-GGUF",
    "model": "Inkling-2-Mini",
    "interval": "1h",
    "window": TEST,
    "strategy": "llm:long_short",
}
FINAL_RIVALS = {"buy_and_hold": "Buy-and-hold", "trend_long_short": "Trend rule (SMA200)", "multi_agent": "Multi-agent"}


def _read_csv(name: str, results: Path) -> pd.DataFrame:
    path = results / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _selected_team(results: Path) -> dict[str, str]:
    path = results / "selection.json"
    return json.loads(path.read_text())["team"] if path.exists() else {}


def default_teams(intervals) -> dict[str, dict]:
    """interval -> the analyst team a new session starts with: the one selected on the development period.

    None of the selected teams uses the quant analyst, so a default session never trains its model.
    """
    chosen = chosen_teams()
    return {iv: {**team_card(chosen.get(iv, FALLBACK_TEAM)), "selected": iv in chosen} for iv in intervals}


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


def _final_files(results: Path) -> tuple[Path, Path, Path]:
    tag, iv, win = FINAL_PICK["tag"], FINAL_PICK["interval"], FINAL_PICK["window"]
    return (
        results / f"metrics_{tag}.csv",
        results / f"sharpe_tests_{tag}.csv",
        results / f"decisions_{tag}_{iv}_{win}.csv",
    )


def _deflated(results: Path) -> dict[str, float] | None:
    """The final pick's deflated Sharpe ratio and the trials it counts, where that file has been written."""
    path = results / DEFLATED_FILE  # scripts/llm_final_pick_evidence.py dsr (docs/15 §10.2)
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    dsr = _num(d.get("dsr"))
    return None if dsr is None else {"dsr": dsr, "n_trials": int(d["n_trials"])}  # NaN is not valid JSON


def _num(v: Any) -> float | None:
    """A float for JSON; None for a missing value (NaN), which JSON cannot carry."""
    return None if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v) else float(v)


def final_pick_curves(decisions: pd.DataFrame, interval: str) -> dict[str, pd.DataFrame]:
    """The final pick's simulated wallet and buy-and-hold's on the test window, from the cached decisions.

    Same simulator, positions and funding as `run_llm_agent.py evaluate`, so the curve ends where metrics.csv says.
    """
    close, funding = decisions["close"], load_funding()
    agent = simulate_positions(close, action_to_positions(decisions["action"]), interval, funding)
    hold = simulate_positions(close, pd.Series(1.0, index=close.index), interval, funding)
    return {"agent": agent, "bh": hold}


def _final_rows(path: Path) -> pd.DataFrame:
    """The final pick's interval and test window only: evaluate writes every (interval, window) it has decisions for."""
    df = pd.read_csv(path)
    return df[(df["interval"] == FINAL_PICK["interval"]) & (df["window"] == FINAL_PICK["window"])]


POSITION_NAMES = {1.0: "LONG", -1.0: "SHORT", 0.0: "FLAT"}


def final_pick(results: Path = LLM_RESULTS_DIR) -> dict[str, Any] | None:
    """The final pick's committed test-window result, or None where its files are missing.

    A file that is there but lacks a row this needs raises, so the Overview shows that section's error.
    """
    metrics_file, tests_file, decisions_file = _final_files(results)
    if not (metrics_file.exists() and tests_file.exists() and decisions_file.exists()):
        return None
    m = _final_rows(metrics_file).set_index("strategy")
    missing = {FINAL_PICK["strategy"], f"{FINAL_PICK['strategy']} (1-candle delay)", "buy_and_hold"} - set(m.index)
    if missing:
        raise ValueError(f"{metrics_file.name} has no {FINAL_PICK['interval']} test rows for {sorted(missing)}")
    decisions = _decisions(results)
    iv, me = FINAL_PICK["interval"], m.loc[FINAL_PICK["strategy"]]
    late, bh = m.loc[f"{FINAL_PICK['strategy']} (1-candle delay)"], m.loc["buy_and_hold"]
    tests = _final_rows(tests_file)
    vs = tests[tests["strategy"] == FINAL_PICK["strategy"]].set_index("versus")
    curves = final_pick_curves(decisions, iv)
    return {
        **{k: v for k, v in FINAL_PICK.items() if k != "tag"},
        "from": decisions.index.min().isoformat(),
        "to": decisions.index.max().isoformat(),
        "decisions": len(decisions),
        "return": _num(me["total_return"]),
        "sharpe": _num(me["sharpe"]),
        "late_sharpe": _num(late["sharpe"]),
        "max_dd": _num(me["max_drawdown"]),
        "trades": int(me["trades"]),
        "fees": _num(me["fees"]),
        "rivals": [
            {
                "key": key,
                "label": label,
                "return": _num(m.loc[key, "total_return"]),
                "sharpe": _num(m.loc[key, "sharpe"]),
                "max_dd": _num(m.loc[key, "max_drawdown"]) if "max_drawdown" in m else None,
                "p_value": _num(vs.loc[key, "p_value"]) if key in vs.index else None,
            }
            for key, label in FINAL_RIVALS.items()
            if key in m.index
        ],
        "passed": robust_business_criterion_met(me["sharpe"], late["sharpe"], bh["sharpe"]),
        "significant": "buy_and_hold" in vs.index and bool(vs.loc["buy_and_hold", "p_value"] < SIGNIFICANT),
        "deflated": _deflated(results),
        "curves": {name: _thin(sim["equity"]) for name, sim in curves.items()},
        "last_action": POSITION_NAMES[float(action_to_positions(decisions["action"]).iloc[-1])],
        "position_changes": len(position_changes(decisions)),
    }


def _decisions(results: Path) -> pd.DataFrame | None:
    path = _final_files(results)[2]
    return pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"]) if path.exists() else None


def position_changes(decisions: pd.DataFrame) -> list[dict[str, Any]]:
    """Every candle where the final pick's position changed, with the model's written reason for it."""
    pos = action_to_positions(decisions["action"])
    before = pos.shift(fill_value=0.0)
    rows = decisions.assign(pos=pos, before=before).loc[pos != before]
    return [
        {
            "i": int(decisions.index.get_loc(t)),
            "t": t.isoformat(),
            "from": POSITION_NAMES[float(r["before"])],
            "to": POSITION_NAMES[float(r["pos"])],
            "close": round(float(r["close"]), 2),
            "reason": str(r["reason"]),
        }
        for t, r in rows.iterrows()
    ]


def final_pick_replay(results: Path = LLM_RESULTS_DIR) -> dict[str, Any] | None:
    """The final pick's test window candle by candle, for the Overview's replay: no model runs, only cached decisions.

    Hourly arrays (epoch seconds, close, both wallets) plus the position changes; the same simulator as
    `run_llm_agent.py evaluate`, so the last wallet value is the one in metrics.csv.
    """
    decisions = _decisions(results)
    if decisions is None:
        return None
    curves = final_pick_curves(decisions, FINAL_PICK["interval"])
    return {
        "interval": FINAL_PICK["interval"],
        "t": [int(t.timestamp()) for t in decisions.index],
        "close": decisions["close"].round(2).tolist(),
        "agent": curves["agent"]["equity"].round(2).tolist(),
        "bh": curves["bh"]["equity"].round(2).tolist(),
        "changes": position_changes(decisions),
    }


def _final_pick_or_error() -> dict[str, Any] | None:
    """The final pick, or its error: a broken final-pick file must not blank the multi-agent sections."""
    try:
        return final_pick()
    except Exception as exc:  # noqa: BLE001 - shown in the final pick's own section
        return {"error": f"{type(exc).__name__}: {exc}"}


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
        "final_pick": _final_pick_or_error(),
    }

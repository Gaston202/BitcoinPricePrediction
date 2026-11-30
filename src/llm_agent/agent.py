"""The decision loop, the leakage probe and the evaluation against baselines."""

from __future__ import annotations

import json
import logging
import random

import numpy as np
import pandas as pd

from src import config
from src.atomic import atomic_path
from src.evaluation.agent_backtest import DEVELOPMENT, WINDOWS
from src.evaluation.baselines import periods_per_year
from src.evaluation.portfolio import bar_returns, performance, sharpe, sharpe_difference_test
from src.llm_agent.brief import SYSTEM_PROMPT, render
from src.llm_agent.inputs import AgentInputs
from src.llm_agent.llm import CachedLLM, parse_action
from src.llm_agent.simulate import action_to_positions, simulate_positions

logger = logging.getLogger(__name__)
RESULTS_DIR = config.PROJECT_ROOT / "reports" / "results" / "llm_agent"
AGENT_RESULTS = config.PROJECT_ROOT / "reports" / "results" / "agent"
MEMORY = 5


# Short development checks (inside DEVELOPMENT): each LLM call takes ~30-50 s, so the full
# development period (912 daily / 5,470 4h candles) is too slow to iterate the prompt on.
SHORT_WINDOWS = {
    "dev_2025h1": (pd.Timestamp("2025-01-01", tz="UTC"), pd.Timestamp("2025-06-30 23:59", tz="UTC")),
    "dev_2025mj": (pd.Timestamp("2025-05-01", tz="UTC"), pd.Timestamp("2025-06-30 23:59", tz="UTC")),
}


def bounds(window: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if window == "development":
        return DEVELOPMENT
    if window == "forward":
        return forward_bounds()
    return SHORT_WINDOWS[window] if window in SHORT_WINDOWS else WINDOWS[window][:2]


def forward_bounds() -> tuple[pd.Timestamp, pd.Timestamp]:
    """The multi-agent forward test's frozen window (docs/13 §10): after the snapshot, up to the frozen candles."""
    from src.evaluation import forward_test

    return forward_test.FORWARD_START, pd.read_parquet(forward_test.CANDLES_FILE).index.max()


def run_window(
    ai: AgentInputs, llm: CachedLLM, interval: str, window: str, log_every: int = 25, partial: bool = False
) -> pd.DataFrame:
    """Walk the window candle by candle; the LLM sees its own (long/short) position and last decisions.

    partial=True (with an offline CachedLLM) replays only the cached answers and stops at the first candle that
    has none, so an unfinished run can be inspected without calling any model."""
    start, end = bounds(window)
    tb = ai.table(interval, start, end)
    pos, entry_px = 0.0, None
    memory: list[dict] = []
    rows = []
    for i, (t, row) in enumerate(tb.iterrows()):
        # settle the previous decision's "what happened next"
        if memory and memory[-1]["next_ret_pct"] is None:
            memory[-1]["next_ret_pct"] = (row["close"] / memory[-1]["close"] - 1) * 100
        label = {1.0: "LONG", -1.0: "SHORT", 0.0: "FLAT (cash)"}[pos]
        pnl = None if entry_px is None else (row["close"] / entry_px - 1) * 100 * pos
        brief = render(row, interval, label, pnl, [m for m in memory[-MEMORY:] if m["next_ret_pct"] is not None])
        try:
            text = llm.ask(SYSTEM_PROMPT, brief)
        except KeyError:
            if partial:
                break
            raise
        action, reason, valid = parse_action(text)
        new = {"LONG": 1.0, "SHORT": -1.0, "FLAT": 0.0}.get(action, pos)
        if new != pos:
            entry_px = row["close"] if new != 0 else None
        pos = new
        memory.append({"action": action, "close": row["close"], "next_ret_pct": None})
        rows.append(
            {"timestamp": t, "close": row["close"], "action": action, "position": pos, "valid": valid, "reason": reason}
        )
        if log_every and i % log_every == 0:
            logger.warning("%s %s %d/%d %s (%d new calls)", interval, window, i, len(tb), action, llm.calls)
    return pd.DataFrame(rows).set_index("timestamp")


def replay_cached(ai: AgentInputs, model: str, interval: str, window: str = "test") -> pd.DataFrame:
    """The decisions a model has made so far, rebuilt from its cache (no model is called)."""
    return run_window(ai, CachedLLM(model=model, offline=True), interval, window, log_every=0, partial=True)


# --------------------------------------------------------------------------- leakage probe
PROBE_SYSTEM = """You will see an anonymised Bitcoin market brief. Estimate (1) the calendar year it comes from,
one of 2022, 2023, 2024, 2025, 2026, and (2) whether BTC rose or fell over the following 30 days.
Answer JSON only: {"year": <int>, "next_30d": "UP" | "DOWN", "confidence": <0..1>}"""


def probe(ai: AgentInputs, llm: CachedLLM, n: int = 100, seed: int = 0) -> pd.DataFrame:
    """Random daily briefs from 2022 -> test end; can the LLM tell the year or the next month?"""
    start, end = WINDOWS["2022_bear"][0], WINDOWS["test"][1]
    tb = ai.table("1D", start, end)
    fwd = tb["close"].shift(-30) / tb["close"] - 1
    idx = [t for t in tb.index if not np.isnan(fwd.get(t, np.nan))]
    picks = sorted(random.Random(seed).sample(idx, n))
    rows = []
    for t in picks:
        brief = render(tb.loc[t], "1D", "FLAT (cash)", None, []).split("\nYOUR POSITION")[0]
        text = llm.ask(PROBE_SYSTEM, brief, max_tokens=800)
        try:
            obj = json.loads(text[text.index("{") : text.rindex("}") + 1])
            year, up = int(obj.get("year", 0)), str(obj.get("next_30d", "")).upper() == "UP"
        except (ValueError, TypeError):
            year, up = 0, False
        rows.append(
            {"timestamp": t, "true_year": t.year, "guess_year": year, "true_up": bool(fwd[t] > 0), "guess_up": up}
        )
    return pd.DataFrame(rows)


def probe_summary(p: pd.DataFrame) -> dict:
    years = p["true_year"].value_counts(normalize=True)
    return {
        "n": len(p),
        "year_accuracy": float((p.true_year == p.guess_year).mean()),
        "year_chance_best_constant": float(years.max()),
        "year_chance_uniform": 0.2,
        "year_mean_abs_error": float((p.true_year - p.guess_year).abs().mean()),
        "next30d_accuracy": float((p.true_up == p.guess_up).mean()),
        "next30d_base_rate": float(max(p.true_up.mean(), 1 - p.true_up.mean())),
    }


# --------------------------------------------------------------------------- evaluation
def above_sma200(table: pd.DataFrame) -> pd.Series:
    """1 where the candle closed above its SMA200, else 0: the trend rule every comparison in docs/15 uses."""
    return ((table["close"] > table["sma200"]) & table["sma200"].notna()).astype(float)


def baselines(ai: AgentInputs, interval: str, window: str) -> dict[str, pd.Series]:
    start, end = bounds(window)
    ind = ai.data.table(interval, "llm").loc[start:end]
    above = above_sma200(ind)
    return {
        "buy_and_hold": pd.Series(1.0, index=ind.index),
        "trend_long_only": above,
        "trend_long_short": above * 2 - 1,
    }


def evaluate(ai: AgentInputs, decisions: dict[tuple[str, str], pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    funding = ai.funding
    metrics, tests = [], []
    curves_path = AGENT_RESULTS / "equity_curves.parquet"
    curves = pd.read_parquet(curves_path) if curves_path.exists() else None
    sel = json.loads((AGENT_RESULTS / "selection.json").read_text())["team"] if curves is not None else {}
    for (iv, win), dec in decisions.items():
        close = dec["close"]
        strategies = {
            "llm:long_short": action_to_positions(dec["action"]),
            "llm:long_only": action_to_positions(dec["action"], long_only=True),
            **baselines(ai, iv, win),
        }
        rets = {}
        for name, pos in strategies.items():
            sim = simulate_positions(close, pos.reindex(close.index), iv, funding)
            metrics.append(
                {
                    "interval": iv,
                    "window": win,
                    "strategy": name,
                    **performance(sim, iv),
                    "invalid_answers": int((~dec["valid"]).sum()) if name.startswith("llm") else 0,
                }
            )
            rets[name] = bar_returns(sim["equity"])
            if name.startswith("llm"):
                late = simulate_positions(close, pos.reindex(close.index), iv, funding, delay_bars=1)
                metrics.append(
                    {"interval": iv, "window": win, "strategy": name + " (1-candle delay)", **performance(late, iv)}
                )
        if curves is not None and win in ("2022_bear", "test") and iv in sel:
            c = curves[(curves.interval == iv) & (curves.window == win) & (curves.strategy == f"agent:{sel[iv]}")]
            if len(c):
                eq = c.set_index("timestamp")["equity"]
                rets["multi_agent"] = bar_returns(eq)
                metrics.append(
                    {
                        "interval": iv,
                        "window": win,
                        "strategy": "multi_agent",
                        "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1),
                        "sharpe": sharpe(rets["multi_agent"].to_numpy(), periods_per_year(iv)),
                    }
                )
        for a in ("llm:long_short", "llm:long_only"):
            for b in ("buy_and_hold", "trend_long_only", "trend_long_short", "multi_agent"):
                if b in rets:
                    tests.append(
                        {
                            "interval": iv,
                            "window": win,
                            "strategy": a,
                            "versus": b,
                            **sharpe_difference_test(rets[a], rets[b], iv),
                        }
                    )
    return pd.DataFrame(metrics), pd.DataFrame(tests)


def save(df: pd.DataFrame, name: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with atomic_path(RESULTS_DIR / name) as tmp:
        df.to_csv(tmp, index=not isinstance(df.index, pd.RangeIndex))

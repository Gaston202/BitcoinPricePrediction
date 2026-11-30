"""Evidence for the final pick (docs/15 §10). The pick itself stays frozen: prompt v1, Inkling-2-Mini, 1h, long/short.

* `forward_inputs`       the agent's inputs over the snapshot plus the multi-agent forward test's frozen data
                         (docs/13 §10), so the forward run reads the same candles, funding, Fear & Greed and
                         Hacker News headlines, through the same brief code (same scrubbing).
* `trend_control`        "isn't it just the trend rule?": long/short on the same daily SMA200 distance the agent
                         reads, with a band and a minimum hold chosen on the development period only.
* `test_window_trials`   every model run on the test window, for the final pick's deflated Sharpe.
* `compare`              the agent against its rivals on one window, with the paired bootstrap.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from src.evaluation.agent_backtest import DEVELOPMENT, MarketData
from src.evaluation.baselines import periods_per_year
from src.evaluation.deflated_sharpe import deflated_sharpe
from src.evaluation.portfolio import bar_returns, performance, sharpe_difference_test
from src.llm_agent.agent import above_sma200
from src.llm_agent.inputs import AgentInputs, sma200_distance_pct
from src.llm_agent.simulate import action_to_positions, simulate_positions

INTERVAL = "1h"
FINAL_MODEL = "studio/unsloth/Inkling-2-Mini-GGUF"

# Trend control grid (development period only). Band: % distance to the daily SMA200 needed to switch side;
# minimum hold: hours before the position may change again.
CONTROL_BANDS_PCT = (0.0, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0)
CONTROL_MIN_HOLD_HOURS = (0, 24, 72, 168, 336, 720)
# The user's spec: about as many position changes as the agent (its rate on the test window, from its decisions).
# A configuration qualifies when its development rate is within this factor of that rate; returns play no part.
CHANGE_RATE_FACTOR = 2.0
DEFLATED_FILE = "final_pick_deflated_sharpe.json"  # read by the dashboard (dashboard/results.py)

# Runs on the test window that were stopped early (docs/15 §6): they still count as trials.
STOPPED_EARLY = {"baidu/ernie-5.5-flash-preview:free": INTERVAL, "ollama/qwen3:8b": INTERVAL}
VARIANTS = {"llm:long_short": False, "llm:long_only": True}  # strategy -> long_only


# --------------------------------------------------------------------------- forward inputs
def forward_inputs() -> AgentInputs:
    """AgentInputs over snapshot + frozen forward data. On-chain and stablecoin files already reach November."""
    from src.evaluation import forward_test as ft

    ai = AgentInputs(ft.load_market_data(ft.load_config()))
    ai.funding = ft.extend_frozen(ai.funding, ft.FUNDING_FILE, "funding_rate")
    ai.fng = ft.extend_frozen(ai.fng, ft.FEAR_GREED_FILE, "fear_greed")
    headlines = pd.concat([ai.headlines, pd.read_parquet(ft.HEADLINES_FILE)], ignore_index=True)
    ai.headlines = headlines.drop_duplicates(subset=["seen_at", "title"], keep="last")  # one copy at the seam
    return ai


# --------------------------------------------------------------------------- trend control
def trend_control_positions(dist_pct: pd.Series, band_pct: float, min_hold: int) -> pd.Series:
    """+1 above +band, -1 below -band, otherwise keep; no change within `min_hold` candles of the last one.

    Starts in cash, like the agent. A missing distance (SMA200 warm-up) keeps the position."""
    pos, since, out = 0.0, min_hold, np.empty(len(dist_pct))  # `since`: candles since the last change
    for i, d in enumerate(dist_pct.to_numpy()):
        since += 1
        want = pos if np.isnan(d) else 1.0 if d > band_pct else -1.0 if d < -band_pct else pos
        if want != pos and since >= min_hold:
            pos, since = want, 0
        out[i] = pos
    return pd.Series(out, index=dist_pct.index)


def daily_trend(data: MarketData, start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """Hourly closes and the daily SMA200 distance the agent's brief shows at each hourly decision."""
    close = data.table(INTERVAL, "llm").loc[start:end, "close"]
    decided_at = close.index + pd.Timedelta(INTERVAL)
    return close, pd.Series(sma200_distance_pct(data, "1D", decided_at), index=close.index)


def position_changes(pos: pd.Series) -> int:
    return int((pos != pos.shift(fill_value=0.0)).sum())


def tune_trend_control(data: MarketData, funding: pd.Series, changes_per_hour: float) -> pd.DataFrame:
    """Every grid configuration on the development period; `chosen` marks the one the control uses.

    Rule (fixed before looking): among configurations whose rate of position changes is within
    CHANGE_RATE_FACTOR of the agent's (`changes_per_hour`), the highest development Sharpe."""
    close, dist = daily_trend(data, *DEVELOPMENT)
    target = changes_per_hour * len(close)
    rows = []
    for band, hold in itertools.product(CONTROL_BANDS_PCT, CONTROL_MIN_HOLD_HOURS):
        pos = trend_control_positions(dist, band, hold)
        sim = simulate_positions(close, pos, INTERVAL, funding)
        changes = position_changes(pos)
        rows.append(
            {
                "band_pct": band,
                "min_hold_hours": hold,
                "position_changes": changes,
                "qualifies": target / CHANGE_RATE_FACTOR <= changes <= target * CHANGE_RATE_FACTOR,
                **performance(sim, INTERVAL),
            }
        )
    grid = pd.DataFrame(rows)
    if not grid["qualifies"].any():
        raise ValueError(f"no configuration trades about as often as the agent ({target:.0f} changes) on development")
    grid["chosen"] = False
    grid.loc[grid[grid["qualifies"]]["sharpe"].idxmax(), "chosen"] = True
    return grid


def chosen_control(grid: pd.DataFrame) -> tuple[float, int]:
    row = grid[grid["chosen"]].iloc[0]
    return float(row["band_pct"]), int(row["min_hold_hours"])


# --------------------------------------------------------------------------- comparison on one window
def rival_positions(data: MarketData, start, end, band: float, hold: int) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Hourly closes and every rival's positions: buy-and-hold, the 1h and 1D SMA200 rules, the tuned control."""
    close, dist = daily_trend(data, start, end)
    above_1h = above_sma200(data.table(INTERVAL, "llm").loc[start:end])  # the same rule as agent.baselines
    return close, {
        "buy_and_hold": pd.Series(1.0, index=close.index),
        "trend_1h_long_short": above_1h * 2 - 1,
        "sma200_1D_long_short": trend_control_positions(dist, 0.0, 0),
        "trend_control": trend_control_positions(dist, band, hold),
    }


def compare(
    close: pd.Series, positions: dict[str, pd.Series], funding: pd.Series, window: str, agent: str | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics of every strategy, and the paired bootstrap of `agent` (if given) against each of the others.

    With an agent, each row also says how often that strategy holds the agent's position (by name, not row order)."""
    metrics, rets = [], {}
    for name, pos in positions.items():
        sim = simulate_positions(close, pos.reindex(close.index), INTERVAL, funding)
        rets[name] = bar_returns(sim["equity"])
        row = {"window": window, "strategy": name, "position_changes": position_changes(pos)}
        if agent:
            row["agrees_with_agent"] = agreement(positions[agent], pos)
        metrics.append({**row, **performance(sim, INTERVAL)})
        if name == agent:
            late = simulate_positions(close, pos.reindex(close.index), INTERVAL, funding, delay_bars=1)
            metrics.append({**row, "strategy": name + " (1-candle delay)", **performance(late, INTERVAL)})
    tests = [
        {"window": window, "strategy": agent, "versus": other, **sharpe_difference_test(rets[agent], r, INTERVAL)}
        for other, r in rets.items()
        if agent and other != agent
    ]
    return pd.DataFrame(metrics), pd.DataFrame(tests)


def agreement(a: pd.Series, b: pd.Series) -> float:
    """Share of hours two strategies hold the same position."""
    b = b.reindex(a.index)  # both hourly over the same window; reindex also bridges us/ns timestamp units
    return float((a == b)[b.notna()].mean())


# --------------------------------------------------------------------------- deflated Sharpe
def test_window_trials(
    metrics: dict[str, pd.DataFrame], stopped_early: dict[str, pd.DataFrame], funding: pd.Series
) -> pd.DataFrame:
    """One row per strategy tried on the test window: each model x interval run, long/short and long-only.

    `metrics`: model -> its metrics_*.csv (completed runs). `stopped_early`: model -> its cached decisions,
    simulated here over the hours they cover. The one-candle-delay rows are stress tests of the same decisions,
    not separate choices, so they are not counted. Sharpe ratios are put on the hourly scale (per candle)."""
    rows = []
    for model, m in metrics.items():
        test = m[(m["window"] == "test") & m["strategy"].isin(list(VARIANTS))]
        for r in test.itertuples():
            row = {"model": model, "interval": r.interval, "strategy": r.strategy, "complete": True}
            rows.append({**row, "sharpe": r.sharpe})
    for model, dec in stopped_early.items():
        if dec.empty:
            raise ValueError(f"no cached decisions for {model}: its run cannot be counted as a trial")
        for strategy, long_only in VARIANTS.items():
            pos = action_to_positions(dec["action"], long_only=long_only)
            sim = simulate_positions(dec["close"], pos, INTERVAL, funding)
            rows.append(
                {
                    "model": model,
                    "interval": INTERVAL,
                    "strategy": strategy,
                    "complete": False,
                    "sharpe": performance(sim, INTERVAL)["sharpe"],
                }
            )
    out = pd.DataFrame(rows)
    out["sharpe_per_hour"] = out["sharpe"] / np.sqrt(periods_per_year(INTERVAL))
    return out


DSR_CONFIDENCE = 0.95
MAX_TRIALS_SEARCHED = 1_000_000


def trials_to_break(returns: np.ndarray, spread_from: np.ndarray, level: float = DSR_CONFIDENCE) -> int | None:
    """Smallest trial count at which the DSR falls below `level` (the DSR only falls as trials are added)."""

    def below(n: int) -> bool:
        return deflated_sharpe(returns, spread_from, n)["dsr"] < level

    lo = hi = 2
    while not below(hi):
        if hi >= MAX_TRIALS_SEARCHED:
            return None
        lo, hi = hi, hi * 2
    while hi - lo > 1:  # below(hi) holds; below(lo) does not, unless lo is the starting count
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if below(mid) else (mid, hi)
    return lo if below(lo) else hi


def final_pick_dsr(returns: np.ndarray, trials: pd.DataFrame) -> dict:
    """The final pick's DSR: every trial is counted, the noise level comes from the full-window trials.

    A run stopped after 40 or 100 days has a Sharpe ratio on a much shorter, different stretch of the window,
    so it is not comparable in scale; mixing it into the spread is reported too (`dsr_spread_all_trials`).
    This follows src/evaluation/deflated_sharpe.expected_max_sharpe: count them, keep the comparable spread."""
    n = len(trials)
    complete = trials.loc[trials["complete"], "sharpe_per_hour"].to_numpy()
    every = trials["sharpe_per_hour"].to_numpy()
    return {
        **deflated_sharpe(returns, complete, n),
        "trials_in_spread": len(complete),
        "dsr_spread_all_trials": deflated_sharpe(returns, every, n)["dsr"],
        "trials_for_dsr_below_95pct": trials_to_break(returns, complete),
    }

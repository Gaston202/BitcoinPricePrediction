"""Rules-based strategy built on the team's two models only, no agent (docs/14_rule_strategy.md).

Inputs, all known at close[t] of a 1h candle:
    p_up      the selected direction model (1h binary LightGBM, Platt-calibrated, src/agents/quant.py)
    low_q10   10% quantile of log(low[t+1] / close[t])   } the selected range model
    high_q90  90% quantile of log(high[t+1] / close[t])  } (src/modeling/selected_price_model.json)

Rules (agreed 2026-11-29), evaluated at every 1h close:
    flat -> long   p_up > entry                       (trend-gated variant: also close > sma200)
    long -> flat   p_up < exit, or close <= stop, or close >= target   (trend-gated: or close < sma200)
    stop   = close_entry * exp(k * low_q10)    fixed at entry
    target = close_entry * exp(k * high_q90)   fixed at entry
No minimum hold, no cooldown: after an exit it re-enters on the next candle that clears `entry`.

Both models are retrained on candles strictly before each window starts, and the parameters
(entry, exit, k) are chosen on the DEVELOPMENT period only, exactly like the agent.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.atomic import atomic_path
from src.evaluation.agent_backtest import DEVELOPMENT, WINDOWS, MarketData, window_table
from src.evaluation.portfolio import (
    STRATEGIES,
    bar_returns,
    performance,
    run_baseline,
    sharpe_difference_test,
    simulate_exposure,
)

RESULTS_DIR = config.PROJECT_ROOT / "reports" / "results" / "rule"
AGENT_RESULTS = config.PROJECT_ROOT / "reports" / "results" / "agent"
PRICE_CHOICE_PATH = config.PROJECT_ROOT / "src" / "modeling" / "selected_price_model.json"
INTERVAL = "1h"
DEV = "development"
CAL_SHARE = 0.15  # last 15% of pre-window rows recalibrate the bands (split conformal), as in phase 4
VARIANTS = ("pure", "trend_gated")
GRID = {"entry": (0.52, 0.55, 0.58), "exit": (0.45, 0.48, 0.50), "k": (1.0, 2.0, 3.0)}
# (name, simulate_exposure overrides) for the robustness checks
STRESS = {
    "fee_0.05%": {"fee": 0.0005},
    "fee_0.2%": {"fee": 0.002},
    "fee_0.2%+10bp": {"fee": 0.002, "slippage_bps": 10},
    "delay_1_candle": {"delay_bars": 1},
}


# --------------------------------------------------------------------------- range model
def range_feature_table(hourly: pd.DataFrame) -> pd.DataFrame:
    """Candidate pool + HAR range features for 1h bars, the inputs of the selected range model."""
    from src.features.short_term import candidate_pool
    from src.modeling.price_targets import range_features

    bars = hourly.dropna(subset=["close"])
    feats = candidate_pool(bars, bars, 1).join(range_features(bars, 1))
    return feats.replace([np.inf, -np.inf], np.nan)


@dataclass
class RangeModel:
    """10% low band and 90% high band of the next 1h candle, as log distances from close[t]."""

    models: dict  # "low" / "high" -> fitted LGBMRegressor (quantile)
    features: dict  # "low" / "high" -> feature list
    shift: dict  # "low" / "high" -> conformal shift added to the raw quantile
    cutoff: pd.Timestamp
    n_train: int

    def bands(self, feats: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for side, col in (("low", "low_q10"), ("high", "high_q90")):
            X = feats[self.features[side]]
            ok = X.notna().all(axis=1)
            s = pd.Series(np.nan, index=feats.index)
            if ok.any():
                s[ok] = self.models[side].predict(X[ok]) + self.shift[side]
            out[col] = s
        bands = pd.DataFrame(out)
        # A stop above the close or a target below it would exit at once: clip to the right side.
        bands["low_q10"] = bands["low_q10"].clip(upper=0.0)
        bands["high_q90"] = bands["high_q90"].clip(lower=0.0)
        return bands


def train_range_model(
    hourly: pd.DataFrame, cutoff: pd.Timestamp, feats: pd.DataFrame | None = None, seed: int = 0
) -> RangeModel:
    """Fit the selected quantile models on candles before `cutoff` (one-candle embargo) with the
    saved hyperparameters and features, then shift each band on the last 15% (split conformal)."""
    from src.modeling.price_targets import price_targets, quantile_model

    choice = json.loads(PRICE_CHOICE_PATH.read_text())["models"]
    feats = range_feature_table(hourly) if feats is None else feats
    targets = price_targets(hourly.dropna(subset=["close"]), 1).reindex(feats.index)
    models, features, shift, n = {}, {}, {}, 0
    for side, target, alpha in (("low", "low_next", 0.1), ("high", "high_next", 0.9)):
        spec = choice[f"1h_{target}"]
        cols = spec["band_features"]
        y = targets[target]
        keep = (feats.index < cutoff - pd.Timedelta("1h")) & y.notna() & feats[cols].notna().all(axis=1)
        X, y = feats.loc[keep, cols], y[keep]
        if len(X) < 2_000:
            raise ValueError(f"only {len(X)} rows before {cutoff} for the {side} band")
        split = int(len(X) * (1 - CAL_SHARE))
        m = quantile_model(alpha, spec["band_params"], seed).fit(X.iloc[:split], y.iloc[:split])
        resid = y.iloc[split:].to_numpy() - m.predict(X.iloc[split:])
        shift[side] = float(np.quantile(resid, alpha))
        models[side], features[side], n = m, cols, len(X)
    return RangeModel(models, features, shift, cutoff, n)


# --------------------------------------------------------------------------- the rules
def rule_targets(seg: pd.DataFrame, entry: float, exit: float, k: float, trend_gated: bool = False) -> pd.Series:
    """Target exposure (0 or 1) per candle. `seg` needs close, p_up, low_q10, high_q90 (+ sma200 if gated)."""
    close = seg["close"].to_numpy()
    p = seg["p_up"].to_numpy()
    lo, hi = seg["low_q10"].to_numpy(), seg["high_q90"].to_numpy()
    if trend_gated:
        above = ((seg["close"] > seg["sma200"]) & seg["sma200"].notna()).to_numpy()
    else:
        above = np.ones(len(seg), bool)
    out = np.zeros(len(seg))
    long, stop, take = False, 0.0, 0.0
    for i in range(len(seg)):
        if long:
            if close[i] <= stop or close[i] >= take or (not np.isnan(p[i]) and p[i] < exit) or not above[i]:
                long = False
        elif not (np.isnan(p[i]) or np.isnan(lo[i]) or np.isnan(hi[i])) and p[i] > entry and above[i]:
            long = True
            stop, take = close[i] * np.exp(k * lo[i]), close[i] * np.exp(k * hi[i])
        out[i] = 1.0 if long else 0.0
    return pd.Series(out, index=seg.index)


def direction_targets(seg: pd.DataFrame, entry: float, exit: float) -> pd.Series:
    """Direction model only: long when P(up) > entry, flat when P(up) < exit, otherwise keep."""
    p = seg["p_up"]
    signal = pd.Series(np.where(p > entry, 1.0, np.where(p < exit, 0.0, np.nan)), index=seg.index)
    return signal.ffill().fillna(0.0)


# Binance spot taker fees per side (late 2026; market orders at the close are taker orders).
BINANCE_FEES = {
    "zero (reference)": 0.0,
    "VIP3 + BNB (0.045%)": 0.00045,
    "VIP3 (0.060%)": 0.0006,
    "regular + BNB (0.075%)": 0.00075,
    "regular (0.100%)": 0.001,
}
DIRECTION_GRID = {"entry": (0.52, 0.55, 0.58, 0.60), "exit": (0.40, 0.45, 0.48, 0.50)}


def direction_only(rd: RuleData, windows=(DEV, "2022_bear", "test")) -> pd.DataFrame:
    """For each Binance fee level: tune (entry, exit) on development at that fee, then report every window."""
    segs = {w: rd.segment(w) for w in windows}
    grid_pts = [
        dict(zip(DIRECTION_GRID, v, strict=False)) for v in itertools.product(*DIRECTION_GRID.values()) if v[1] < v[0]
    ]
    rows = []
    for label, fee in BINANCE_FEES.items():
        dev = [
            (
                p,
                performance(
                    simulate_exposure(segs[DEV]["close"], direction_targets(segs[DEV], **p), fee=fee), INTERVAL
                )["sharpe"],
            )
            for p in grid_pts
        ]
        best = max(dev, key=lambda x: x[1])[0]
        for w, seg in segs.items():
            sim = simulate_exposure(seg["close"], direction_targets(seg, **best), fee=fee)
            bh = simulate_exposure(seg["close"], pd.Series(1.0, index=seg.index), fee=fee)
            test = sharpe_difference_test(bar_returns(sim["equity"]), bar_returns(bh["equity"]), INTERVAL)
            m = performance(sim, INTERVAL)
            rows.append(
                {
                    "fee_level": label,
                    "fee": fee,
                    "window": w,
                    **best,
                    **m,
                    "bh_sharpe": performance(bh, INTERVAL)["sharpe"],
                    "vs_bh_diff": test["sharpe_diff"],
                    "vs_bh_p": test["p_value"],
                }
            )
    return pd.DataFrame(rows)


def trailing_targets(seg: pd.DataFrame, entry: float, exit: float, k: float) -> pd.Series:
    """Direction model + a trailing stop from the range model, no take-profit.

    flat -> long  P(up) > entry
    long -> flat  P(up) < exit, or close <= stop
    stop          set at entry to close * exp(k * low_q10), then every hour raised to
                  max(stop, close * exp(k * low_q10)); it never moves down.
    """
    close, p, lo = seg["close"].to_numpy(), seg["p_up"].to_numpy(), seg["low_q10"].to_numpy()
    out = np.zeros(len(seg))
    long, stop = False, 0.0
    for i in range(len(seg)):
        if long:
            if close[i] <= stop or (not np.isnan(p[i]) and p[i] < exit):
                long = False
            elif not np.isnan(lo[i]):
                stop = max(stop, close[i] * np.exp(k * lo[i]))
        elif not (np.isnan(p[i]) or np.isnan(lo[i])) and p[i] > entry:
            long, stop = True, close[i] * np.exp(k * lo[i])
        out[i] = 1.0 if long else 0.0
    return pd.Series(out, index=seg.index)


TRAIL_GRID = {"entry": (0.52, 0.55, 0.58), "exit": (0.45, 0.48, 0.50), "k": (1.0, 2.0, 3.0, 5.0)}
TRAIL_FEES = {k: BINANCE_FEES[k] for k in ("zero (reference)", "regular + BNB (0.075%)", "regular (0.100%)")}


def trailing_stop(rd: RuleData, windows=(DEV, "2022_bear", "test")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(results, grid): per fee level, tune on development, report each window vs buy-and-hold."""
    segs = {w: rd.segment(w) for w in windows}
    pts = [dict(zip(TRAIL_GRID, v, strict=False)) for v in itertools.product(*TRAIL_GRID.values())]
    rows, grid_rows = [], []
    for label, fee in TRAIL_FEES.items():
        for w, seg in segs.items():
            for p in pts:
                sim = simulate_exposure(seg["close"], trailing_targets(seg, **p), fee=fee)
                grid_rows.append({"fee_level": label, "fee": fee, "window": w, **p, **performance(sim, INTERVAL)})
        g = pd.DataFrame(grid_rows)
        dev = g[(g.fee_level == label) & (g.window == DEV)].sort_values("sharpe", ascending=False).iloc[0]
        best = {"entry": float(dev["entry"]), "exit": float(dev["exit"]), "k": float(dev["k"])}
        for w, seg in segs.items():
            sim = simulate_exposure(seg["close"], trailing_targets(seg, **best), fee=fee)
            bh = simulate_exposure(seg["close"], pd.Series(1.0, index=seg.index), fee=fee)
            t = sharpe_difference_test(bar_returns(sim["equity"]), bar_returns(bh["equity"]), INTERVAL)
            rows.append(
                {
                    "fee_level": label,
                    "fee": fee,
                    "window": w,
                    **best,
                    **performance(sim, INTERVAL),
                    "bh_sharpe": performance(bh, INTERVAL)["sharpe"],
                    "vs_bh_diff": t["sharpe_diff"],
                    "vs_bh_ci_low": t["ci_low"],
                    "vs_bh_ci_high": t["ci_high"],
                    "vs_bh_p": t["p_value"],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(grid_rows)


def run_rule(seg: pd.DataFrame, params: dict, variant: str, **sim_kwargs) -> pd.DataFrame:
    target = rule_targets(seg, params["entry"], params["exit"], params["k"], trend_gated=variant == "trend_gated")
    return simulate_exposure(seg["close"], target, **sim_kwargs)


# --------------------------------------------------------------------------- data
class RuleData:
    """The agent's 1h indicator table (close, sma200, p_up per window start) + the range bands."""

    def __init__(self, data: MarketData | None = None):
        self.data = data or MarketData.build(intervals=(INTERVAL,), scorers=("lexicon",))
        self.hourly = self.data.frames["1h"]
        self.feats = range_feature_table(self.hourly)
        self._bands: dict[pd.Timestamp, pd.DataFrame] = {}
        self.range_info: dict[str, dict] = {}

    def segment(self, window: str) -> pd.DataFrame:
        # The team only picks the news scorer; the rules read close, sma200 and p_up, which do not depend on it.
        seg = window_table(self.data, INTERVAL, window, team="hybrid_lexicon")
        start = DEVELOPMENT[0] if window == DEV else WINDOWS[window][0]
        if start not in self._bands:
            rm = train_range_model(self.hourly, start, self.feats)
            self._bands[start] = rm.bands(self.feats)
            self.range_info[window] = {"cutoff": str(start), "n_train": rm.n_train, "shift": rm.shift}
        return seg.join(self._bands[start], how="left")


# --------------------------------------------------------------------------- experiments
def grid() -> list[dict]:
    return [dict(zip(GRID, v, strict=False)) for v in itertools.product(*GRID.values())]


def tune(rd: RuleData) -> pd.DataFrame:
    """Every grid point x variant on the development period only."""
    seg = rd.segment(DEV)
    rows = [{"variant": v, **p, **performance(run_rule(seg, p, v), INTERVAL)} for v in VARIANTS for p in grid()]
    return pd.DataFrame(rows)


def best_params(tuning: pd.DataFrame) -> dict[str, dict]:
    out = {}
    for v, g in tuning.groupby("variant"):
        row = g.sort_values("sharpe", ascending=False).iloc[0]
        out[v] = {"entry": float(row["entry"]), "exit": float(row["exit"]), "k": float(row["k"])}
    return out


def _agent_curves() -> pd.DataFrame | None:
    path = AGENT_RESULTS / "equity_curves.parquet"
    return pd.read_parquet(path) if path.exists() else None


def _selected_agents() -> dict[str, str]:
    sel = json.loads((AGENT_RESULTS / "selection.json").read_text())
    return {iv: f"agent:{team}" for iv, team in sel["team"].items()}


def evaluate(rd: RuleData, chosen: dict[str, dict], windows=tuple(WINDOWS)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(metrics, sharpe tests): both rule variants + every baseline + the selected 1h agent, per window."""
    curves = _agent_curves()
    agent = _selected_agents().get(INTERVAL)
    metrics, tests = [], []
    for win in windows:
        seg = rd.segment(win)
        sample = WINDOWS[win][2]
        returns = {}
        for v in VARIANTS:
            sim = run_rule(seg, chosen[v], v)
            name = f"rule:{v}"
            metrics.append(
                {"window": win, "sample": sample, "strategy": name, **chosen[v], **performance(sim, INTERVAL)}
            )
            returns[name] = bar_returns(sim["equity"])
        for base in STRATEGIES:
            sim = run_baseline(base, seg, INTERVAL)
            if sim is not None:
                metrics.append({"window": win, "sample": sample, "strategy": base, **performance(sim, INTERVAL)})
                returns[base] = bar_returns(sim["equity"])
        if curves is not None and agent:
            c = curves[(curves["interval"] == INTERVAL) & (curves["window"] == win) & (curves["strategy"] == agent)]
            if len(c):
                eq = c.set_index("timestamp")["equity"]
                returns[agent] = bar_returns(eq)
        for v in VARIANTS:
            for other in ("buy_and_hold", "sma200_filter", "model_only", agent):
                if other in returns:
                    tests.append(
                        {
                            "window": win,
                            "sample": sample,
                            "strategy": f"rule:{v}",
                            "versus": other,
                            **sharpe_difference_test(returns[f"rule:{v}"], returns[other], INTERVAL),
                        }
                    )
    return pd.DataFrame(metrics), pd.DataFrame(tests)


def robustness(rd: RuleData, chosen: dict[str, dict], windows=(DEV, "test")) -> pd.DataFrame:
    """Costs and delay on the chosen settings, then the whole grid (how stable is the sign?)."""
    rows = []
    for win in windows:
        seg = rd.segment(win)
        for v in VARIANTS:
            for name, kw in {"as_chosen": {}, **STRESS}.items():
                rows.append(
                    {
                        "window": win,
                        "variant": v,
                        "check": name,
                        **chosen[v],
                        **performance(run_rule(seg, chosen[v], v, **kw), INTERVAL),
                    }
                )
            for p in grid():
                rows.append(
                    {"window": win, "variant": v, "check": "grid", **p, **performance(run_rule(seg, p, v), INTERVAL)}
                )
    return pd.DataFrame(rows)


def save(df: pd.DataFrame, name: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with atomic_path(RESULTS_DIR / name) as tmp:
        df.to_csv(tmp, index=False)


# --------------------------------------------------------------------------- trend backbone + ML overlay
TREND_INTERVALS = ("4h", "1D")
OVERLAYS = ("trend", "trend+timing", "trend+sizing", "trend+timing+sizing")
OVERLAY_GRID = {"entry": (0.50, 0.52, 0.55, 0.58), "c": (0.006, 0.009, 0.012, 0.015)}
WIDTH_SMOOTH = 24  # hours; the range width is averaged so the size does not flicker
SIZE_BAND = 0.15  # minimum rebalance for the sized variants (same as the agent's default)


def trend_on_hourly(table: pd.DataFrame, interval: str, hourly_index: pd.DatetimeIndex) -> pd.Series:
    """close > sma200 of the last *completed* `interval` candle, as known at each 1h close."""
    up = ((table["close"] > table["sma200"]) & table["sma200"].notna()).astype(float)
    up.index = up.index + pd.Timedelta(interval)  # known at the candle's close
    decided_at = hourly_index + pd.Timedelta("1h")  # a 1h row is decided at its close
    known = up.reindex(up.index.union(decided_at)).ffill().reindex(decided_at)
    return pd.Series(known.to_numpy(), index=hourly_index).fillna(0.0)


def overlay_targets(seg: pd.DataFrame, overlay: str, entry: float = 0.5, c: float = 0.01) -> pd.Series:
    """Target exposure for one overlay. `seg` needs close, trend (0/1), p_up, low_q10, high_q90."""
    trend = seg["trend"].to_numpy() > 0.5
    if "sizing" in overlay:
        width = (seg["high_q90"] - seg["low_q10"]).rolling(WIDTH_SMOOTH, min_periods=1).mean()
        size = (c / width).clip(upper=1.0).fillna(0.0).to_numpy()
    else:
        size = np.ones(len(seg))
    if "timing" not in overlay:
        return pd.Series(np.where(trend, size, 0.0), index=seg.index)
    p = seg["p_up"].to_numpy()
    out, long = np.zeros(len(seg)), False
    for i in range(len(seg)):
        if not trend[i]:
            long = False
        elif not long and not np.isnan(p[i]) and p[i] > entry:
            long = True
        out[i] = size[i] if long else 0.0
    return pd.Series(out, index=seg.index)


def run_overlay(seg: pd.DataFrame, overlay: str, params: dict, **sim_kwargs) -> pd.DataFrame:
    band = SIZE_BAND if "sizing" in overlay else 0.0
    return simulate_exposure(seg["close"], overlay_targets(seg, overlay, **params), band=band, **sim_kwargs)


def _overlay_points(overlay: str) -> list[dict]:
    keys = [k for k, used in (("entry", "timing" in overlay), ("c", "sizing" in overlay)) if used]
    return [dict(zip(keys, v, strict=False)) for v in itertools.product(*(OVERLAY_GRID[k] for k in keys))]


def trend_overlay(
    rd: RuleData, windows=(DEV, "2022_bear", "test"), fees=("regular (0.100%)", "regular + BNB (0.075%)")
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(results, sharpe tests, grid): per trend interval x overlay x fee, tuned on development."""
    rows, tests, grid_rows = [], [], []
    for tiv in TREND_INTERVALS:
        table = rd.data.table(tiv, "lexicon")
        segs = {}
        for w in windows:
            seg = rd.segment(w)
            segs[w] = seg.assign(trend=trend_on_hourly(table, tiv, seg.index))
        for label in fees:
            fee = BINANCE_FEES[label]
            returns = {}
            for ov in OVERLAYS:
                pts = _overlay_points(ov)
                dev = []
                for p in pts:
                    m = performance(run_overlay(segs[DEV], ov, p, fee=fee), INTERVAL)
                    dev.append((p, m["sharpe"]))
                    grid_rows.append({"trend": tiv, "fee_level": label, "overlay": ov, **p, "window": DEV, **m})
                best = max(dev, key=lambda x: x[1])[0]
                for w, seg in segs.items():
                    sim = run_overlay(seg, ov, best, fee=fee)
                    rows.append(
                        {
                            "trend": tiv,
                            "fee_level": label,
                            "overlay": ov,
                            "window": w,
                            **best,
                            **performance(sim, INTERVAL),
                        }
                    )
                    returns[(ov, w)] = bar_returns(sim["equity"])
            for w, seg in segs.items():
                bh = bar_returns(simulate_exposure(seg["close"], pd.Series(1.0, index=seg.index), fee=fee)["equity"])
                for ov in OVERLAYS:
                    for name, other in (("buy_and_hold", bh), ("trend", returns[("trend", w)])):
                        if ov == "trend" and name == "trend":
                            continue
                        tests.append(
                            {
                                "trend": tiv,
                                "fee_level": label,
                                "overlay": ov,
                                "window": w,
                                "versus": name,
                                **sharpe_difference_test(returns[(ov, w)], other, INTERVAL),
                            }
                        )
    return pd.DataFrame(rows), pd.DataFrame(tests), pd.DataFrame(grid_rows)

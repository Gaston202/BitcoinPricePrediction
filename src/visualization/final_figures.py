"""Figures for the final report and slides that no notebook exports: the agent pipeline, the verdict under
both fill timings, the forward test, the multi-agent test-window wallets and the news event study.

The last two were exported by the former notebooks 08 and 09 (commit 63c7ae0), which the single-LLM-agent notebook
replaced; the report and slides still show them, so they are rebuilt here. Agent figures read
reports/results/agent/, so they show the same numbers as docs/13; the event study recomputes docs/12's table.

Run: python scripts/make_final_figures.py (make figures)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from src.agents.news_sentiment import load_sentiment
from src.evaluation import news_analysis as na
from src.evaluation.agent_backtest import price_frames
from src.evaluation.agent_experiments import RESULTS_DIR, load_selection
from src.visualization.style import AQUA, BLUE, GRID, NEUTRAL, ORANGE, SURFACE, TEXT_PRIMARY, TEXT_SECONDARY, save

INTERVALS = ("1h", "4h", "1D")
TEST = "test"
DEFAULT_FEE = 0.001
INITIAL_CASH = 1000.0


def _test_sharpes(results: Path) -> pd.DataFrame:
    """Test-window Sharpe per interval: selected agent (same / next candle), buy-and-hold, SMA200 filter."""
    metrics = pd.read_csv(results / "metrics.csv")
    sens = pd.read_csv(results / "sensitivity.csv")
    teams = load_selection()["team"]
    rows = []
    for iv in INTERVALS:
        test = metrics[(metrics["interval"] == iv) & (metrics["window"] == TEST)].set_index("strategy")["sharpe"]
        late = sens[
            (sens["interval"] == iv)
            & (sens["window"] == TEST)
            & (sens["kind"] == "execution")
            & (sens["fee"] == DEFAULT_FEE)
            & (sens["slippage_bps"] == 0)
            & (sens["delay_bars"] == 1)
        ]["sharpe"]
        rows.append(
            {
                "interval": iv,
                "agent, same candle": test[f"agent:{teams[iv]}"],
                "agent, next candle": float(late.iloc[0]),
                "buy-and-hold": test["buy_and_hold"],
                "SMA200 filter": test["sma200_filter"],
            }
        )
    return pd.DataFrame(rows).set_index("interval")


def verdict_fills(results: Path = RESULTS_DIR) -> plt.Figure:
    """Grouped bars: the 4h agent stays above buy-and-hold under both fills, the 1D agent does not."""
    table = _test_sharpes(results)
    styles = {
        "agent, same candle": {"color": BLUE},
        "agent, next candle": {"color": SURFACE, "edgecolor": BLUE, "hatch": "////", "linewidth": 1.2},
        "buy-and-hold": {"color": ORANGE},
        "SMA200 filter": {"color": AQUA},
    }
    fig, ax = plt.subplots(figsize=(10, 4.4))
    width = 0.19
    for k, (name, style) in enumerate(styles.items()):
        xs = [i + (k - 1.5) * (width + 0.02) for i in range(len(table))]
        bars = ax.bar(xs, table[name], width, label=name, **style)
        ax.bar_label(bars, fmt="%+.2f", fontsize=8, color=TEXT_SECONDARY, padding=2)
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_xticks(range(len(table)), [f"{iv} candles" for iv in table.index])
    ax.set_ylabel("Sharpe ratio, test window (annualized)")
    ax.set_title("Test window 2025-07 → 2026-09: the agent must beat buy-and-hold under both fill timings")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=4, loc="upper left", fontsize=9)
    ax.margins(y=0.18)
    return fig


def forward_test(results: Path = RESULTS_DIR) -> plt.Figure:
    """Small multiples: wallet value of the frozen agent and the baselines after the snapshot."""
    curves = pd.read_parquet(results / "forward_equity_curves.parquet")
    fig, axes = plt.subplots(1, len(INTERVALS), figsize=(12, 3.8), sharey=True)
    lines = {"agent": (BLUE, "-"), "buy_and_hold": (ORANGE, "-"), "sma200_filter": (AQUA, "--")}
    labels = {"agent": "frozen agent", "buy_and_hold": "buy-and-hold", "sma200_filter": "SMA200 filter"}
    for ax, iv in zip(axes, INTERVALS, strict=True):
        here = curves[curves["interval"] == iv]
        for key, (color, dash) in lines.items():
            match = here["strategy"].str.startswith("agent:") if key == "agent" else here["strategy"] == key
            one = here[match].set_index("timestamp")["equity"].sort_index()
            ax.plot(one.index, one.to_numpy(), color=color, linestyle=dash, linewidth=2, label=labels[key])
        ax.axhline(INITIAL_CASH, color=NEUTRAL, linestyle=":", linewidth=1.2, label="cash")
        ax.set_title(f"{iv} candles")
        ax.tick_params(axis="x", labelrotation=0, labelsize=8)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=(1, 15)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0].set_ylabel(r"Wallet value (\$, start \$1,000)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(
        "Forward test 2026-10-01 → 2026-11-29: frozen settings on data nobody had seen",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def _box(ax, x: float, y: float, w: float, h: float, text: str, fill: str = SURFACE, edge: str = GRID) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015", fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=TEXT_PRIMARY, wrap=True)


def _arrow(ax, x0: float, y0: float, x1: float, y1: float) -> None:
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "color": TEXT_SECONDARY, "lw": 1.1})


def agent_pipeline() -> plt.Figure:
    """One candle through the agent: analysts, debate, trader, risk team, portfolio manager, memory."""
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    analysts = [
        "Trend\nEMA, SMA200",
        "Momentum\nRSI, stochastic",
        "Volatility\nBollinger, range",
        "Volume / flow\ntaker-buy, OBV",
        "Sentiment\nfunding, F&G",
        "Quant (1h only)\nLightGBM P(up)",
        "News\ncached daily score",
    ]
    w, gap = 0.13, 0.012
    for i, name in enumerate(analysts):
        x = 0.01 + i * (w + gap)
        _box(ax, x, 0.80, w, 0.14, name, fill="#eef4fc", edge=BLUE)
        _arrow(ax, x + w / 2, 0.80, 0.43, 0.70)
    left, width = 0.18, 0.5
    steps = [
        (0.58, "Bull researcher  ◄ debate ►  Bear researcher\nrebuttal rules discount the other side"),
        (0.43, "Research manager: smoothed conviction →\nBuy / Overweight / Hold / Underweight / Sell"),
        (0.28, "Trader: target BTC share,\nATR stop-loss and take-profit"),
        (0.13, "Risk team (aggressive / neutral / conservative)\n→ portfolio manager + hard limits"),
    ]
    for k, (y, text) in enumerate(steps):
        _box(ax, left, y, width, 0.11, text)
        if k:
            _arrow(ax, left + width / 2, steps[k - 1][0], left + width / 2, y + 0.11)
    _box(ax, 0.77, 0.13, 0.21, 0.11, "Paper wallet\n\\$1,000, 0.1% fee", fill="#fdeee7", edge=ORANGE)
    _arrow(ax, left + width, 0.185, 0.77, 0.185)
    _box(ax, 0.77, 0.43, 0.21, 0.13, "Memory: decisions settled\n6 candles later re-weight\nthe analysts", edge=NEUTRAL)
    _arrow(ax, 0.875, 0.24, 0.875, 0.43)
    ax.text(
        0.01,
        0.02,
        "Every step is an explicit Python rule: same data, same decision. The only LLM use is offline "
        "(one news score per day, cached).",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    ax.set_title("The multi-agent trader: one candle through the pipeline")
    return fig


def test_equity(results: Path = RESULTS_DIR) -> plt.Figure:
    """The selected multi-agent team's wallet on the test window per candle size, with buy-and-hold, SMA200 and cash."""
    curves = pd.read_parquet(results / "equity_curves.parquet")
    teams = load_selection()["team"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, iv in zip(axes, INTERVALS, strict=True):
        chosen = f"agent:{teams[iv]}"
        lines = (
            (chosen, BLUE, 2.0),
            ("buy_and_hold", NEUTRAL, 1.2),
            ("sma200_filter", ORANGE, 1.2),
            ("cash", "#333", 0.8),
        )
        for name, color, lw in lines:
            c = curves[(curves["interval"] == iv) & (curves["window"] == TEST) & (curves["strategy"] == name)]
            label = "agent" if name == chosen else name
            ax.plot(pd.to_datetime(c["timestamp"]), c["equity"], color=color, lw=lw, label=label)
        ax.set_title(f"Test window, {iv} candles")
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("wallet value ($, start 1,000)")
    axes[0].legend(fontsize=8)
    return fig


NEWS_GROUPS = ["most bearish news", "all days", "most bullish news"]


def news_event_study() -> plt.Figure:
    """Mean 5-day return after the most bearish / bullish news days, per scorer, with docs/12's bootstrap CIs."""
    daily_close = price_frames()["1D"]["close"]
    scores = {name: s for name in ("lexicon", "llm") if len(s := load_sentiment(name))}
    if not scores:
        raise FileNotFoundError("no news sentiment scores: run `make sentiment` first (docs/12)")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.8 / len(scores)
    for i, (name, s) in enumerate(scores.items()):
        e = na.event_study(na.align(s, daily_close)).set_index("group").loc[NEWS_GROUPS]
        x = np.arange(len(NEWS_GROUPS)) + i * width
        mean = e["mean_5d_return"] * 100
        ax.bar(x, mean, width, label=name, color=BLUE if name == "llm" else ORANGE)
        err = [mean - e["ci_low"] * 100, e["ci_high"] * 100 - mean]
        ax.errorbar(x, mean, yerr=err, fmt="none", ecolor="#333", capsize=4)
    ax.set_xticks(np.arange(len(NEWS_GROUPS)) + width * (len(scores) - 1) / 2, NEWS_GROUPS)
    ax.axhline(0, color=NEUTRAL, lw=1)
    ax.set_ylabel("mean 5-day log return (%)")
    ax.set_title("What happened in the 5 days after extreme news days (95% bootstrap CI)")
    ax.legend()
    return fig


FIGURES = {
    "10_agent_pipeline": agent_pipeline,
    "10_verdict_fills": verdict_fills,
    "10_forward_test": forward_test,
    "08_test_equity": test_equity,
    "09_event_study": news_event_study,
}


def make_all() -> list[str]:
    for name, build in FIGURES.items():
        fig = build()
        save(fig, name)
        plt.close(fig)
    return list(FIGURES)

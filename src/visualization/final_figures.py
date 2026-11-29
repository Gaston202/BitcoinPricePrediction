"""Figures for the final report and slides that no notebook exports: the agent pipeline, the verdict under
both fill timings, and the forward test. Everything is read from reports/results/agent/, so the figures show
the same numbers as docs/13.

Run: python scripts/make_final_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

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


FIGURES = {
    "10_agent_pipeline": agent_pipeline,
    "10_verdict_fills": verdict_fills,
    "10_forward_test": forward_test,
}


def make_all() -> list[str]:
    for name, build in FIGURES.items():
        fig = build()
        save(fig, name)
        plt.close(fig)
    return list(FIGURES)

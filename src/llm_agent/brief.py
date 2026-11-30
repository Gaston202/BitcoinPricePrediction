"""The prompt: an anonymised market brief (no dates, no price levels) and the LLM's instructions."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

# v1: scrubbed headlines. v2: news as scores only (the leakage probe on v1 guessed the year 48% vs ~22% chance).
PROMPT_VERSION = os.environ.get("LLM_AGENT_PROMPT", "v2")
ACTIONS = ("LONG", "SHORT", "FLAT", "HOLD")

SYSTEM_PROMPT = """You are a disciplined Bitcoin portfolio manager. At each decision you choose one action for a
1x position in BTC:
- LONG: hold 100% of the wallet in BTC
- SHORT: be 100% short BTC (1x perpetual; you pay funding when the funding rate is negative, receive it when positive)
- FLAT: hold 100% cash
- HOLD: keep the current position unchanged
Every change of position costs 0.1% of the wallet per side, so a round trip costs 0.2%. Change only when the
evidence clearly favours it. Your goal is the best risk-adjusted return (Sharpe ratio), not the highest return.

The brief is anonymised on purpose: there are no dates and no price levels. Judge only the numbers and the wording
given. Do not try to guess the period.

How to read the brief:
- Trend: distance of price from its 200-candle average on 4h and daily candles, and the 7- and 30-day returns.
  Historically the daily 200-candle trend has been the most reliable single input.
- On-chain: z-scores are versus the last year (0 = normal, +2 = unusually high). MVRV = market value / realized value
  (above ~3 historically overheated, below ~1 historically undervalued). Exchange net flow > 0 means coins moving
  onto exchanges (potential selling); < 0 means withdrawals (accumulation).
- Sentiment: funding rate per 8h (high positive = crowded longs), Fear & Greed 0-100, stablecoin supply growth
  (new buying power).
- Machine-learning models (their skill is WEAK, use them as a minor input only):
  * P(up) = probability the next 1-hour candle closes up; skill: ROC-AUC ~0.54, about 1 point better than chance.
  * Next-4h range bands: 10/50/90% quantiles of the next 4-hour high and low, in % from the current price. They are
    well calibrated (each 10%/90% band is breached ~10% of the time). Wide bands = high expected volatility.
- News: {news_help}
- Your recent decisions and what the market did after each.

Answer with JSON only: {{"action": "LONG" | "SHORT" | "FLAT" | "HOLD", "reason": "<one or two sentences>"}}"""

NEWS_HELP = {
    "v1": "headlines from the last 24 hours, with numbers, years and months removed.",
    "v2": "yesterday's Bitcoin news sentiment from -1 (very negative) to +1 (very positive), scored by a language "
    "model from the day's headlines, its 3-day average, and the number of headlines (0 = no news).",
}
SYSTEM_PROMPT = SYSTEM_PROMPT.format(news_help=NEWS_HELP[PROMPT_VERSION])


def _f(x, nd: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{nd}f}%" if pct else f"{x:.{nd}f}"


def render(row: pd.Series, interval: str, position: str, pnl_pct: float | None, memory: list[dict]) -> str:
    """One brief. `memory`: up to 5 dicts {action, next_ret_pct}, oldest first."""
    step = {"1h": "hourly", "4h": "4-hour", "1D": "daily"}[interval]
    lines = [
        f"Decision frequency: {step}.",
        "",
        "TREND",
        f"- Price vs 200-candle average: 4h candles {_f(row['dist_sma200_4h_pct'], 1, True)}, "
        f"daily candles {_f(row['dist_sma200_1D_pct'], 1, True)}",
        f"- Return: last 7 days {_f(row['ret_7d_pct'], 1, True)}, last 30 days {_f(row['ret_30d_pct'], 1, True)}",
        "",
        "ON-CHAIN (yesterday)",
        f"- Active addresses (7d avg) z-score: {_f(row['active_addresses_z'])}",
        f"- Transaction count (7d avg) z-score: {_f(row['tx_count_z'])}",
        f"- Hash rate 30-day change: {_f(row['hash_rate_30d_chg_pct'], 1, True)}",
        f"- MVRV: {_f(row['mvrv'])} (30-day change {_f(row['mvrv_30d_chg'], 2)})",
        f"- Exchange net flow, last 7 days: {_f(row['exchange_netflow_7d_pct_of_reserve'], 2, True)}"
        " of exchange reserves",
        f"- Exchange reserves 30-day change: {_f(row['exchange_reserve_30d_chg_pct'], 2, True)}",
        "",
        "SENTIMENT",
        f"- Funding rate: {_f(row['funding_rate_pct_8h'], 4, True)} per 8h (7-day average "
        f"{_f(row['funding_rate_7d_avg_pct_8h'], 4, True)})",
        f"- Fear & Greed: {_f(row['fear_greed'], 0)}",
        f"- Stablecoin supply 30-day change: {_f(row['stablecoin_supply_30d_chg_pct'], 2, True)}",
        "",
        "ML MODELS (weak)",
        f"- P(next 1h up): latest {_f(row['p_up_latest'], 3)}, 24h average {_f(row['p_up_24h_avg'], 3)}",
        f"- Next 4h high: 10% {_f(row['next4h_high_q10_pct'], 2, True)}, "
        f"50% {_f(row['next4h_high_q50_pct'], 2, True)}, "
        f"90% {_f(row['next4h_high_q90_pct'], 2, True)}",
        f"- Next 4h low: 10% {_f(row['next4h_low_q10_pct'], 2, True)}, 50% {_f(row['next4h_low_q50_pct'], 2, True)}, "
        f"90% {_f(row['next4h_low_q90_pct'], 2, True)}",
        "",
        *(
            ["NEWS (last 24h)", *([f"- {t}" for t in row["headlines"]] or ["- (no headlines)"])]
            if PROMPT_VERSION == "v1"
            else [
                "NEWS (yesterday)",
                f"- Sentiment {_f(row.get('news_score_1d'), 2)} (3-day average {_f(row.get('news_score_3d'), 2)}), "
                f"{_f(row.get('news_count_1d'), 0)} headlines",
            ]
        ),
        "",
        "YOUR POSITION",
        f"- Current: {position}" + (f", P&L since entry {_f(pnl_pct, 1, True)}" if pnl_pct is not None else ""),
        "- Recent decisions (oldest first; market move over the following step):",
        *([f"  {m['action']} -> {_f(m['next_ret_pct'], 1, True)}" for m in memory] or ["  (none yet)"]),
    ]
    return "\n".join(lines)

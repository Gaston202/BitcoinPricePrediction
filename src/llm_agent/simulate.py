"""Long / short / flat simulation with fees and perpetual funding.

Positions are -1 (1x short), 0 (cash) or +1 (100% long). Longs are spot BTC (no funding), like every
baseline in the project. Shorts are a 1x BTCUSDT perpetual: when the funding rate is positive the
short *receives* rate x notional at each 8h funding time, when negative it pays. Fees: `fee` x traded
notional on every change (a flip long -> short trades twice the wallet). A short whose equity reaches
zero is liquidated and the run stays in cash.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.evaluation.portfolio import INITIAL_CASH


def simulate_positions(close: pd.Series, position: pd.Series, interval: str, funding: pd.Series | None = None,
                       fee: float = config.TRADING_FEE, delay_bars: int = 0,
                       initial_cash: float = INITIAL_CASH) -> pd.DataFrame:
    """One row per candle (indexed by open time; trades at that candle's close), like simulate_exposure."""
    pos = position.reindex(close.index).shift(delay_bars).fillna(0.0).clip(-1, 1).to_numpy()
    px = close.to_numpy()
    closes_at = close.index + pd.Timedelta(interval)
    fund = funding.sort_index() if funding is not None and len(funding) else pd.Series(dtype=float)
    cash, qty = initial_cash, 0.0        # qty < 0 = short BTC; equity = cash + qty * price
    fees = 0.0
    trades = 0
    dead = False
    held = 0.0
    rows = []
    prev_t = None
    for i, (t_close, p, target) in enumerate(zip(closes_at, px, pos)):
        # funding paid/received on an open short between the previous close and this one
        if qty < 0 and prev_t is not None and len(fund):
            f = fund[(fund.index > prev_t) & (fund.index <= t_close)]
            if len(f):
                cash += float(f.sum()) * (-qty) * p
        equity = cash + qty * p
        if qty < 0 and equity <= 0:
            cash, qty, equity, dead = 0.0, 0.0, 0.0, True
        if not dead and target != held:          # trade only when the position changes, never to rebalance
            held = target
            want = target * equity / p
            if abs(want - qty) * p > 1e-9 * max(equity, 1):
                traded = abs(want - qty) * p
                cost = traded * fee
                cash -= (want - qty) * p + cost
                qty, fees, trades = want, fees + cost, trades + 1
                equity = cash + qty * p
        rows.append((close.index[i], p, qty * p / equity if equity > 0 else 0.0, equity, fees, trades))
        prev_t = t_close
    return pd.DataFrame(rows, columns=["timestamp", "price", "exposure", "equity", "fees", "trades"]).set_index("timestamp")


def action_to_positions(actions: pd.Series, long_only: bool = False) -> pd.Series:
    """LONG -> +1, SHORT -> -1 (cash if long_only), FLAT -> 0, HOLD -> previous position."""
    out, cur = [], 0.0
    for a in actions:
        if a == "LONG":
            cur = 1.0
        elif a == "SHORT":
            cur = 0.0 if long_only else -1.0
        elif a == "FLAT":
            cur = 0.0
        out.append(cur)
    return pd.Series(out, index=actions.index)

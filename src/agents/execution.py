"""Trader -> risk team -> portfolio manager (rule-based), plus the fractional paper wallet.

Trader            turns the 5-tier rating into a target BTC share of the wallet, with ATR-based
                  stop-loss and take-profit levels.
Risk team         three fixed personalities review the proposal for `max_risk_rounds` rounds:
                  aggressive (lean in when trend and conviction agree), conservative (cap risk in
                  turbulent, losing or low-conviction situations), neutral (meets in the middle).
Portfolio manager adopts the configured profile's view, then enforces hard limits: stop-loss /
                  take-profit exits, a drawdown kill switch, a cooldown after each trade and a
                  minimum rebalance size so fees don't eat the wallet.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.agents.state import FinalDecision, ResearchPlan, RiskView, TraderProposal

EPS = 1e-9  # exposures closer than this are equal (float noise, not a trade)
DUST_BTC = 1e-12  # a BTC balance below this after a sale is rounding left-over: treat the wallet as flat

# Risk team rules
AGGRESSIVE_MIN_CONVICTION = 0.25  # the aggressive analyst sizes up only above this conviction...
AGGRESSIVE_STEP = 0.2  # ...by this much BTC share
CONSERVATIVE_DRAWDOWN = -0.10  # the conservative analyst worries below this wallet drawdown...
CONSERVATIVE_MIN_CONVICTION = 0.3  # ...or when a buy rests on less conviction than this


def _side(target: float, current: float, buy: str, sell: str, hold: str) -> str:
    return buy if target > current + EPS else sell if target < current - EPS else hold


# --------------------------------------------------------------------------- wallet
@dataclass
class Wallet:
    """USD + BTC paper wallet that can hold any BTC share between 0 and 100%."""

    cash: float
    fee: float
    btc: float = 0.0
    avg_entry: float | None = None
    fees_paid: float = 0.0
    trades: list[dict] = field(default_factory=list)

    def value(self, price: float) -> float:
        return self.cash + self.btc * price

    def exposure(self, price: float) -> float:
        v = self.value(price)
        return self.btc * price / v if v > 0 else 0.0

    def rebalance(self, target: float, price: float, timestamp: str, reason: str = "") -> dict | None:
        """Trade so that BTC is `target` of the wallet. Fee is charged on the traded notional."""
        target = min(max(target, 0.0), 1.0)
        value = self.value(price)
        delta_usd = target * value - self.btc * price
        if abs(delta_usd) < 1e-9 * max(value, 1):
            return None
        if delta_usd > 0:  # buy
            spend = min(delta_usd, self.cash)
            fee = spend * self.fee
            qty = (spend - fee) / price
            new_btc = self.btc + qty
            self.avg_entry = ((self.avg_entry or price) * self.btc + price * qty) / new_btc if new_btc else None
            self.btc, self.cash = new_btc, self.cash - spend
            side, notional = "BUY", spend
        else:  # sell
            qty = min(-delta_usd / price, self.btc)
            proceeds = qty * price
            fee = proceeds * self.fee
            self.btc -= qty
            self.cash += proceeds - fee
            if self.btc <= DUST_BTC:
                self.btc, self.avg_entry = 0.0, None
            side, notional = "SELL", proceeds
        self.fees_paid += fee
        trade = {
            "timestamp": timestamp,
            "side": side,
            "price": price,
            "notional": notional,
            "qty": qty,
            "fee": fee,
            "target": target,
            "exposure_after": self.exposure(price),
            "reason": reason,
        }
        self.trades.append(trade)
        return trade


# --------------------------------------------------------------------------- trader
def trader(plan: ResearchPlan, row: dict, current_exposure: float, cfg: dict) -> TraderProposal:
    price, atr = row["close"], row.get("atr") or 0.0
    rating = plan.rating
    if rating == "Hold":
        target = current_exposure
    elif rating == "Underweight":
        target = min(current_exposure, cfg["target_exposure"]["Underweight"])
    else:
        target = cfg["target_exposure"][rating]
    action = _side(target, current_exposure, "Buy", "Sell", "Hold")
    stop = price - cfg["stop_atr_mult"] * atr if atr and target > 0 else None
    tp = price + cfg["take_profit_atr_mult"] * atr if atr and target > 0 else None
    reasoning = (
        f"Research rating {rating} (conviction {plan.conviction:+.2f}) -> target {target:.0%} of the "
        f"wallet in BTC (now {current_exposure:.0%})."
    )
    if stop:
        reasoning += f" Stop-loss {stop:,.0f} ({cfg['stop_atr_mult']:g} ATR), take-profit {tp:,.0f}."
    return TraderProposal(action, float(target), float(current_exposure), float(price), stop, tp, reasoning)


# --------------------------------------------------------------------------- risk team
def risk_debate(proposal: TraderProposal, plan: ResearchPlan, row: dict, drawdown: float, cfg: dict) -> list[RiskView]:
    views: list[RiskView] = []
    target = proposal.target_exposure
    turbulent = (row.get("vol_ratio") or 1) > cfg["high_vol_ratio"]
    below_long_trend = row.get("sma200") is not None and row["close"] < (row.get("sma200") or 0)
    trend_up = (row.get("ema20") or 0) > (row.get("ema50") or 0)
    cap = cfg["conservative_cap"]
    for rnd in range(1, cfg["max_risk_rounds"] + 1):
        # Aggressive: follow the rating, and press it when trend and conviction agree.
        agg = target
        a_arg = "Agrees with the trader's size."
        if plan.conviction > AGGRESSIVE_MIN_CONVICTION and trend_up and target < 1.0 and proposal.action != "Sell":
            agg = min(1.0, max(target, proposal.current_exposure) + AGGRESSIVE_STEP)
            a_arg = f"Trend and conviction ({plan.conviction:+.2f}) agree - size up to {agg:.0%}."
        views.append(RiskView("Aggressive Analyst", rnd, agg, a_arg))

        # Conservative: cap exposure when something is off.
        cons, worries = target, []
        if turbulent:
            worries.append(f"volatility is high (ratio {row.get('vol_ratio'):.2f})")
        if drawdown < CONSERVATIVE_DRAWDOWN:
            worries.append(f"the wallet is {drawdown:.0%} below its peak")
        if abs(plan.conviction) < CONSERVATIVE_MIN_CONVICTION and target > proposal.current_exposure:
            worries.append(f"conviction is only {plan.conviction:+.2f}")
        if below_long_trend and target > proposal.current_exposure:
            worries.append("price is below its 200-candle average")
        if worries and cons > cap:
            cons = cap
        c_arg = (
            f"Caps exposure at {cons:.0%} because " + ", ".join(worries) + "."
            if worries and cons < target
            else "No objection to the trader's size."
        )
        views.append(RiskView("Conservative Analyst", rnd, cons, c_arg))

        # Neutral: midpoint of the two.
        neu = (agg + cons) / 2
        views.append(
            RiskView("Neutral Analyst", rnd, neu, f"Splits the difference between {agg:.0%} and {cons:.0%}: {neu:.0%}.")
        )
        target = neu  # the next round starts from the neutral compromise
    return views


# --------------------------------------------------------------------------- portfolio manager
@dataclass
class ManagerState:
    """What the portfolio manager remembers between candles."""

    last_trade_step: int = -(10**9)
    paused_until: int = -1  # no new buying before this step (after the kill switch)
    stop_loss: float | None = None
    take_profit: float | None = None
    # After a take-profit the trade is considered finished: adding exposure again needs a
    # fresh signal (the rating must first fall back to Hold or lower). Without this, the
    # next Buy rating re-bought the half that was just banked and paid the fees twice.
    reentry_blocked: bool = False


def _adopted_view(proposal: TraderProposal, views: list[RiskView], profile: str, reasons: list[str]) -> float:
    """The final-round target of the configured risk profile (the trader's own if that profile did not speak)."""
    final_round = max((v.round for v in views), default=1)
    chosen = {v.speaker.split()[0].lower(): v for v in views if v.round == final_round}
    target = chosen[profile].target_exposure if profile in chosen else proposal.target_exposure
    reasons.append(f"Adopts the {profile} risk view: target {target:.0%}.")
    return target


def _block_reentry(plan: ResearchPlan, ms: ManagerState, target: float, current: float, reasons: list[str]) -> float:
    """After a take-profit, no adding until the rating has fallen back below Overweight once."""
    if ms.reentry_blocked and plan.rating not in ("Buy", "Overweight"):
        ms.reentry_blocked = False  # the signal has reset; the next Buy is a new trade
    if ms.reentry_blocked and target > current:
        reasons.append("Profit was just taken - waiting for a fresh buy signal before adding again.")
        return current
    return target


def _hard_limits(
    wallet: Wallet,
    price: float,
    peak: float,
    step: int,
    ms: ManagerState,
    cfg: dict,
    target: float,
    current: float,
    reasons: list[str],
) -> tuple[float, str | None]:
    """Stop-loss, take-profit and the drawdown kill switch; returns the target and which one forced it."""
    exit_reason = None
    drawdown = wallet.value(price) / peak - 1 if peak > 0 else 0.0
    if wallet.btc > 0 and ms.stop_loss and price <= ms.stop_loss:
        target, exit_reason = 0.0, "stop_loss"
        reasons.append(f"STOP-LOSS hit: price {price:,.0f} <= stop {ms.stop_loss:,.0f}. Exit everything.")
    elif wallet.btc > 0 and ms.take_profit and price >= ms.take_profit:
        target, exit_reason = min(target, current / 2), "take_profit"
        reasons.append(f"TAKE-PROFIT hit at {price:,.0f}: bank half the position.")
    if drawdown <= -cfg["max_drawdown"] and current > 0:
        target, exit_reason = 0.0, "kill_switch"
        ms.paused_until = step + cfg["pause_bars_after_kill"]
        reasons.append(
            f"KILL SWITCH: wallet {drawdown:.0%} below peak. Go to cash and pause "
            f"{cfg['pause_bars_after_kill']} candles."
        )
    elif step < ms.paused_until and target > current:
        target = current
        reasons.append("Trading paused after the kill switch - no new buying yet.")
    return target, exit_reason


def _worth_trading(change: float, step: int, ms: ManagerState, cfg: dict, reasons: list[str]) -> bool:
    """A voluntary trade must be large enough to pay its fees and respect the cooldown."""
    if abs(change) < cfg["min_rebalance"] - EPS:
        reasons.append(f"Change of {change:+.0%} is below the {cfg['min_rebalance']:.0%} minimum - not worth the fees.")
        return False
    if step - ms.last_trade_step < cfg["min_hold_bars"]:
        reasons.append(
            f"Cooldown: last trade was {step - ms.last_trade_step} candle(s) ago (minimum {cfg['min_hold_bars']})."
        )
        return False
    return True


def portfolio_manager(
    plan: ResearchPlan,
    proposal: TraderProposal,
    views: list[RiskView],
    row: dict,
    wallet: Wallet,
    peak: float,
    step: int,
    ms: ManagerState,
    cfg: dict,
) -> FinalDecision:
    """The risk view, then the re-entry block, then the hard limits (which skip the fee and cooldown checks)."""
    price = row["close"]
    current = wallet.exposure(price)
    reasons: list[str] = []
    target = _adopted_view(proposal, views, cfg["risk_profile"], reasons)
    target = _block_reentry(plan, ms, target, current, reasons)
    target, exit_reason = _hard_limits(wallet, price, peak, step, ms, cfg, target, current, reasons)
    approved = exit_reason is not None or _worth_trading(target - current, step, ms, cfg, reasons)
    if not approved:
        target = current
    action = _side(target, current, "BUY", "SELL", "HOLD")
    if approved and action != "HOLD":
        reasons.append(f"Approved: {action} to {target:.0%} BTC.")
    elif action == "HOLD" and approved:
        reasons.append("Nothing to change.")
    return FinalDecision(
        plan.rating,
        action,
        approved,
        float(target),
        float(current),
        reasons,
        proposal.stop_loss,
        proposal.take_profit,
        exit_reason if action != "HOLD" else None,
    )

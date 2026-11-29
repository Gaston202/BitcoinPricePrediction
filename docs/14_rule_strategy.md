# Rules-Based Strategy on the Two Models (no agent)

Notebook: `notebooks/08_agent_evaluation.ipynb` §2 (summary). Code: `src/evaluation/rule_strategy.py`. Run: `make rule` (= `python scripts/run_rule_strategy.py`, ~30 s once the
agent results exist). Tests: `tests/test_rule_strategy.py`. Results: `reports/results/rule/*.csv`.

## 1. Question

Can the team's two selected models, traded by simple fixed rules with no agent around them, meet the business
criterion (docs/01 §3): **higher Sharpe than buy-and-hold over the out-of-sample test window, net of 0.1% fees per
side**?

* **Direction model:** 1h binary LightGBM, Platt-calibrated (`src/modeling/selected_model.json`), giving P(up).
* **Range model:** 10% band of the next candle's low and 90% band of its high, from LightGBM quantile models with a
  conformal shift (`src/modeling/selected_price_model.json`). On the test window the bands are breached 9.95% (low)
  and 10.0% (high) of the time, as designed; they sit about ±0.65% from the close.

## 2. Rules (fixed before seeing any result)

Every 1h close:

| State | Rule |
|---|---|
| Flat → 100% long | P(up) > `entry` |
| Long → flat | P(up) < `exit`, **or** close ≤ stop, **or** close ≥ target |
| Stop / target | close at entry × exp(`k` × low band) / × exp(`k` × high band), fixed until the exit |
| Re-entry | The next candle that clears `entry` again; no minimum hold, no cooldown |

Two variants: **pure** (the rules above) and **trend-gated** (long only while the close is above its 200-candle
average; falling below it forces an exit).

Exam: identical to the agent (docs/13). Long-only, same `Wallet` and `simulate_exposure`, fills at the close.
Both models are retrained on candles before each window starts. Settings are chosen on the development period
(2023-01 → 2025-06) from 27 points: `entry` {0.52, 0.55, 0.58} × `exit` {0.45, 0.48, 0.50} × `k` {1, 2, 3}.

Success tiers, fixed in advance: (1) **pass** = test Sharpe > buy-and-hold; (2) **worth keeping** = also beats SMA200,
or matches it with a clearly smaller drawdown; (3) if pure fails and trend-gated works, the next agent gets a trend
backbone.

## 3. Results

Chosen on development, for both variants: `entry` 0.58, `exit` 0.45, `k` 3. These are corner values of the grid:
development prefers the fewest, widest trades it was offered.

Sharpe ratio, net of 0.1% fees, 1h candles (★ = out-of-sample):

| Strategy | Development | 2022★ | Test★ | Test return | Test max DD | Test trades |
|---|---|---|---|---|---|---|
| **Rule: pure** | −0.61 | −2.25 | **−2.15** | −52.1% | −53.3% | 398 |
| **Rule: trend-gated** | −0.67 | −1.23 | **−2.54** | −33.4% | −34.2% | 198 |
| Agent 1h (selected team) | | −1.54 | −1.17 | −21.4% | −31.8% | 262 |
| Model only (P(up) > 0.55) | | −3.20 | −1.05 | −41.0% | −50.4% | 511 |
| SMA200 filter (1h) | | −2.52 | −1.01 | −31.2% | −50.3% | 386 |
| Buy-and-hold | 1.79 | −1.31 | −0.31 | −23.3% | −53.7% | 1 |

**Significance** (paired block bootstrap, test window): both variants are *significantly worse* than buy-and-hold
(pure −1.84 [−3.50, −0.32], p = 0.99; trend-gated −2.23 [−4.32, −0.14], p = 0.98). Against the 1h agent the
differences (−0.98 and −1.37) are not significant.

## 4. Verdict

| Tier | Pure | Trend-gated |
|---|---|---|
| 1. Beats buy-and-hold on test | **FAIL** (−2.15 vs −0.31) | **FAIL** (−2.54 vs −0.31) |
| 2. Beats SMA200 or matches it with less drawdown | no | no (the drawdown is smaller, −34% vs −50%, but the Sharpe is much worse) |
| 3. Trend backbone helps | — | Only in 2022 (−1.23 vs −2.25), not on test |

**The two models traded by simple rules do not meet the business criterion, and do worse than the agent.**

## 5. Why: there is no tradable edge on the test window, even with no fees

| Fee per side | Dev pure | Dev trend-gated | Test pure | Test trend-gated |
|---|---|---|---|---|
| 0 | **+2.17** (B&H 1.79) | +1.38 | **−0.91** (B&H −0.31) | −1.28 |
| 0.05% | +0.80 | +0.36 | −1.53 | −1.92 |
| 0.1% (criterion) | −0.61 | −0.67 | −2.15 | −2.54 |
| 0.2% | −3.45 | −2.74 | −3.36 | −3.73 |

* **In development** the rules have a gross edge (zero-fee Sharpe 2.17 vs 1.79 for buy-and-hold), but about 1,240
  trades in 2.5 years at ~14% average exposure. 0.2% per round trip removes all of it.
* **On the test window there is no edge even before fees.** At zero fees the pure variant still trails buy-and-hold
  (−0.91 vs −0.31). Fees only make a losing signal lose faster.
* This agrees with phase 4. The direction model's own edge, beyond the reversal effect, is about 1–1.5 macro-F1
  points (docs/07): statistically real, but too small to pay for hourly round trips.
* **Not a tuning accident.** The full 27-point grid on the test window ranges from −9.2 to −2.1 (pure) and −6.8 to
  −1.7 (trend-gated): no setting comes close to buy-and-hold. A one-candle delay makes it worse (−2.47 pure).
* **The trend gate does not help on 1h.** A 200-hour average is a short-term filter that whipsaws (the 1h SMA200
  baseline is itself −1.01 on test), unlike the 4h/1D trend filters that beat the agent in docs/13.

## 6. What this means for the next agent

* The 1h direction model should **not** be the main trading signal at 1h, alone or with band stops.
* What worked in docs/13 is slow (4h/1D) and trend-based, and it controls risk. A next agent should trade on 4h or 1D
  candles with a trend backbone. P(up) and the range bands can at most fine-tune the size or timing of a trade
  inside that.
* The range bands are well calibrated (exactly 10% breaches), so they remain useful as **risk inputs** (stop
  distances, volatility-scaled sizing) even though they do not create returns.

## 7. Limitations

* One 15-month test window, in a falling market (BTC −23%).
* The chosen settings are at the edge of the grid (fewest trades). A wider grid was not tried, to keep the tuning
  as small as agreed; given the zero-fee test result, fewer trades would only make losses smaller.
* The direction model's features were chosen with data up to the test window start, which overlaps 2022 and the
  development period (docs/13 §2), so the development numbers are, if anything, optimistic.
* Stops are checked at the close, not intrabar.

## 8. Direction model only, at real Binance fees (2026-11-29)

Rules: long when P(up) > `entry`, flat when P(up) < `exit`, otherwise keep the position (no bands, no stops).
`entry` {0.52, 0.55, 0.58, 0.60} × `exit` {0.40, 0.45, 0.48, 0.50} are re-tuned on development **at each fee level**.
Fees are Binance spot **taker** rates per side (market orders at the close), according to third-party fee guides
from late 2026; check Binance's own fee page before relying on them. Results:
`reports/results/rule/direction_only_by_fee.csv`, `direction_breakeven_fee.csv`.

| Binance fee level (per side) | Chosen entry / exit | Dev Sharpe (B&H 1.80) | 2022 (B&H −1.31) | Test (B&H −0.31) | Test trades |
|---|---|---|---|---|---|
| Zero (reference only) | 0.55 / 0.48 | **3.31** (p = 0.01) | −0.49 | **+0.23** (p = 0.24) | 1,044 |
| VIP3 + BNB, 0.045% | 0.55 / 0.40 | 1.31 | −1.92 | −0.28 | 7 |
| VIP3, 0.060% | 0.55 / 0.40 | 1.10 | −2.01 | −0.28 | 7 |
| Regular + BNB, 0.075% | 0.55 / 0.40 | 0.88 | −2.09 | −0.28 | 7 |
| Regular, 0.100% | 0.55 / 0.40 | 0.52 | −2.23 | −0.29 | 7 |

* **At every real fee level, tuning turns the strategy into buy-and-hold.** With `exit` = 0.40 it almost never
  sells (7 trades and 99.8% exposure on test). Its test Sharpe of −0.28 is buy-and-hold's −0.31 minus a few
  trades. That technically passes the criterion, but it is buy-and-hold, not a use of the model.
* **The signal itself is real but tiny.** At zero fees it beats buy-and-hold in all three periods (development
  significantly). But it needs about 1,000 trades per 15 months.

Break-even fee for the zero-fee settings (0.55 / 0.48):

| Fee per side | 0% | 0.01% | 0.02% | 0.03% | 0.045% | 0.075% | 0.10% |
|---|---|---|---|---|---|---|---|
| Test Sharpe (B&H −0.31) | +0.23 | −0.08 | −0.40 | −0.71 | −1.19 | −2.15 | −2.95 |
| Dev Sharpe (B&H 1.80) | 3.31 | 2.78 | 2.24 | 1.69 | 0.87 | −0.81 | −2.23 |

The edge disappears at about **0.015–0.02% per side on test** and 0.025–0.03% in development. That is below every
taker rate except Binance's top VIP tiers (VIP 9 taker about 0.023%, maker about 0.011%), which need hundreds of
millions in monthly volume. **For a retail account (0.075–0.10%), the 1h direction model is not tradable on its
own.** To use it, trades would need to happen 5–10× less often (slower candles, or a signal combined over several
hours), or be made as near-zero-fee maker orders, which this backtest does not model.

## 9. Direction model + hourly trailing stop, no take-profit (2026-11-29)

Rules: long when P(up) > `entry`. Exit when P(up) < `exit` or the close is at or below the stop. The stop is set at
entry to close × exp(`k` × low band) and is **raised every hour** to max(stop, close × exp(`k` × the new low band)).
It never moves down, and there is no take-profit. Grid on development: `entry` {0.52, 0.55, 0.58} × `exit`
{0.45, 0.48, 0.50} × `k` {1, 2, 3, 5} (36 points; 5 added because trailing stops need room). Re-tuned at each fee
level. Results: `reports/results/rule/trailing_stop.csv` (+ `_grid.csv`).

| Fee per side | Chosen entry / exit / k | Dev (B&H 1.80) | 2022 (B&H −1.31) | Test (B&H −0.31) | Test return | Test max DD | Test trades |
|---|---|---|---|---|---|---|---|
| Zero (reference) | 0.55 / 0.48 / 5 | **3.30** (p = 0.01) | −0.45 | **+0.25** (p = 0.24) | +4.0% | −29.7% | 1,108 |
| 0.075% (regular + BNB) | 0.58 / 0.45 / 5 | 0.14 | −1.81 | **−1.58** (p = 0.94) | −42.9% | −47.0% | 386 |
| 0.10% (regular) | 0.58 / 0.45 / 5 | −0.56 | −2.20 | **−1.87** (p = 0.97) | −48.2% | −49.6% | 386 |

* **It fails the criterion at both retail fee levels.** It is better than the fixed band stop and target of §3 (−1.87
  vs −2.15 on test), but worse than the direction model alone (§8) and the 1h agent (−1.17).
* **The trailing stop does not add an edge.** At zero fees it scores the same as the direction model alone (3.30 vs
  3.31 in development, +0.25 vs +0.23 on test). The stop only changes which trades happen, not whether they pay.
* **Development keeps choosing the widest stop on offer** (k = 5, the grid's edge). With 0.58 / 0.45 on test, the
  stop is the exit reason for 75% of exits at k = 1 (median hold 6 h), 47% at k = 3 (12 h) and 34% at k = 5 (16 h).
  A tighter stop means more trades and more fees. Across the whole grid, the mean test Sharpe goes from −4.90
  (k = 1) to −3.30 (k = 5) at 0.1%.
* **No setting works.** All 36 settings lose on test at 0.075% (best −1.22) and at 0.10% (best −1.63).

## 10. Trend backbone, ML only as an overlay (2026-11-29)

The trend rule makes the decisions: long while the close of the last **completed** 4h or 1D candle is above its
200-candle average, otherwise cash. The ML models are only allowed to fine-tune it, checked every hour:

| Overlay | Rule | Tuned on development |
|---|---|---|
| `trend` | The trend rule alone (the benchmark the ML must beat) | — |
| `trend+timing` | In an uptrend, wait to enter until P(up) > `entry`; exit when the trend turns down | `entry` {0.50, 0.52, 0.55, 0.58} |
| `trend+sizing` | In an uptrend, exposure = min(1, `c` ÷ the range model's predicted width (90% high − 10% low), averaged over 24 h) | `c` {0.6, 0.9, 1.2, 1.5}% |
| `trend+timing+sizing` | Both | 16 points |

Simulated on the 1h grid for every variant (so the trend-only numbers differ slightly from docs/13's 4h/1D grid).
Results: `reports/results/rule/trend_overlay*.csv`.

Sharpe at 0.10% fee per side (0.075% gives the same ranking):

| Trend | Overlay | Dev | 2022★ | Test★ | Test return | Test max DD | Test trades |
|---|---|---|---|---|---|---|---|
| 1D | **trend** | 1.28 | 0.00 | **+0.50** | +10.7% | −21.1% | 9 |
| 1D | trend+timing (0.50) | 1.27 | 0.00 | +0.53 | +11.5% | −20.6% | 9 |
| 1D | trend+sizing (1.5%) | 1.19 | 0.00 | +0.41 | +8.1% | −21.2% | 24 |
| 1D | trend+timing+sizing | 1.18 | 0.00 | +0.44 | +8.9% | −20.8% | 24 |
| 4h | **trend** | 1.60 | −0.85 | **+0.21** | +2.5% | −30.1% | 75 |
| 4h | trend+timing (0.50) | 1.63 | −0.86 | +0.17 | +1.5% | −30.8% | 75 |
| 4h | trend+sizing (1.5%) | 1.62 | −0.91 | +0.16 | +1.4% | −29.3% | 88 |
| 4h | trend+timing+sizing (0.55, 1.5%) | 1.65 | −1.13 | +0.16 | +1.3% | −29.5% | 71 |
| | Buy-and-hold | 1.80 | −1.31 | −0.31 | −23.3% | −53.7% | 1 |

(1D in 2022: the trend was down all year, so every variant stayed in cash.)

**Verdict.**

* **The trend backbone passes the criterion**, on both 4h and 1D, in both out-of-sample periods, with a third to half
  of buy-and-hold's drawdown. It is not significant (test: 1D +0.81, p = 0.17; 4h +0.51, p = 0.27).
* **The ML overlays add nothing.** Every difference against the trend rule alone is within ±0.08 Sharpe on test.
  The only nominally "significant" one (1D timing +0.03, p = 0.04) comes from 9 trades and is one of 12 comparisons:
  noise.
* **Development again picks the setting that uses the ML the least:** `entry` 0.50 (P(up) is above it most hours,
  so entries are delayed by an hour or two at most) and `c` 1.5% (the largest, so sizing is closest to full
  size). Sizing by the range width cuts exposure in calm uptrends, which are the profitable periods, and costs extra
  rebalances.

## 11. Overall conclusion for the ML models

Across five rule designs (§3, §8, §9, §10) the result is consistent:

1. **The 1h direction model has a real but tiny signal.** It pays at zero fees, but it breaks even at about
   0.02% per side, far below Binance retail fees (0.075–0.10%).
2. **The range model is well calibrated** (exactly 10% breaches) but does not create returns, neither as stops nor
   as a size.
3. **What meets the business criterion is a slow trend rule**, and the ML models do not improve it.

For the next agent, the honest design is a **slow trend strategy whose value is risk control** (drawdown −21% vs
−54%). The ML outputs are used, if at all, as explained risk information on the dashboard rather than as trade
triggers. Alternatively, the models would need retraining for a slower target (4h/1D) before they can be expected
to help, and phase 4 already found no 1D direction edge.

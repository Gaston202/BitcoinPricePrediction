# Agent Evaluation: the Business Criterion (CRISP-DM Phase 5)

Notebook: the former `notebooks/08_agent_evaluation.ipynb`, in git history (commit `63c7ae0`); the current notebook 08 evaluates the final pick, the single LLM agent. Code: `src/evaluation/portfolio.py` (paper wallet, baselines,
metrics, bootstrap test), `src/evaluation/agent_backtest.py` (data and windows), `src/evaluation/agent_experiments.py`
(tuning, selection, evaluation, ablation, sensitivity, deflated Sharpe), `src/evaluation/deflated_sharpe.py`,
`src/evaluation/forward_test.py`. Reproduce everything: `make agent` (= `python scripts/run_agent_evaluation.py all`,
~6 min; the preset grid `make tune` takes ~1.5 h); the forward test: `python scripts/run_forward_test.py run`.
Results: `reports/results/agent/*.csv`.

## 1. Question

> **Business success criterion (docs/01 §3):** the strategy achieves a higher Sharpe ratio than buy-and-hold BTC
> over the out-of-sample test period, net of 0.1% trading fees per side.

Beating buy-and-hold in a falling market only requires holding less BTC, so the agent is also compared with five
simpler strategies. If a one-line rule does as well, the agent's complexity is not justified.

| Baseline | Rule |
|---|---|
| `cash` | Never invest |
| `buy_and_hold` | 100% BTC from the first candle |
| `static_50` | 50% BTC, rebalanced when it drifts |
| `sma200_filter` | 100% BTC when the close is above its 200-candle average, else cash |
| `ema20_50_cross` | 100% BTC while EMA20 > EMA50 |
| `vol_target` | Exposure = 40% target volatility ÷ recent volatility (max 100%) |
| `model_only` (1h) | Follow the team's LightGBM alone: 100% when P(up) > 52% |

All of them, and the agent, trade through the same `Wallet` with the same fee and rebalance band. A unit test checks
that replaying the agent's targets through `simulate_exposure` reproduces its equity exactly.

## 2. Protocol

| Period | Dates | Used for |
|---|---|---|
| **Development** | 2023-01-01 → 2025-06-30 | Choosing presets and the analyst team, by Sharpe. Nothing else |
| 2022_bear | 2022 | Out-of-sample |
| 2023_bull | 2023 | In-sample (inside development) |
| 2025_range | 2025 | Half in development |
| **test** | 2025-07-09 → 2026-09-30 | Out-of-sample: the team's test window |

* **Presets** (conviction smoothing, cooldown, minimum rebalance): a 48-point grid per candle size on the development
  period. The `marouen` presets ranked 3rd (1h), 12th (4h) and 17th (1D) of 48; the winners now sit in
  `INTERVAL_PRESETS`, and a unit test keeps them equal to `preset_tuning.csv`.
* **Team** (development Sharpe): `core` (trend, momentum, volatility, volume), `core+sentiment` (+ funding, long/short,
  Fear & Greed), `hybrid_lexicon` (+ news scored by the lexicon), `hybrid_llm` (+ news scored by the LLM, once its
  scores exist). Selected: **1h `core+sentiment`, 4h `hybrid_lexicon`, 1D `core`**. `hybrid_llm` (news read by
  Nemotron 3 Ultra) ranked last on all three candle sizes, so it was not selected. For the record, on the test
  window it scored 4h −0.26 / 1D +0.23 / 1h −1.12, against `core` at +0.33 / +0.18 / −1.52: better on 1h only.
* **The quant analyst's model** was itself chosen in phase 4 with the test window visible. Re-running that choice
  without the test window (`scripts/check_model_selection_without_test.py`) still picks the 1h binary target, with
  LightGBM 2nd of 9 models (3rd with all windows): the choice does not depend on the agent's test window.
* **Inputs are frozen** (`data/external/`): funding, Fear & Greed and news are snapshots, so the numbers below do not
  change when the APIs do.

## 3. Results

Sharpe ratio, net of 0.1% fees (★ = out-of-sample):

| Strategy | 1h 2022★ | 1h test★ | 4h 2022★ | 4h test★ | 1D 2022★ | 1D test★ |
|---|---|---|---|---|---|---|
| **Agent (selected team)** | −1.54 | −1.17 | −1.00 | **−0.05** | −1.87 | **+0.18** |
| Buy-and-hold | −1.31 | −0.31 | −1.39 | −0.32 | −1.34 | −0.34 |
| SMA200 filter | −2.52 | −1.01 | −0.84 | +0.22 | 0.00 | +0.41 |
| EMA20/50 cross | −1.45 | −0.42 | −1.55 | +0.26 | −1.91 | −0.45 |
| Static 50% | −1.45 | −0.20 | −1.51 | −0.20 | −1.43 | −0.25 |
| Vol target | −1.60 | −0.43 | −1.39 | −0.54 | −1.26 | −0.51 |

Test window (2025-07-09 → 2026-09-30; BTC −23 to −25%):

| | Return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| Agent 1h | −21.4% | −1.17 | −31.8% | 262 |
| Agent 4h | −1.9% | −0.05 | −19.8% | 60 |
| Agent 1D | +1.9% | +0.18 | −16.0% | 17 |
| Buy-and-hold | −23 to −25% | −0.31 to −0.34 | −53 to −54% | 1 |
| SMA200 filter 4h / 1D | +3.1% / +8.4% | +0.22 / +0.41 | −30.0% / −19.8% | |

**Significance** (paired circular block bootstrap of the Sharpe difference, one-week blocks, 2,000 resamples): no
out-of-sample difference between the agent and buy-and-hold is significant. Test window: 4h +0.26 [−1.49, +2.00],
p = 0.39; 1D +0.52 [−1.07, +2.36], p = 0.26.

## 4. Verdict on the business criterion

A daily strategy decides on the close it would trade at. In practice it can only trade just before that close, so
a result that holds only for a fill at exactly that price is not a result. **A pass therefore counts only if the
agent beats buy-and-hold both when filled at the decision candle's close and when filled one candle later**
(`sensitivity.csv`, 0.1% fee, no slippage; buy-and-hold is unaffected by a one-candle delay).

| Candles | Same-candle fill | Next-candle fill | Verdict | Significant? | Beats SMA200? |
|---|---|---|---|---|---|
| 1h | −1.17 vs −0.31 | −1.24 vs −0.31 | **FAIL** | — | no |
| 4h | −0.05 vs −0.32 | +0.05 vs −0.32 | **PASS** | no (p = 0.39) | no |
| 1D | +0.18 vs −0.34 | −1.04 vs −0.34 | **FAIL** (passes only with same-candle fills) | no (p = 0.26) | no |

**The criterion is met on 4h candles only, and the evidence is weak**:
* In the six out-of-sample cases (2 windows × 3 candle sizes) the agent beats buy-and-hold in 3, never significantly.
* The SMA200 filter has the higher Sharpe in 5 of the 6. The agent's edge over buy-and-hold is mostly being out of
  the market in a downtrend, which a one-line trend filter also achieves.
* The agent's clear, measurable benefit is **risk**: a test-window max drawdown of −16% (1D) and −20% (4h) against
  −53 to −54% for buy-and-hold, with a written reason for every trade.

## 5. Multiple testing: the Deflated Sharpe Ratio

Each selected team is the best of **51 configurations** tried on the development period for its candle size
(the 48-point preset grid, tuned with `core`, and the 3 other teams at the chosen preset). The best of many noisy
Sharpe ratios is high by luck alone. The **Deflated Sharpe Ratio** (DSR, Bailey & López de Prado 2014) is the
probability that the true Sharpe is above zero once that selection, the skew and the fat tails of the returns are
accounted for. "All intervals" counts all 153 configurations, as if the candle size had also been picked after
seeing the results. The **Probabilistic Sharpe Ratio** (PSR) is the same probability without the selection
correction. On the test window nothing was selected, so the PSR is the right statistic there
(`deflated_sharpe.csv`).

| Candles | Development Sharpe | PSR | DSR (51 / 153 trials) | Test Sharpe | PSR |
|---|---|---|---|---|---|
| 1h | +1.04 | 0.95 | 0.71 / 0.64 | −1.17 | 0.10 |
| 4h | +1.85 | 1.00 | **0.98 / 0.97** | −0.05 | 0.48 |
| 1D | +1.42 | 0.99 | 0.91 / 0.89 | +0.18 | 0.58 |

* **Development period:** only the 4h Sharpe survives the selection at the usual 95% level. The 1h Sharpe (1.04) is
  about what the best of 51 skill-less tries would reach (DSR 0.71).
* **Test window:** no candle size shows evidence of a positive true Sharpe (PSR ≤ 0.58, against 0.95 for
  evidence). The 4h pass in §4 is a smaller loss than buy-and-hold, not a positive risk-adjusted return.

## 6. Ablation (remove one part, rerun; Δ Sharpe, negative = the part helps)

| Part | 1h dev / test | 4h dev / test | 1D dev / test | Reading |
|---|---|---|---|---|
| Conviction smoothing | −1.40 / −0.62 | −0.45 / +0.26 | −0.67 / −0.38 | Helps nearly everywhere: it is what keeps fees down |
| Risk team | −0.51 / −0.41 | −0.05 / +0.03 | −0.09 / +0.22 | Helps on 1h |
| Stop-loss / take-profit | +0.62 / +0.86 | −0.20 / +0.24 | −0.05 / −0.09 | Hurts on 1h (stopped out by noise); helps in 2022 everywhere (−1.6 on 4h, −0.8 on 1D) |
| Trend analyst | +0.07 / +1.11 | −0.65 / +0.21 | −0.25 / −0.14 | Helps most on 4h in development and in 2022 (−0.44); mixed elsewhere |
| Sentiment (funding, F&G) | −0.18 / −0.35 | +0.01 / +0.35 | — | Helps on 1h; no help on 4h |
| News (lexicon) | — | −0.11 / +0.04 | — | Within noise |
| Memory re-weighting | −0.06 / −0.57 | +0.17 / +0.26 | −0.23 / −0.13 | Helps on 1h and 1D, hurts on 4h |
| Kill switch | 0.00 / +0.01 | 0.00 / 0.00 | 0.00 / 0.00 | Fired only on 1h in 2022 (removing it: +0.26 there); elsewhere drawdowns stayed under 25% |

Most analyst contributions are under ±0.4 Sharpe and change sign between the development and test periods, which is
the size of the bootstrap noise. Only conviction smoothing helps consistently.

## 7. Robustness

* **Fees.** 4h test Sharpe goes from +0.05 (0.05% fee) to −0.44 (0.2% + 10 bp slippage); 1D from +0.21 to +0.07.
  1h is fee-bound: development Sharpe 1.04 at 0.1%, 0.51 at 0.2%.
* **Execution delay.** Filling one candle after the decision instead of at its close: 4h −0.05 → +0.05 (robust),
  **1D +0.18 → −1.04 (fragile)**. The 1D result depends on same-close execution, which a daily strategy can only
  approximate by trading just before midnight UTC, so §4 counts it as a fail.
* **Rule parameters** (stop 1.5–3 ATR, take-profit 3–6 ATR, thresholds ×0.75–1.25, smoothing ×0.5–2, three risk
  profiles): 4h test Sharpe ranges from −0.44 to +0.51 and 1D from −0.17 to +0.43. The chosen settings are mid-range,
  not cherry-picked, and the sign of the test result is not stable under reasonable changes.

## 8. Forward test: the frozen agent on unseen data (2026-10-01 → 2026-11-29)

Every result above uses data that existed when the settings were chosen. The forward test does not: it runs the
**frozen** configuration on the candles Binance published after the snapshot, which nobody had seen when anything
was chosen.

* **Frozen first.** The settings and the code commit were recorded in `forward_config.json` before any forward data
  was downloaded (commit `63e5063` records code commit `c2c2015`). The inputs were frozen in the next commit
  (`edc6e19`), the results in the one after. `run_forward_test.py run` stops if any setting differs from the record.
* **Inputs.** 1,433 hourly candles (358 at 4h, 59 at 1D), funding, Fear & Greed, and 47 Hacker News headlines over
  32 of the 59 days (the same thin coverage as Aug–Sep 2026), scored with the lexicon.
* **The 1h quant model is refit by the frozen procedure**, on the candles before 2026-10-01, as the test-window run
  refit it on the candles before the test window. The procedure and its settings are frozen, not the fitted
  weights; no forward candle reaches the model.
* **hybrid_llm was not forward-tested:** it was not selected on any candle size, and scoring the new days with the
  LLM would spend OpenRouter quota for a team that plays no part in the verdict.
* **Nothing is selected or tuned here.** These results change no choice and no earlier number.

BTC fell 28–30% in the window. Sharpe ratios annualized from two months are large and very noisy; read the signs
and the returns, not the magnitudes (`forward_metrics.csv`, `forward_sharpe_tests.csv`).

| | 1h | 4h | 1D |
|---|---|---|---|
| **Agent, same-candle fill** (return / Sharpe) | −6.6% / −2.82 | −3.6% / −2.20 | −5.6% / −2.67 |
| Agent, next-candle fill | −5.2% / −2.14 | −2.3% / −1.39 | −5.0% / −2.34 |
| Buy-and-hold | −28.1% / −4.14 | −28.5% / −4.52 | −30.1% / −5.67 |
| SMA200 filter | −15.8% / −5.93 | −8.2% / −3.38 | −16.0% / −3.62 |
| Cash | 0.0% / 0.00 | 0.0% / 0.00 | 0.0% / 0.00 |
| Agent max drawdown (buy-and-hold) | −8.5% (−35.7%) | −6.6% (−34.4%) | −7.4% (−31.9%) |
| Agent vs buy-and-hold: Δ Sharpe [95% CI], p (same-candle fills) | +1.32 [−2.49, +5.67], p = 0.27 | +2.32 [−3.99, +8.54], p = 0.24 | +3.01 [−0.68, +7.33], p = 0.06 |
| Agent vs SMA200: Δ Sharpe [95% CI], p (same-candle fills) | +3.11 [+0.24, +7.08], p = 0.01 | +1.18 [−2.53, +4.91], p = 0.34 | +0.95 [−1.23, +4.17], p = 0.23 |

**Reading:**
* The frozen agent beats buy-and-hold on every candle size, with both fill timings, and also beats the SMA200
  filter. Of the 12 bootstrap tests (3 candle sizes × 2 baselines × 2 fill timings), 3 have p < 0.05: 1h vs
  SMA200 (p = 0.014 same-candle, 0.004 next-candle) and 1D vs buy-and-hold with next-candle fills (p = 0.042;
  0.062 same-candle). Only 1h vs SMA200 next-candle survives a Bonferroni correction for 12 tests (0.05 / 12 =
  0.004), and only just. **Over two months, no win over buy-and-hold is convincing.**
* It is again a **falling market**, so holding less BTC wins by construction: the agents held 13–31% BTC on
  average, and **cash beat every strategy**.
* On 1h, following the ML model alone had a higher Sharpe than the agent (−1.76 vs −2.82) but a bigger loss
  (−10.1% vs −6.6%).
* Two months is far too short to confirm or reject the test-window verdict; it is consistent with it.

## 9. Exploratory: the SMA200 filter as the backbone (development period only)

*Exploratory, not used for the verdict.* §11 #1 proposed letting the SMA200 filter decide whether to hold BTC
and the agent size the position inside an uptrend. It was tried **on the development period only**, so it touches
neither the test window nor the forward test, and the selected configuration is unchanged
(`trend_backbone_dev.csv`). Target BTC share = 0 below the SMA200, else floor + (1 − floor) × the agent's target.

| Candles | Agent alone | SMA200 filter alone | Backbone, floor 0% | Backbone, floor 50% |
|---|---|---|---|---|
| 1h | 1.04 (−25%) | 0.71 (−44%) | 0.80 (−24%) | 0.76 (−34%) |
| 4h | 1.85 (−15%) | 1.62 (−27%) | 1.83 (−13%) | 1.74 (−19%) |
| 1D | 1.42 (−19%) | 1.27 (−32%) | 1.37 (−17%) | 1.34 (−21%) |

Sharpe (max drawdown), development period. The backbone trades only when the agent or the filter changes its
target, re-priced at the candle close. **The idea is not supported:** neither variant beats the agent alone on any
candle size. The 0% floor trims the drawdown by 2–3 points on 4h and 1D at a slightly lower Sharpe, and costs
0.24 Sharpe on 1h (more trades); the 50% floor raises the return (4h: +194% vs +135%) at a lower Sharpe. It is not
worth a test-window run.

## 10. Limitations

* One test window of 15 months and a forward window of 2 months, both in falling markets. A strategy that holds less
  BTC wins by construction; a rising market would be a harder exam.
* After the multiple-testing correction, only the 4h development Sharpe is distinguishable from selection luck (§5),
  and no test-window Sharpe is credibly above zero.
* The team selection (4h `hybrid_lexicon` over `core`) did not carry over to the test window (−0.05 vs +0.33):
  with these sample sizes, development Sharpe ranks are noisy. Fewer choices would be more honest than more tuning.
* News is from one tech-leaning source, with no predictive value on its own ([docs/12](12_news_sentiment.md)).
* No shorting, no leverage, no funding cost; fills at the candle close (or one candle later) with fixed fees.

## 11. What would make the agent better (future work)

1. ~~Make the trend filter the backbone~~ tried on the development period (§9): no Sharpe gain. Simpler agents
   with fewer tuned choices are the more promising direction.
2. Evaluate on more out-of-sample history with walk-forward re-tuning (e.g. yearly), not one split.
3. Keep the forward test running: rerun `run_forward_test.py` on a longer window with the same frozen config.
4. Execute 1D decisions at a fixed time before the close, and model that delay in the backtest.

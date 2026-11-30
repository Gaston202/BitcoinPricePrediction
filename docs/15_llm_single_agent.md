# Single LLM Agent: one model decides, with on-chain, sentiment, news and the ML models

Notebook: `notebooks/08_agent_evaluation.ipynb` §3–10 (leakage test: §9). Code: `src/llm_agent/` (inputs, brief, LLM client, simulator, decision loop, leakage probe, evaluation),
`src/data/onchain.py` (free on-chain data). Run: `scripts/run_llm_agent.py`. Tests: `tests/test_llm_agent.py`.
Results: `reports/results/llm_agent/`. Every LLM answer is cached in `data/external/llm_agent_responses*.jsonl`,
so the evaluation can be rerun without calling any model.

## 1. Question

The multi-agent trader (docs/11, docs/13) passes the business criterion only on 4h (1D only when every trade fills at the decision price) and loses to a one-line
trend rule, and rule strategies on the team's ML models fail at retail fees (docs/14).
Can **one LLM**, given everything we have, decide better?

> **Business criterion (docs/01 §3):** Sharpe ratio above buy-and-hold BTC over the out-of-sample test window
> (2025-07-09 → 2026-09-30), net of 0.1% fees per side.
> **Worth keeping** (set before any run): it also beats the 1D SMA200 trend rule.

## 2. Design (agreed before any run)

| Decision | Choice |
|---|---|
| Who decides | The LLM. No risk rules outside it (only 1x and liquidation in the simulator) |
| Answer | JSON `{"action": LONG \| SHORT \| FLAT \| HOLD, "reason": ...}`. LONG = 100% long, SHORT = 100% short, FLAT = cash, HOLD = keep. Unreadable answer = HOLD (none happened) |
| Two variants from the same answers | **Long/short**: shorts through a 1x BTCUSDT perpetual, paying or receiving the historical 8h funding, liquidated at zero equity. **Long-only**: SHORT means cash |
| Frequency | Daily and 4h (Haiku); 1h (Inkling-2-Mini, §6) |
| Fees and fills | 0.1% per side on the traded notional (a long→short flip trades twice the wallet), fills at the candle close, plus a one-candle-delay check |
| Memory | Current position, its % P&L since entry, the last 5 decisions with the market move after each |
| Anonymisation | No dates and no price levels: only % distances, % changes, z-scores and ratios |
| Protocol | Fixed prompt (`v1`), temperature 0, every answer cached with its reason |

### What the LLM sees (`src/llm_agent/brief.py`, all known at the decision candle's close)

| Block | Inputs | Source, availability |
|---|---|---|
| Trend | Distance to SMA200 on 4h and 1D candles; 7- and 30-day returns | Binance snapshot; last completed candle |
| On-chain | Active addresses and tx count (7-day average, z-score vs the last year), hash rate 30-day change, MVRV and its 30-day change, exchange net flow over 7 days (% of exchange reserves), exchange reserves 30-day change | CoinMetrics Community API (free). Day D usable from D + 27 h, because it is published at ~02:00 UTC on D+1 |
| Sentiment | Funding rate (latest and 7-day average), Fear & Greed, stablecoin supply 30-day change | Binance, alternative.me, DefiLlama; day D usable from D + 1 day |
| ML models (labelled "weak") | 1h P(up): latest and 24h average; next-4h high and low bands at 10/50/90% | The team's selected models (docs/07), retrained only on candles before the window starts |
| News | Up to 10 headlines from the last 24 h, with years, months, quarters and every number removed | Hacker News snapshot |

The system prompt explains each input and states that "historically the daily 200-candle trend has been the most
reliable single input", that the ML models are weak, and that a round trip costs 0.2%.

## 3. Leakage probe

The LLMs were trained on data that covers most of the backtest period. 100 random daily briefs from 2022 → 2026
were shown to Claude Haiku 5.5, which was asked for the calendar year and the direction of the next 30 days.

| Brief | Year correct (chance ≈ 20–24%) | Next 30 days correct (base rate 59%) |
|---|---|---|
| v1: scrubbed headlines | **48%** | 56% |
| v2: news as scores only | **51%** | 58% |
| v1, **Inkling-2-Mini** (local) | **45%** | 54% |

* **The model recognises the period**, and removing the headlines does not change that. The anonymised numbers give
  the era away: MVRV level, stablecoin growth and trend levels each look different from cycle to cycle.
* **It cannot tell what happens next.** It is at or below the base rate on the next 30 days, so it is not replaying
  remembered prices. It is also worst on 2026 (1–2 of 16 correct), most of the test window, which fits a training
  cutoff around then.
* **Inkling-2-Mini behaves the same way** (same 100 briefs): it recognises the era (45%) but is below the base rate
  on the next 30 days (54%), and it never names 2026 (0 of 16), a sign that its training data stops before most
  of the test window. On the 23 test-window briefs it gets 70% vs a 61% base rate (two briefs, within chance).
* Because switching to scores did not reduce the leak, the runs keep v1 (with headlines). Leakage remains the
  main caveat of this approach (§7).

## 4. Results on the test window (Claude Haiku 5.5, paid, no reasoning)

### Daily decisions (449 calls, $0.13)

| Strategy | Return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| **LLM, long/short** | **+39.8%** | **1.01** | −21.3% | 11 |
| LLM, long/short, one-candle delay | +25.4% | 0.75 | −23.3% | 11 |
| **LLM, long-only** | +5.6% | 0.31 | −17.7% | 5 |
| LLM, long-only, one-candle delay | −10.2% | −0.33 | −24.4% | 5 |
| Trend rule long/short (1D SMA200) | +39.0% | 1.03 | −24.6% | 9 |
| Trend rule long-only (1D SMA200) | +8.4% | 0.41 | −19.8% | 9 |
| Multi-agent, 1D (docs/13) | +2.0% | 0.18 | | |
| Buy-and-hold | −24.9% | −0.34 | −53.0% | 1 |

### 4h decisions (2,688 calls, ~$0.77)

| Strategy | Return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| **LLM, long/short** | **+41.1%** | **1.04** | −20.8% | **15** |
| LLM, long/short, one-candle delay | +36.1% | 0.94 | −21.4% | 15 |
| **LLM, long-only** | +6.5% | 0.36 | −20.8% | 5 |
| LLM, long-only, one-candle delay | +4.2% | 0.27 | −21.4% | 5 |
| Trend rule long/short (4h SMA200) | +25.3% | 0.69 | −23.9% | 75 |
| Trend rule long-only (4h SMA200) | +3.1% | 0.22 | −30.0% | 75 |
| Multi-agent, 4h (docs/13) | −1.9% | −0.05 | | |
| Buy-and-hold | −22.9% | −0.32 | −53.5% | 1 |

**Significance** (paired block bootstrap of the Sharpe difference, one-week blocks): none of the differences is
significant. Against buy-and-hold: daily long/short +1.35 (p = 0.17), 4h long/short +1.36 (p = 0.18), 4h long-only
+0.68 (p = 0.23). Against the 4h trend rule long/short: +0.35 (p = 0.33).

## 5. Verdict

| Run | Criterion (beats buy-and-hold) | Beats the trend rule at its own interval | Beats the 1D trend rule ("worth keeping") |
|---|---|---|---|
| Daily, long/short | **PASS** (1.01 vs −0.34) | tie (1.01 vs 1.03) | tie |
| Daily, long-only | **PASS** (0.31 vs −0.34) | no (0.31 vs 0.41) | no |
| 4h, long/short | **PASS** (1.04 vs −0.32) | **yes** (1.04 vs 0.69) | tie (1.04 vs 1.03) |
| 4h, long-only | **PASS** (0.36 vs −0.32) | **yes** (0.36 vs 0.22) | no (0.36 vs 0.41) |
| 1h, long/short (Inkling, §6) | **PASS** (1.52 vs −0.31, p = 0.03) | **yes** (1.52 vs −1.03) | **yes** (1.52 vs 1.03) |
| 1h, long-only (Inkling, §6) | **PASS** (0.67 vs −0.31) | **yes** (0.67 vs −1.01) | **yes** (0.67 vs 0.41) |

**Final pick: the single LLM agent with Inkling-2-Mini, hourly decisions, long/short** (§6): Sharpe 1.52 vs
−0.31 for buy-and-hold, +82% vs −23%, 13 position changes, p = 0.03, free on a local GPU, and it passed the leakage
probe. Runner-up: Haiku 5.5 at 4h (Sharpe 1.04), the same agent with another model.

* **The single LLM agent passes the criterion in all six runs** (four with Haiku, two with Inkling at 1h). It is the best agent in the project: at 4h it
  beats the multi-agent by about +1.1 Sharpe, and it holds up when fills come one candle late.
* **Most of the result is the daily trend rule.** The daily positions match the 1D SMA200 long/short rule on 84% of
  days, nearly every reason starts with the daily trend, and the prompt told it the daily trend is the most
  reliable input. It held its position in 93% (daily) and 93% (4h) of decisions.
* **What the LLM adds is fewer trades and judged exits, not new information.** At 4h it traded 15 times instead of
  the 4h trend rule's 75. It kept the daily direction and waited until short-term signals agreed. Examples of its
  exits: *"the short has a +20% gain, but the last five 4h steps all rose 1–3%, funding is negative (shorts are
  paying)"* and *"extreme fear (F&G 10), a low MVRV of 1.25 … argue against adding short exposure"*. On-chain,
  news and the ML models are cited, but rarely change the decision.
* **Shorting is where the return comes from** in a falling test window: long-only is close to the trend rule,
  long/short adds about +0.7 Sharpe.

## 6. The final pick: hourly decisions with Inkling-2-Mini (10,752 calls, free)

The same agent, prompt `v1` and brief, deciding every hour on the full test window with **Inkling-2-Mini**
(`unsloth/Inkling-2-Mini-GGUF`), run on the local GPU through Unsloth Studio with `reasoning_effort="low"`.
12.8 hours, no invalid answers, no cost.

| Strategy | Return | Sharpe | Max drawdown | Trades | Fees |
|---|---|---|---|---|---|
| **LLM (Inkling), long/short** | **+82.1%** | **1.52** | −22.4% | **13** | $15 |
| LLM (Inkling), long/short, one-candle delay | +81.5% | 1.52 | −22.4% | 13 | $15 |
| **LLM (Inkling), long-only** | +21.7% | 0.67 | −26.8% | 9 | $8 |
| Trend rule long/short (1h SMA200) | −44.8% | −1.03 | −57.8% | 386 | $526 |
| Trend rule long-only (1h SMA200) | −31.2% | −1.01 | −50.4% | 386 | $291 |
| Multi-agent, 1h (docs/13) | −21.3% | −1.17 | | | |
| Buy-and-hold | −23.3% | −0.31 | −53.8% | 1 | $1 |

**Significance** (same bootstrap): long/short vs buy-and-hold +1.83 Sharpe, **p = 0.03** (95% interval −0.09 to
+4.11, just touching zero); vs the 1h trend rule long/short +2.55 (p = 0.007); vs the multi-agent +2.69 (p = 0.002).
Long-only vs buy-and-hold +0.97 (p = 0.06).

**Every position it took:**

| Position | From → to | Days | Gain |
|---|---|---|---|
| Long | 2025-07-09 → 2025-11-04 | 118 | −7.7% |
| **Short** | 2025-11-05 → 2026-02-25 | 111 | **+33.4%** |
| Long | 2026-02-27 → 2026-02-28 | 1 | −5.6% |
| Long | 2026-03-01 → 2026-06-02 | 92 | +6.5% |
| **Short** | 2026-06-02 → 2026-06-11 | 9 | **+11.6%** |
| Long | 2026-06-12 → 2026-06-25 | 12 | −4.9% |
| **Long** | 2026-06-27 → 2026-09-30 | 94 | **+39.0%** |

(gains are the BTC move before fees and funding; one-day cash periods between positions are left out)

* **Passes the criterion at the hardest frequency**, where the 1h trend rule and every rule on the ML models lose to
  fees (docs/14). It is the only run in the project with p < 0.05, though not after deflating for the trials (§10.2).
* **Extreme patience:** 13 position changes in 10,752 hours. It followed "change only when the evidence clearly
  favours it". Its first short: *"Price is below both 4h and daily 200-candle averages with weak 7/30-day returns,
  positive exchange net flow, whale selling headlines and Fear & Greed at 23. Funding is only slightly positive."*
* **A few decisions carry the result:** two shorts and the last long make almost all of it.
* **Passed the same leakage probe as Haiku** (§3): it recognises the era but not what happened next.

Two other hourly runs were stopped early and are not reported: ERNIE 5.5 Flash (free, capped at 1,000 calls a day)
held a single long, and qwen3:8b (local, Ollama) flipped LONG ↔ cash every few hours and lost to fees.

## 7. Limitations

* **Multiple testing and the trend rule (§10).** Deflated for the 10 strategies tried on the test window, the
  Sharpe is not significant (DSR 0.81), and the agent does not beat the plain daily SMA200 rule significantly
  (+0.42 Sharpe, p = 0.30).
* **Leakage.** Both models recognise the year about half the time (§3). It shows no knowledge of what happened next,
  but the test window is still partly inside its training data. A test window after the model's training cutoff
  would be the clean exam.
* **No development check.** To save time and money the prompt went straight to the test window (the agreed protocol
  had a development check first). The prompt was never revised, so the test window was used once, but the result
  is one run of one prompt.
* **The prompt contains the answer key.** It says the daily trend is the most reliable input. A run without that
  sentence (about $0.13 for daily) would show how much of the result is the LLM's own judgement.
* **One 15-month test window, in a falling market**, which favours anything that can short or hold cash.
* **Not repeatable outside the cache.** OpenRouter does not list temperature as a supported setting for Haiku 5.5,
  so a new call can answer differently. The cached answers make the evaluation itself exactly repeatable.
* Exchange flows are CoinMetrics "flash" estimates as downloaded on 2026-11-29 (they can be revised later). Longs are
  spot and shorts are a perpetual, with no borrow cost beyond funding.

## 8. Next steps

1. Rerun the daily test without the trend hint in the prompt (~$0.13): is the LLM adding judgement, or carrying out
   the rule we gave it?
2. Paper-trade it live from today. That is the only window certainly after the model's training data.
3. Repeat the Inkling 1h run on the development period, to see whether the strongest result in the project holds.

## 9. How to reproduce

```
python -m src.data.onchain                                   # refresh the on-chain snapshot (frozen copy is committed)
# .env: OPENROUTER_API_KEY=...  OPENROUTER_MODEL=anthropic/claude-haiku-5.5
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py probe
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py run --interval 1D --window test
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py run --interval 4h --window test
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py evaluate   # cached answers only, no API calls
# local model: Unsloth Studio with unsloth/Inkling-2-Mini-GGUF loaded on http://127.0.0.1:8888
OPENROUTER_MODEL=studio/unsloth/Inkling-2-Mini-GGUF LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py run --interval 1h --window test
```

Cost of everything in this document: $0.97 on OpenRouter (Haiku 5.5); the free and local models cost nothing.

## 10. Strengthening the final pick (added 2026-11-30)

The final pick stays frozen: prompt `v1`, Inkling-2-Mini, 1h, long/short, the same settings and brief code.
Nothing below changes it or selects anything on the test or forward windows. Code: `src/llm_agent/evidence.py`,
`scripts/llm_final_pick_evidence.py`. Tests: `tests/test_llm_evidence.py`.

### 10.1 Training cutoff of Inkling-2-Mini: not documented

| Window | Dates |
|---|---|
| Development | 2023-01-01 → 2025-06-30 |
| Test | 2025-07-09 → 2026-09-30 |
| Forward | 2026-10-01 → 2026-11-29 16:00 UTC |
| Inkling-2-Mini released | 2026-11-20 (model card) |
| Inkling-2-Mini training cutoff | **not stated by any source we found** |

The model card ([unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)) only says
"Inkling 2 Mini's knowledge is limited to information available as of its training cutoff", without a date. The
developer's [training data documentation](https://thinkingmachines.ai/training-data-documentation/) says data
collection began in 2025 and gives no cutoff. We do not guess one. The only evidence is indirect: in the leakage
probe (§3) the model never named 2026 for any of 16 briefs from 2026. The cutoff is certainly before the release,
so it may fall inside the forward window as well as the test window.

### 10.2 Deflated Sharpe: p = 0.03 does not survive the count of trials

Every strategy run on the test window is a trial: Haiku 1D and 4h, Inkling 1h, and the two hourly runs stopped
early (ERNIE, 951 hours; qwen3:8b, 2,419 hours), each long/short and long-only: **10 trials**
(`final_pick_trials.csv`). Only prompt `v1` was run on the test window; the `v2` brief was only used in the
leakage probe. The one-candle-delay rows are stress tests of the same decisions, not separate trials. Sharpe
ratios are put on the hourly scale. The noise level comes from the 6 full-window trials; the two stopped runs
are counted in N but their Sharpe (+2.5 over 40 days, −11.8 over 100 days) covers a different, much shorter
stretch, so it is not comparable (the same rule as `src/evaluation/deflated_sharpe.py`).

| Statistic | Value |
|---|---|
| Paired bootstrap vs buy-and-hold (§6) | p = 0.03 |
| Probabilistic Sharpe ratio (true Sharpe > 0, no selection) | 0.955 |
| **Deflated Sharpe ratio, 10 trials** | **0.81** |
| DSR if the stopped runs' Sharpe is also used for the noise level | ≈ 0 |
| Trials needed to push the DSR below 0.95 | 2 |

**After deflating for the runs tried, the result is not significant at 95%.** Without any selection it is just
above (PSR 0.955); with even two trials it falls below. The p = 0.03 is a single comparison, not a correction for
having tried several models (`final_pick_deflated_sharpe.json`).

### 10.3 "Isn't it just the trend rule?"

A control that follows the same input the agent reads, the daily SMA200 distance in its brief, long above and
short below, with a band and a minimum hold so it can trade as rarely as the agent. Grid: bands 0–10%, minimum
hold 0–720 hours (42 configurations). Rule, fixed before the run: on the **development period only**, among the
configurations whose number of position changes is within a factor 2 of the agent's rate (13 per 10,752 hours),
the highest Sharpe (`trend_control_tuning.csv`). Development picked **band 0, no minimum hold**: the plain daily
SMA200 rule. No band or hold did better on development; that rule already trades about as rarely as the agent
(26 changes on development, 9 on the test window).

| Test window, 1h | Return | Sharpe | Max drawdown | Position changes | Same position as the agent |
|---|---|---|---|---|---|
| **LLM (Inkling), long/short** | **+82.1%** | **1.52** | −22.4% | 13 | |
| Trend control = daily SMA200 rule, long/short | +41.9% | 1.11 | −25.9% | 9 | 62% of hours |
| 1h SMA200 rule, long/short | −44.8% | −1.03 | −57.8% | 386 | 57% |
| Buy-and-hold | −23.3% | −0.31 | −53.8% | 1 | 71% |

The agent is ahead of the trend control by +0.42 Sharpe, **p = 0.30** (95% interval −1.10 to +1.92):
**the agent does not beat the daily trend rule significantly.** It does differ from it: they hold the same
position in only 62% of the hours, and the agent's extra return comes from a few exits and entries (§6). But on
this window we cannot tell that difference from luck (`trend_control_test_*.csv`).

### 10.4 Forward test (2026-10-01 → 2026-11-29 16:00 UTC, 1,433 hours)

The same frozen agent on the multi-agent forward test's frozen data (docs/13 §10): Binance candles and funding,
Fear & Greed, Hacker News headlines scrubbed by the same brief code (47 headlines, 0.8 a day, against 1.3 a day
on the test window), on-chain data downloaded on 2026-11-29. Its ML models are retrained on the candles before the
window starts, the protocol's rule (§2). Every input of the brief is filled on all 1,433 hours. The model runs
locally (Unsloth Studio, `reasoning_effort="low"`): no paid API.

The rules on the same hours (`trend_control_forward_metrics.csv`):

| Forward, 1h | Return | Sharpe | Max drawdown | Position changes |
|---|---|---|---|---|
| Trend control = daily SMA200 rule, long/short | −1.0% | 0.05 | −17.9% | 2 |
| 1h SMA200 rule, long/short | −4.4% | −0.50 | −16.8% | 41 |
| Buy-and-hold | −28.1% | −4.14 | −35.8% | 1 |

**The agent's own forward run is pending**: it needs Unsloth Studio with the model loaded (about 1,433 calls).
Once it has run, its row and the paired bootstrap against each rule go into `forward_metrics_v1-Inkling-2-Mini-GGUF.csv`
and this section. Two months is short: whatever it shows is evidence, not proof, and the window may still sit
before the model's training cutoff (§10.1).

```
OPENROUTER_MODEL=studio/unsloth/Inkling-2-Mini-GGUF LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py run --interval 1h --window forward
python scripts/llm_final_pick_evidence.py forward    # also: dsr, control (no model calls)
```

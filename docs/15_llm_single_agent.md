# Single LLM Agent: one model decides, with on-chain, sentiment, news and the ML models

Notebook: `notebooks/08_agent_evaluation.ipynb` §5 (final pick: §6). Code: `src/llm_agent/` (inputs, brief, LLM client, simulator, decision loop, leakage probe, evaluation),
`src/data/onchain.py` (free on-chain data). Run: `scripts/run_llm_agent.py`. Tests: `tests/test_llm_agent.py`.
Results: `reports/results/llm_agent/`. Every LLM answer is cached in `data/external/llm_agent_responses*.jsonl`,
so the evaluation can be rerun without calling any model.

## 1. Question

The multi-agent trader (docs/11, docs/13) passes the business criterion only on 4h and 1D and loses to a one-line
trend rule, and rule strategies on the team's ML models fail at retail fees (docs/14 on `feat/rule-strategy`).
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
| Frequency | Daily and 4h (1h started, see §6) |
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

* **The model recognises the period**, and removing the headlines does not change that. The anonymised numbers give
  the era away: MVRV level, stablecoin growth and trend levels each look different from cycle to cycle.
* **It cannot tell what happens next.** It is at or below the base rate on the next 30 days, so it is not replaying
  remembered prices. It is also worst on 2026 (1–2 of 16 correct), most of the test window, which fits a training
  cutoff around then.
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
| LLM, long/short, one-candle delay | +36.1% | 0.95 | −21.4% | 15 |
| **LLM, long-only** | +6.5% | 0.36 | −20.8% | 5 |
| LLM, long-only, one-candle delay | +4.2% | 0.27 | −21.4% | 5 |
| Trend rule long/short (4h SMA200) | +25.3% | 0.69 | −23.9% | 75 |
| Trend rule long-only (4h SMA200) | +3.1% | 0.22 | −30.0% | 75 |
| Multi-agent, 4h (docs/13) | −1.6% | −0.04 | | |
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

* **The single LLM agent passes the criterion in all four runs.** It is the best agent in the project: at 4h it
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

## 6. Other models (1h, incomplete)

Hourly decisions on the full test window take 10,752 calls. Two runs were started and paused. Both resume from
their cache.

| Model | Covered | Behaviour so far (2025-07-09 → 2025-08-14, a rising market) |
|---|---|---|
| ERNIE 5.5 Flash (`baidu/ernie-5.5-flash-preview:free`) | 951 hours | LONG on the first hour, then HOLD: equals buy-and-hold (+11.6%) |
| qwen3:8b (local, Ollama) | 873 hours | 69 trades flipping LONG ↔ FLAT; fees bring it to +3.9% vs +11.6% for buy-and-hold |

Neither has reached the October 2025 → 2026 decline, so neither has shorted yet. The small local model ignores
the fee warning, which is the 1h failure mode seen in docs/14. ERNIE is limited to 1,000 free calls per day
(about 11 days for the full window); resume it with `--max-calls 930`.

A Nemotron 3 Ultra (free) development run was abandoned: its hidden reasoning made each call take 30–55 s (8–9 h
for the daily development period).

## 7. Limitations

* **Leakage.** The model recognises the year about half the time (§3). It shows no knowledge of what happened next,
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
3. Finish the ERNIE and qwen 1h runs to see whether any model can keep the hourly fee cost down.

## 9. How to reproduce

```
python -m src.data.onchain                                   # refresh the on-chain snapshot (frozen copy is committed)
# .env: OPENROUTER_API_KEY=...  OPENROUTER_MODEL=anthropic/claude-haiku-5.5
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py probe
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py run --interval 1D --window test
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py run --interval 4h --window test
LLM_AGENT_PROMPT=v1 python scripts/run_llm_agent.py evaluate   # cached answers only, no API calls
# local model: ollama serve; OPENROUTER_MODEL=ollama/qwen3:8b ... run --interval 1h --window test
```

Cost of everything in this document: $0.97 on OpenRouter (Haiku 5.5); the free and local models cost nothing.

# Likely jury questions, short answers

Each answer gives the short version first and then the evidence, with where to find it. Numbers are those of
`docs/13_agent_evaluation.md`.

## The result

**Why isn't your result statistically significant?**
The test window is 15 months, and the Sharpe gap on 4h is about 0.4. With Bitcoin's volatility, a gap that size
over 15 months is well within what luck produces (bootstrap p = 0.39). Proving a gap that size would take many
years of data. We report "not significant" instead of hiding it. → docs/13 §4–§5.

**So the agent doesn't work?**
It meets the criterion we set before testing, on 4h, under both fill timings. But the result is not significant,
and a simpler rule does as well. What it does show clearly is lower risk: a maximum drawdown of −20% vs −53%,
with a written reason for every trade.

**Why does a simple SMA200 filter do as well as your whole agent?**
Both test periods were falling markets. In a fall, most of the gain comes from one decision: being out of Bitcoin
while it trends down. The SMA200 filter makes exactly that decision. The agent's other analysts add little.
The ablation shows that most of them move the Sharpe by less than ±0.4, with signs that flip between periods.
On 4h the agent beat the filter only in the 2025 range market (Sharpe +0.66 vs −0.40), which is inside the
development period. It lost to the filter in the 2022 bear market, the 2023 bull market and the test window. Across
the six out-of-sample cases (2022 and the test window × 3 candle sizes), the filter has the higher Sharpe in 5. Using the filter as a backbone under
the agent gave no gain either (exploratory, docs/13 §9). → Next step: start from the filter and add an analyst
only when it beats the filter out of sample.

**Why only 4h? Isn't that cherry-picking a candle size?**
We report all three sizes with the same rule, and 1h and 1D fail. The pass is on 4h only, and we say so. The
team for each size was chosen on the development period before the test window was opened. The Deflated Sharpe
corrects for the 51 configurations tried per size, and for 153 across all sizes.

**Two months of forward test is very short.**
Yes. It can only contradict the verdict, not confirm it, and it didn't contradict it. Of 12 tests, only 1
survives a Bonferroni correction. The settings stay frozen so the test can keep running.

## Data leakage and peeking

**How do you know there is no data leakage?**
* **Features** use only data up to the candle's close. **Labels** use only data after it.
* **Splits** are by time and never shuffled, with an embargo at each border. Scaling, feature selection and PCA
  are fitted on training data only.
* The **quant model** is refit for each run on candles strictly before the window (`src/agents/quant.py`, with a
  one-candle embargo).
* **News** for day D is used only from D+1, because a day's headlines are complete only at midnight.
* **Settings and teams** were chosen on 2023-01 → 2025-06 only. The test window was used once, to report.
* The **forward test** was frozen in git (`forward_config.json`) before any forward data was downloaded, and the
  script refuses to run if a setting differs from that record.
* Tests guard the main rules (`tests/`).

**Did you ever change something after seeing test results?**
No choice was made on the test window or on the forward data. Changes made after the test (the next-candle fill
check, the Deflated Sharpe, the forward test) only add stricter evidence. None of them changes a selection.

## The model

**54% accuracy is barely better than a coin flip. Why does it matter?**
Over thousands of hours, 54% is statistically real: it beats all three simple rules in 4 of 4 walk-forward windows.
But it is too small to pay 0.1% fees on every hourly trade. That's why the 1h agent fails the business criterion
on fees (about 260 trades in the test window).

**Why not deep learning (LSTM, transformers)?**
With about 2,800 daily rows and a signal this weak, a bigger model mostly learns noise. Among our 9 models the
top two, a stacking ensemble and a single LightGBM, scored the same, so we kept the simpler one. Model size was
not the bottleneck; information was.

## The LLM and the news

**Why use an LLM at all if the news doesn't predict anything?**
We did not know that before we tested it, and testing it was a research question in its own right. The LLM was the
strongest affordable way to read headlines, and the word list was the control. The answer was negative for both,
which is a finding in itself. The LLM never makes trading decisions: it only scores one day's headlines offline,
the score is cached, and the team that uses LLM scores was never selected.

**Why not let an LLM make the decisions, like TradingAgents?**
An LLM decision cannot be reproduced exactly (sampling, model updates), costs API calls on every candle, and
cannot be backtested over tens of thousands of candles at a reasonable cost. Rules give the same decision for the same data and
can be explained line by line. We kept TradingAgents' structure and replaced each prompt with a rule.

**Maybe the news source is the problem?**
Possibly. Hacker News is free but tech-leaning, and it covers 80% of days. The study shows that this source
doesn't predict the next day. It does not show that no news source can. Better sources are listed as future work.

## Practical

**Can it trade real money?**
No, and it is not meant to. It is paper trading only and never sends an order. The result does not justify real
money.

**Is it reproducible?**
`make agent` reruns the evaluation, `make forward` reruns the forward test, and the snapshot is frozen. The test
suite and ruff pass, and the dashboard runs offline in Replay mode.

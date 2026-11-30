---
title: BTC Multi-Agent Trader
emoji: 📈
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Rule-based multi-agent Bitcoin trader, replay mode
---

# Predicting Bitcoin's next move: the multi-agent trader

The admin dashboard of a data-science project
([source code](https://github.com/Gaston202/BitcoinPricePrediction)). A team of rule-based agents
(analysts, a bull/bear debate, a trader, a risk team and a portfolio manager) manages a **paper** wallet of
$1,000 on Bitcoin candles.

* **Replay mode, no account, no API key:** the agents trade stored Binance candles, including the two months
  of the forward test (2026-10-01 → 2026-11-29). Nothing is downloaded and no order is ever sent.
* **Overview tab:** the official verdict. On unseen data the agent beats buy-and-hold's Sharpe ratio on
  4-hour candles only, the difference is **not statistically significant**, and a 200-candle moving-average
  filter does as well. Its clear benefit is a smaller worst loss (−20% vs −53%).
* **This is a shared demo:** everyone who opens this Space sees the same trading session, so a new **Start**
  replaces the one running. Live mode needs Binance, which may not answer from this server.

Not investment advice.

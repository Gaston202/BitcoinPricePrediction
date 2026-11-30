# Live demo script (3 minutes)

Shows the jury four things on the dashboard: the final pick (the single LLM agent) and its verdict, the earlier
multi-agent trader it beat, how fresh the inputs are, and the multi-agent team explaining one decision. The demo uses **Replay** mode, which runs on stored candles. It
works without internet, so there is no plan B to switch to halfway through.

## Before the session (10 minutes earlier)

```bash
make seed                              # once, on a fresh clone: adds the Oct–Nov 2026 data offline
python -m dashboard --no-sync          # stored data only: nothing can change during the demo
```

* Open `http://127.0.0.1:8000/?size=large` (projector size). In a bright room, open
  `http://127.0.0.1:8000/?size=large&theme=light` instead.
* Check that the header shows the data date and that **Overview** shows the final pick at the top and, below it,
  the three verdict cards. If it shows
  "loading", wait: the replays take about 20 s on the first start.
* Open a second browser tab on `http://127.0.0.1:8000/?size=large#trading` and leave it ready.
* Close everything else on the screen and turn off notifications.

## The script

| Time | Screen | Say |
|---|---|---|
| 0:00 | **Overview**, top: the final pick | "This is our admin dashboard. Every number on it is read from the result files behind the report; nothing is recomputed live. Our final pick is a single LLM agent, Inkling-2-Mini on a local GPU, deciding every hour from trend, on-chain, sentiment, news and our ML models." |
| 0:15 | Its headline, numbers and wallet chart | "The rule: beat buy-and-hold's Sharpe ratio after fees, also when every trade fills one candle late. It does: Sharpe **1.52 against −0.31**, +82% against −23%, with only 13 position changes, and p = 0.03, the only significant result in the project. The honest limits: one prompt, one falling-market window, and the model recognises the era, although it could not tell what happened next." |
| 0:45 | Scroll to the multi-agent verdict cards and charts | "Before it, we built a multi-agent trader of rules. It passes on **4-hour candles only**, not significantly, and a one-line SMA200 rule does as well. That is why we went further." |
| 1:00 | Click the status pill in the header | "Each input shows its age. News is marked stale here, so the news analyst **abstains** instead of guessing." |
| 1:15 | Second tab: **Multi-agent trading** | Mode **Replay**, Candle **4h**, Period **New data since the snapshot**, Press **▶ Start** (speed 20 is the default, under More settings). "The agents now trade the two forward-test months, candle by candle, on a $1,000 paper wallet." |
| 1:45 | Price chart with buy/sell marks | "Each mark is a trade, and the wallet line is compared with buy-and-hold below." |
| 2:00 | Open one decision in the Decisions list | "Here is one full decision: seven analysts' scores, the bull and bear debate, the trader's target, the risk team's cut and the portfolio manager's limits. Every step is a rule, so the same data always gives the same decision, and you can read why it traded." |
| 2:40 | Back to **Overview**, top | "To sum up: the ML models alone could not beat fees, the multi-agent trader passed narrowly, and a single LLM agent, mostly following the daily trend but trading rarely and judging its exits, beat buy-and-hold clearly on the hourly test. The next exam is live paper trading, after the model's training data." |
| 3:00 | End | |

## If something goes wrong

| Problem | What to do |
|---|---|
| The page does not open | The server is not running: run `python -m dashboard --no-sync` again. If the port is taken, run `python -m dashboard --no-sync --port 8080` |
| Overview shows an error box | Press **Retry**. If it keeps failing, show the same tables in the report (Phase 10) or on slides 19–20 |
| Replay is slow on the projector laptop | Use a speed of 50, or switch to **1D** candles (59 candles, done in seconds) |
| "Binance unreachable" in the header | Expected with `--no-sync`. Say: "the dashboard keeps running on stored data; only Live mode needs the network" |
| Someone asks for **Live** mode | Only on the laptop (on the Render URL the Live button is disabled), with working Wi-Fi: Mode **Live**, Candle **1m**. Say that it is paper trading only and that no order is ever sent |
| Nothing works | Use the slides: they show the same pipeline, verdict and forward test |
| Someone asks to run the LLM agent live | It needs Inkling-2-Mini on a local GPU (Unsloth Studio); the dashboard shows its cached decisions. Making new ones: `docs/15` §9 |

# Live demo script (3 minutes)

Shows the jury the final pick (the single LLM agent): its verdict, then its real hourly decisions replayed with the
reason for each position change. Then, briefly, the earlier multi-agent trader it beat. The demo uses **Replay** mode, which runs on stored candles. It
works without internet, so there is no plan B to switch to halfway through.

## Before the session (10 minutes earlier)

```bash
make seed                              # once, on a fresh clone: adds the Oct–Nov 2026 data offline
python -m dashboard --no-sync          # stored data only: nothing can change during the demo
```

* Open `http://127.0.0.1:8000/?size=large` (projector size). In a bright room, open
  `http://127.0.0.1:8000/?size=large&theme=light` instead.
* Check that the header shows the data date and that **Overview** shows the final pick with its replay at the
  end state (13 of 13 position changes). Set the replay's speed to **1 month / second**.
* Check that **Multi-agent trading** shows the three verdict cards. If it says "Replaying…", wait: the multi-agent
  replays take about 20 s on the first start.
* Close everything else on the screen and turn off notifications.

## The script

| Time | Screen | Say |
|---|---|---|
| 0:00 | **Overview**: the final pick | "This is our admin dashboard. Every number on it is read from the result files behind the report; nothing is recomputed live. Our final pick is a single LLM agent, Inkling-2-Mini on a local GPU, deciding every hour from trend, on-chain, sentiment, news and our ML models." |
| 0:15 | Its headline and numbers | "The rule: beat buy-and-hold's Sharpe ratio after fees, also when every trade fills one candle late. It does: Sharpe **1.52 against −0.31**, +82% against −23%, worst loss −22% against −54%, and p = 0.03 against buy-and-hold. Honestly: deflated for the ten strategies we tried it is not significant, and it does not clearly beat the daily trend rule." |
| 0:35 | Replay: press **▶ Replay from the start** | "Here are its real decisions, hour by hour, from the cached answers: no model runs here. The blue wallet is the agent, the orange one buy-and-hold." |
| 0:50 | The marks on the price chart and the list on the right, as they appear | "Each mark is a position change, 13 in 10,752 hours, and on the right is the reason the model wrote at that moment. Its first short, in November: price below both 200-candle averages, whale selling, Fear and Greed at 23." |
| 1:20 | When the replay ends (or **Jump to end**) | "It ends at $1,821 against $767. The honest limits: one prompt, one falling-market window, and the model recognises the era, although it could not tell what happened next." |
| 1:45 | **Multi-agent trading** tab: verdict cards | "Before it, we built a multi-agent trader of rules: seven analysts, a debate, a trader and a risk team. It passes on **4-hour candles only**, not significantly, and a one-line SMA200 rule does as well. That is why we went further." |
| 2:10 | Same tab: open one decision in **Trade it yourself** (Replay, 4h, press **▶ Start**) | "Each of its decisions shows every step, analyst scores to risk limits, all rules." |
| 2:35 | Back to **Overview** | "To sum up: the ML models alone could not beat fees, the multi-agent trader passed narrowly, and a single LLM agent, mostly following the daily trend but trading rarely and judging its exits, beat buy-and-hold clearly on the hourly test. The next exam is live paper trading, after the model's training data." |
| 3:00 | End | |

## If something goes wrong

| Problem | What to do |
|---|---|
| The page does not open | The server is not running: run `python -m dashboard --no-sync` again. If the port is taken, run `python -m dashboard --no-sync --port 8080` |
| Overview shows an error box | Press **Retry**. If it keeps failing, show the same numbers in docs/15 §5–6 |
| The final-pick replay is slow on the projector laptop | Press **Jump to end**: the whole result and all 13 reasons show at once |
| The multi-agent replay is slow | Use a speed of 50, or switch to **1D** candles (59 candles, done in seconds) |
| "Binance unreachable" in the header | Expected with `--no-sync`. Say: "the dashboard keeps running on stored data; only Live mode needs the network" |
| Someone asks for **Live** mode | Only on the laptop (on the Render URL the Live button is disabled), with working Wi-Fi: Mode **Live**, Candle **1m**. Say that it is paper trading only and that no order is ever sent |
| Nothing works | Use the slides: they show the same pipeline, verdict and forward test |
| Someone asks to run the LLM agent live | It needs Inkling-2-Mini on a local GPU (Unsloth Studio); the dashboard shows its cached decisions. Making new ones: `docs/15` §9 |

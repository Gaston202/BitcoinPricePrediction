"""Fill the staged deck (v3 + six duplicated layout slides) with the final-project content.

v3 is never modified. Text is replaced run by run so v3's fonts and colours stay; figures come from
reports/figures/ and are fitted into the template's picture boxes; every slide gets speaker notes.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Emu

# python tools/report/build_slides.py tools/report/inputs/slides_v3_staged.pptx OUT.pptx
STAGED, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIG = Path(__file__).resolve().parents[2] / "reports" / "figures"
prs = Presentation(str(STAGED))
S = prs.slides


def shape(slide, sid):
    return next(s for s in slide.shapes if s.shape_id == sid)


def put(slide, sid, *paras):
    """Each argument is one paragraph: a string, or a tuple of run texts (keeps each run's style)."""
    tf = shape(slide, sid).text_frame
    for p, new in zip(tf.paragraphs, paras, strict=True):
        texts = (new,) if isinstance(new, str) else new
        runs = p.runs
        for r, t in zip(runs, texts, strict=False):  # a paragraph may have more runs than texts: extras go
            r.text = t
        for r in runs[len(texts) :]:
            r._r.getparent().remove(r._r)


def picture(slide, sid, file, box=None):
    """Replace a template picture with a figure, fitted and centred in the same box."""
    old = shape(slide, sid)
    x, y, w, h = box or (old.left, old.top, old.width, old.height)
    iw, ih = Image.open(FIG / file).size
    scale = min(w / iw, h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    pic = slide.shapes.add_picture(str(FIG / file), Emu(x + (w - nw) // 2), Emu(y + (h - nh) // 2), Emu(nw), Emu(nh))
    pic.name = old.name
    old._element.addprevious(pic._element)
    old._element.getparent().remove(old._element)


def notes(slide, text):
    """v3's notes master has no body placeholder, so new notes slides get one cloned from slide 1's notes."""
    ns = slide.notes_slide
    if ns.notes_text_frame is None:
        body = S[0].notes_slide.notes_placeholder._element
        ns.shapes._spTree.append(copy.deepcopy(body))
    ns.notes_text_frame.text = text


# 1 ─ title
s = S[0]
put(s, 2, "DATA SCIENCE · FINAL PROJECT")
put(s, 4, "Bitcoin as our example: model, AI agent, honest evaluation")
notes(
    s,
    "Our project predicts cryptocurrency price movements, with Bitcoin as the example, and uses the predictions "
    "in an AI agent that manages a simulated 1,000 dollar wallet. In the midterm we prepared the data; today we "
    "present the full project: the prediction model, the multi-agent trader, a study of news, and an honest test "
    "of whether the agent beats simply holding Bitcoin.",
)

# 2 ─ three layers
s = S[1]
put(s, 2, "Three layers — all built and evaluated")
put(s, 7, "A calibrated LightGBM predicts the next hour's direction.")
put(s, 13, "Seven analysts, a debate, a trader and a risk team decide how much Bitcoin to hold.")
put(s, 19, "Tests the agent on unseen data and on new data, with fees, against buy-and-hold.")
put(
    s,
    23,
    "Goal: predict cryptocurrency prices. Example asset: Bitcoin (BTCUSDT on Binance).",
    "Midterm: the data. Final: the model, the agent, a news study and the business evaluation.",
)
notes(
    s,
    "The project has three layers. A model predicts the next move. An AI agent combines that prediction with "
    "market indicators and news to decide how much Bitcoin to hold. A backtest measures the result on data the "
    "agent never saw, after fees. The midterm covered the data; this presentation covers all three layers.",
)

# 3 ─ problem
s = S[2]
put(
    s,
    17,
    "Can past prices, market indicators and news predict Bitcoin's next move well enough for an AI agent "
    "to beat simply holding Bitcoin?",
)
put(s, 18, "Beat = a higher Sharpe ratio than buy-and-hold on unseen data, after 0.1% fees per trade.")
notes(
    s,
    "Why Bitcoin: it is the biggest cryptocurrency, it trades all the time, and it has nine years of hourly data. "
    "Our question has two parts: is the next move predictable at all, and is it predictable enough for an agent "
    "to beat holding Bitcoin, measured by the Sharpe ratio after fees.",
)

# 4 ─ research questions (unchanged slide, refreshed notes)
notes(
    S[3],
    "These four questions guided the midterm data work; each was answered with a number or a statistical "
    "test. We come back to them, plus the business question, at the end.",
)

# 5 ─ success criteria
s = S[4]
put(s, 2, "Midterm success criteria: all four met")
put(
    s,
    34,
    (
        "FINAL — BUSINESS CRITERION   ",
        "Met on 4-hour candles only, under both fill timings. Not "
        "statistically significant, and a 200-candle moving-average filter does as well.",
    ),
)
notes(
    s,
    "The four midterm criteria on the data are all met. The business criterion, at the bottom, is the one for "
    "the full project: the agent must beat buy-and-hold's Sharpe ratio after fees on unseen data. It is met on "
    "4-hour candles only, and we will show why that result is not convincing.",
)

# 13 ─ midterm target
s = S[12]
put(s, 2, "Midterm target choice: 1 day, θ = 1%")
put(
    s,
    10,
    (
        "Revised later: ",
        "no 1-day, 3-class model beat the simple rules, so the final model predicts the "
        "1-hour direction (next slides).",
    ),
)
notes(
    s,
    "In the midterm we chose to predict one day ahead with three classes, because at one day the typical move is "
    "seven times the fee. In modeling, no daily model beat the simple rules, so we moved to a binary 1-hour "
    "target, where the model does have a small edge.",
)

# 16 ─ model (stat layout)
s = S[15]
put(s, 2, "The 1-hour model beats every simple rule — by a little")
put(s, 4, "54.1%")
put(s, 5, "accuracy on all hours: better than majority, persistence and reversal in 4 of 4 windows")
put(s, 7, "60.8%")
put(s, 8, "accuracy on the 5% of hours where the model is most confident")
picture(s, 9, "06_model_vs_baselines_1h.png")
put(s, 10, "Macro-F1 of the 1h model and the three simple rules in each walk-forward window")
notes(
    s,
    "We iterated five times. The final model is a LightGBM on ten short-term features, calibrated so a "
    "predicted 55 percent is right about 55 percent of the time. It beats the three simple rules in all four "
    "test windows. The strongest rule was reversal: Bitcoin's hourly moves are slightly negatively correlated. "
    "The edge is small, 54 percent, and 61 percent on the most confident hours. At one day there is no edge.",
)

# 17 ─ agent pipeline (picture + four rows)
s = S[16]
put(s, 2, "The AI agent: a team of explicit rules")
picture(s, 3, "10_agent_pipeline.png")
put(s, 4, "One candle through the pipeline: analysts → debate → trader → risk team → wallet")
put(s, 6, "Seven analysts score the market from −1 to +1")
put(s, 8, "Bull and bear researchers debate; a manager rates Buy … Sell")
put(s, 10, "Risk team and hard limits: 25% drawdown kill switch, minimum trade size")
put(s, 12, "Same data, same decision: no LLM at decision time")
notes(
    s,
    "The agent copies the organisation of TradingAgents: analysts, bull and bear researchers, a trader, a risk "
    "team and a portfolio manager. Unlike TradingAgents, each role is an explicit Python rule, so a decision is "
    "reproducible, explainable line by line, and free to backtest. The analyst team for each candle size was "
    "chosen on the development period only; the test window was never used for a choice.",
)

# 18 ─ news (stat layout)
s = S[17]
put(s, 2, "News describes the price — it doesn't predict it")
put(s, 4, "ρ = −0.01")
put(s, 5, "link between a day's news score and the next day's return: none")
put(s, 7, "p < 0.0001")
put(s, 8, "the reverse holds: yesterday's return predicts today's headlines (Granger)")
picture(s, 9, "09_event_study.png")
put(s, 10, "Average 5-day return after the most bullish and most bearish news days (95% intervals)")
notes(
    s,
    "We collected 3,642 Bitcoin headlines from Hacker News and scored each day with an open-weights LLM and with "
    "a simple word list. Neither score predicts the next day's return or volatility. News follows the price. "
    "After the most bullish news days, Bitcoin does what it does on an average day. The team that reads "
    "LLM-scored news ranked last, so it was never selected.",
)

# 19 ─ verdict (outlier layout)
s = S[18]
put(s, 2, "Verdict: the agent passes on 4-hour candles only")
picture(s, 3, "10_verdict_fills.png")
put(s, 4, "Test-window Sharpe ratio (2025-07 → 2026-09), with trades filled at the close or one candle later")
tbl = shape(s, 8).table
last = tbl._tbl.tr_lst[-1]
last.getparent().remove(last)
rows = [
    ("Candles", "Agent / B&H", "Verdict"),
    ("1 hour", "−1.17 / −0.31", "FAIL: fees"),
    ("4 hours", "−0.05 / −0.32", "PASS, p = 0.39"),
    ("1 day", "+0.18 / −0.34", "FAIL: next-candle fill"),
]
for r, values in enumerate(rows):
    for c, v in enumerate(values):
        cell = tbl.cell(r, c)
        runs = cell.text_frame.paragraphs[0].runs
        runs[0].text = v
        for extra in runs[1:]:
            extra._r.getparent().remove(extra._r)
put(s, 7, "4-HOUR MAX DRAWDOWN")
put(s, 5, "−20% vs −53%")
put(s, 9, "the agent's clear benefit is risk: it lost far less than buy-and-hold at its worst point")
put(s, 11, "HONEST READING")
put(
    s,
    12,
    "No difference is significant, and a 200-candle moving-average filter has a higher Sharpe in 5 of 6 "
    "cases. The agent mostly wins by staying out of a falling market.",
)
notes(
    s,
    "On the unseen test window Bitcoin fell about 25 percent. To pass, the agent must beat buy-and-hold even if "
    "every trade fills one candle late. It passes on 4-hour candles only. One hour fails because of fees; one day "
    "only passes with perfect fills. None of the differences is statistically significant, and the simple "
    "moving-average filter does as well or better. The real benefit is risk: a 20 percent worst loss instead of "
    "53.",
)

# 20 ─ forward test (hypothesis layout)
s = S[19]
put(s, 2, "Forward test: frozen settings on data nobody had seen")
put(s, 4, "Test design")
put(
    s,
    5,
    ("Frozen: ", "settings and code committed in git first"),
    ("New data: ", "2026-10-01 → 2026-11-29, after the snapshot"),
    ("Rule: ", "nothing re-tuned, whatever the result"),
)
put(s, 6, "Why a forward test?")
put(s, 7, "Every earlier result used data that existed when the settings were chosen.")
put(s, 8, "−3.6% vs −28.5%")
put(s, 9, "4h agent vs buy-and-hold")
put(s, 10, "1 of 12")
put(s, 11, "tests survive correction")
put(s, 12, "0.0%")
put(s, 13, "cash beat every strategy")
picture(s, 14, "10_forward_test.png", tuple(Emu(int(v * 914400)) for v in (6.35, 2.65, 6.35, 2.85)))
put(s, 15, "→ Consistent with the verdict, too short to confirm it: Bitcoin fell again, so holding less won.")
notes(
    s,
    "To check the verdict on genuinely new data, we froze the settings and the code in git, then downloaded the "
    "two months after the snapshot. Bitcoin fell almost 30 percent. The agent lost far less than buy-and-hold and "
    "than the moving-average filter on every candle size, but holding cash beat everything, and only one of "
    "twelve tests survives a correction for multiple testing. It agrees with the verdict without proving it.",
)

# 21 ─ multiple testing (stat layout)
s = S[20]
put(s, 2, "More than luck? Only on the development period")
put(s, 4, "0.98")
put(s, 5, "Deflated Sharpe of the 4h agent on the development period, after 51 tries: likely real there")
put(s, 7, "0.48")
put(s, 8, "Probabilistic Sharpe on the test window: no evidence of a positive Sharpe")
picture(s, 9, "08_test_equity.png")
put(s, 10, "Wallet value on the test window: the agent, buy-and-hold and simple baselines")
notes(
    s,
    "Each selected team is the best of 51 configurations, and the best of many noisy results looks good by luck "
    "alone. The Deflated Sharpe Ratio corrects for that. On the development period the 4-hour agent survives the "
    "correction, at 0.98. On the test window, the probability that its true Sharpe is positive is only 0.48: the "
    "pass is a smaller loss than buy-and-hold, not a profit.",
)

# 22 ─ what we learned
s = S[21]
put(s, 6, "Direction: a small edge at 1 hour, none at 1 day")
put(s, 7, "54% accuracy, beyond the reversal effect")
put(s, 20, "B")
put(s, 21, "The agent passes on 4h, but not significantly")
put(s, 22, "An SMA200 filter does as well; drawdown −20% vs −53%")
put(
    s,
    23,
    (
        "Honest answer: ",
        "a little predictability and a better risk profile, but no proven edge — and free "
        "news headlines do not predict the next day.",
    ),
)
notes(
    s,
    "Back to our questions. Direction is predictable a little at one hour, not at one day. Extreme days are "
    "common but real. Busy days are followed by bigger moves, not by a direction. And for the business question: "
    "the agent meets the criterion on 4-hour candles, but not significantly, and a one-line trend filter does as "
    "well. We report that as it is.",
)

# 23 ─ limitations
s = S[22]
put(s, 7, "We studied only Bitcoin, on Binance.")
put(s, 11, "One news source")
put(s, 12, "Free Hacker News headlines only; no on-chain data.")
put(s, 16, "Small samples")
put(s, 17, "Team rankings on the development period did not carry over to the test.")
put(s, 21, "Falling markets only")
put(s, 22, "Test window and forward test both fell: holding less wins there by construction.")
notes(
    s,
    "Our main limits: one coin on one exchange, one free news source, small samples, and test periods that were "
    "both falling markets, where any strategy that holds less Bitcoin wins. The backtest also has no shorting or "
    "leverage and fixed fees.",
)

# 24 ─ next steps
s = S[23]
put(s, 2, "Next steps")
put(s, 6, "1 · Forward test")
put(s, 7, "Keep running the frozen agent, ideally through a rising market")
put(s, 10, "2 · Better news")
put(s, 11, "More sources, intraday timing and on-chain data")
put(s, 14, "3 · Simpler agents")
put(s, 15, "Start from the trend filter; add analysts only if they beat it out of sample")
put(s, 18, "4 · Walk-forward")
put(s, 19, "Re-tune over several out-of-sample years, with fewer tuned choices")
put(s, 24, "Ready to continue: code, tests, the dashboard (replay mode, works offline), report and deck.")
notes(
    s,
    "Next: keep the forward test running with the same frozen settings, ideally through a rising market, which "
    "would be a harder exam. Add better news sources. Start the agent from the trend filter and add analysts only "
    "when they beat it out of sample. And check whether the findings hold for other coins.",
)

# 25 ─ thank you
s = S[24]
put(s, 3, "A small edge at 1 hour and a much smaller worst loss — but no proven way to beat holding Bitcoin.")
notes(s, "Thank you. We are happy to take questions, and we can show the dashboard live or in replay mode.")

prs.save(str(OUT))
print("saved", OUT, "slides", len(prs.slides))

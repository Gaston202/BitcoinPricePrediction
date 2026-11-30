"""Build Crypto_Prediction_Final_Report_v6.docx from the v5 midterm report (v5 is never modified).

Phases 1-5 of v5 (the midterm data work) are kept as they are. The cover, abstract and scope line are updated,
the old "Phase 6 - Conclusions" is replaced by Phases 6-11, and the contents field is rebuilt. New paragraphs,
lists, tables and captions are clones of v5's own, so the style is v5's. Figures come from reports/figures/.
"""

from __future__ import annotations

import copy
import re
import sys
from pathlib import Path

import docx
from docx.shared import Emu

# python tools/report/build_report.py MIDTERM_REPORT_V5.docx OUT.docx [--force]
SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FIG = Path(__file__).resolve().parents[2] / "reports" / "figures"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
TEXT_WIDTH_DXA = 9026
IMG_WIDTH = Emu(5715000)

if OUT.exists() and "--force" not in sys.argv:
    sys.exit(f"{OUT} exists; pass --force to rebuild it")

doc = docx.Document(str(SRC))
P = doc.paragraphs
T = {  # template elements, cloned for every new block
    "h1": P[154]._p,
    "h2": P[155]._p,
    "body": P[158]._p,
    "bullet": P[160]._p,
    "caption": P[157]._p,
    "image": P[47]._p,
    "fig_caption": P[48]._p,
    "table": doc.tables[-2]._tbl,
}
T = {k: copy.deepcopy(v) for k, v in T.items()}
ANCHOR = P[171]._p  # "Team Contributions": new content goes before it


# --------------------------------------------------------------------------- text runs with **bold**
def set_runs(p_el, text: str, base_rpr=None) -> None:
    """Replace the paragraph's runs with `text`, where **...** is bold."""
    for child in list(p_el):
        if child.tag in (W + "r", W + "hyperlink"):
            p_el.remove(child)
    for k, part in enumerate(re.split(r"\*\*", text)):
        if not part:
            continue
        r = p_el.makeelement(W + "r", {})
        rpr = copy.deepcopy(base_rpr) if base_rpr is not None else r.makeelement(W + "rPr", {})
        for tag in ("b", "bCs"):
            for old in rpr.findall(W + tag):
                rpr.remove(old)
        if k % 2:
            rpr.insert(0, rpr.makeelement(W + "bCs", {}))
            rpr.insert(0, rpr.makeelement(W + "b", {}))
        if len(rpr):
            r.append(rpr)
        t = r.makeelement(W + "t", {"{http://www.w3.org/XML/1998/namespace}space": "preserve"})
        t.text = part
        r.append(t)
        bm_end = p_el.find(W + "bookmarkEnd")
        if bm_end is not None:
            bm_end.addprevious(r)
        else:
            p_el.append(r)


def insert(el) -> None:
    ANCHOR.addprevious(el)


_toc_id = [100]


def heading(text: str, level: int = 1) -> None:
    el = copy.deepcopy(T["h1" if level == 1 else "h2"])
    _toc_id[0] += 1
    el.find(W + "bookmarkStart").set(W + "name", f"_Toc{_toc_id[0]}")
    el.find(W + "bookmarkStart").set(W + "id", str(_toc_id[0]))
    el.find(W + "bookmarkEnd").set(W + "id", str(_toc_id[0]))
    set_runs(el, text)
    insert(el)


def para(text: str) -> None:
    el = copy.deepcopy(T["body"])
    set_runs(el, text)
    insert(el)


def bullets(items: list[str]) -> None:
    for item in items:
        el = copy.deepcopy(T["bullet"])
        set_runs(el, item)
        insert(el)


_counters = {"Table": 16, "Figure": 11}


def caption(kind: str, text: str, template: str) -> None:
    _counters[kind] += 1
    el = copy.deepcopy(T[template])
    runs = el.findall(W + "r")
    label_rpr = runs[0].find(W + "rPr")
    text_rpr = runs[-1].find(W + "rPr")
    for r in runs:
        el.remove(r)
    set_runs(el, f"**{kind} {_counters[kind]}. **", label_rpr)
    tail = el.makeelement(W + "r", {})
    if text_rpr is not None:
        tail.append(copy.deepcopy(text_rpr))
    t = tail.makeelement(W + "t", {"{http://www.w3.org/XML/1998/namespace}space": "preserve"})
    t.text = text
    tail.append(t)
    el.append(tail)
    insert(el)


def table(header: list[str], rows: list[list[str]], widths: list[int] | None = None, title: str = "") -> None:
    tpl = T["table"]
    tbl = copy.deepcopy(tpl)
    for tr in tbl.findall(W + "tr"):
        tbl.remove(tr)
    head_tr, body_tr = (copy.deepcopy(tr) for tr in tpl.findall(W + "tr")[:2])
    n = len(header)
    widths = widths or [TEXT_WIDTH_DXA // n] * n
    widths[-1] += TEXT_WIDTH_DXA - sum(widths)
    grid = tbl.find(W + "tblGrid")
    for gc in list(grid):
        grid.remove(gc)
    for w in widths:
        grid.append(grid.makeelement(W + "gridCol", {W + "w": str(w)}))

    def make_row(tr_tpl, cells: list[str]):
        tr = copy.deepcopy(tr_tpl)
        tc_tpl = tr.findall(W + "tc")[0]
        for tc in tr.findall(W + "tc"):
            tr.remove(tc)
        for text, w in zip(cells, widths, strict=True):
            tc = copy.deepcopy(tc_tpl)
            tc.find(W + "tcPr").find(W + "tcW").set(W + "w", str(w))
            p = tc.find(W + "p")
            for extra in tc.findall(W + "p")[1:]:
                tc.remove(extra)
            run = p.find(W + "r")
            set_runs(p, text, run.find(W + "rPr") if run is not None else None)
            tr.append(tc)
        return tr

    tbl.append(make_row(head_tr, header))
    for row in rows:
        tbl.append(make_row(body_tr, row))
    insert(tbl)
    caption("Table", title, "caption")


def figure(file: str, text: str) -> None:
    holder = doc.add_paragraph()
    holder.add_run().add_picture(str(FIG / file), width=IMG_WIDTH)
    el = holder._p
    el.getparent().remove(el)
    new_ppr = copy.deepcopy(T["image"].find(W + "pPr"))
    old_ppr = el.find(W + "pPr")
    if old_ppr is not None:
        el.remove(old_ppr)
    el.insert(0, new_ppr)
    insert(el)
    caption("Figure", text, "fig_caption")


# --------------------------------------------------------------------------- 1. cover, abstract, scope
def replace_text(idx: int, text: str) -> None:
    p = P[idx]._p
    first = p.find(W + "r")
    set_runs(p, text, first.find(W + "rPr") if first is not None else None)


replace_text(4, "Final Project — CRISP-DM: Business Understanding through Evaluation")
replace_text(
    15,
    "This project predicts cryptocurrency price movements, with **Bitcoin** as the case study, and uses the "
    "predictions in an AI agent that manages a simulated $1,000 portfolio. The midterm prepared about 80,000 hourly "
    "Bitcoin prices (2017–2026). The final project adds the prediction model, a multi-agent trader, a study of news "
    "sentiment, and an honest evaluation of the agent against buy-and-hold and simpler rules.",
)
replace_text(
    16,
    "**Model:** a calibrated LightGBM predicts the direction of the next hour slightly better than every simple "
    "baseline (about 54% accuracy, 61% on its most confident 5%). Price alone gives no daily direction edge, and "
    "free daily news headlines do not predict the next day either.",
)
replace_text(
    17,
    "**Agent:** a rule-based team of analysts, researchers, a trader, a risk team and a portfolio manager beats "
    "buy-and-hold's Sharpe ratio on the unseen test window with 4-hour candles (−0.05 vs −0.32), also when every "
    "trade fills one candle later. The difference is not statistically significant, and a one-line 200-candle "
    "moving-average filter does as well. The agent's clear benefit is risk: a maximum loss of about 20% instead of "
    "53%. A two-month forward test on new data agrees.",
)
replace_text(
    25,
    "Phases 1–5 (the midterm) prepare the data. Phases 6–7 build and evaluate the prediction model, Phases 8–10 "
    "build the agent and evaluate it against the business criterion, and Phase 11 concludes.",
)

# --------------------------------------------------------------------------- 2. drop the old Phase 6
body = doc.element.body
start, end = P[154]._p, P[171]._p
el = start
while el is not end:
    nxt = el.getnext()
    body.remove(el)
    el = nxt

# --------------------------------------------------------------------------- 3. new content
heading("Phase 6 — Modeling")
heading("6.1 From the midterm plan to the final model", 2)
para(
    "The midterm planned a 1-day, 3-class model (down / flat / up with a 1% threshold). It did not work: no model "
    'beat the simple rule "tomorrow does what today did" (persistence). We iterated five times, each time on '
    "walk-forward windows so that every result is out of sample."
)
table(
    ["Iteration", "Setup", "Outcome"],
    [
        [
            "1 · midterm",
            "1 day, 3 classes, logistic regression / random forest / boosting, one split",
            'No model beat persistence; it predicted "flat" on 89% of days',
        ],
        [
            "2 · midterm",
            "Calibrated decision rule, 4 walk-forward windows",
            "Random forest beat persistence in 1 of 4 windows",
        ],
        ["3", "1 day, 9 models tuned with Optuna, 12 features", 'LightGBM beat persistence 4/4, but not "always flat"'],
        [
            "4",
            "1h / 4h / 1D × 3 targets, 23 short-term features, per-window selection, calibration, reversal baseline",
            "**1h binary model beats every baseline in 4/4 windows**; still no daily edge",
        ],
        [
            "5",
            "Next-candle high / low as price levels; 5-day return",
            "High / low predictable (HAR beats its baselines); 5-day return not",
        ],
    ],
    [1500, 3900, 3626],
    "The five modeling iterations.",
)
heading("6.2 Baselines and the reversal effect", 2)
para(
    "Every model is compared with three rules that need no learning: the most frequent class, persistence, and "
    '**reversal** ("the next candle goes the other way"). Reversal turned out to be the strongest: Bitcoin\'s '
    "hourly and 4-hour returns are slightly negatively correlated, so betting against the last candle already "
    "ranks up- and down-moves better than chance (sign-AUC 0.53–0.54). Most of the models' apparent skill over "
    "persistence is this effect; the model's own edge beyond reversal is about **1–1.5 macro-F1 points at 1h**."
)
heading("6.3 The final model", 2)
para(
    "**1h · binary (up / down) · LightGBM · Platt-calibrated**, with 10 features: rsi_14, rsi_3, mom7_x_volratio, "
    "stoch_d, body_ratio, obv_slope, taker_buy_ratio, close_location, vol_ratio and streak. It was preferred to a "
    "stacking ensemble with the same score because it is one model instead of five. It is saved with its settings "
    "in selected_model.json and is used by the agent's quant analyst."
)
figure(
    "06_model_vs_baselines_1h.png",
    "1h model compared with the majority, persistence and reversal baselines in each walk-forward window.",
)

heading("Phase 7 — Evaluation of the Model")
heading("7.1 Results by horizon", 2)
table(
    ["Horizon", "Best model", "Windows beating all baselines", "Significant vs reversal", "Mean sign-AUC"],
    [
        ["1 hour", "stacking / LightGBM", "4 of 4", "3 of 4", "0.558"],
        ["4 hours", "soft voting", "4 of 4", "2 of 4", "0.555"],
        ["1 day", "gradient boosting", "2 of 4", "0 of 4", "0.512"],
    ],
    [1500, 2200, 2000, 1800, 1526],
    "Binary direction models on the four walk-forward windows (sign-AUC 0.5 = coin flip).",
)
para(
    "The criterion revised after the midterm (beat majority, persistence and reversal in every window) is met at "
    "**1 hour only**. At 1 day, price data carries no direction signal."
)
heading("7.2 Calibration, stability and confidence", 2)
bullets(
    [
        (
            "**Calibrated:** after Platt scaling the expected calibration error is at most 0.039; a predicted 55% "
            "is right about 55% of the time."
        ),
        (
            "**Stable:** refitted on 17 quarters, the 1h sign-AUC stays between 0.533 and 0.586 and beats "
            "persistence in all 17."
        ),
        (
            "**Confidence helps:** accuracy rises from 54.1% on all hours to 59.4% on the 20% most confident and "
            "60.8% on the top 5%."
        ),
        (
            "**Small:** 90% of the predicted probabilities lie between 0.41 and 0.60. An edge this small is easily "
            "eaten by 0.1% fees per trade, which Phase 10 confirms."
        ),
    ]
)
figure("06_selective_accuracy.png", "Accuracy of the 1h model when it only predicts on its most confident hours.")

heading("Phase 8 — The Multi-Agent Trader")
heading("8.1 Design", 2)
para(
    "The agent follows the organisation of **TradingAgents** (Tauric Research): analysts, bull and bear "
    "researchers, a trader, a risk team and a portfolio manager. In TradingAgents each role is an LLM prompt; here "
    "**each role is an explicit Python rule**, so the same data always gives the same decision, every decision can "
    "be explained line by line, and a backtest costs no API calls."
)
table(
    ["", "TradingAgents", "This project"],
    [
        ["Agents", "LLM prompts", "Deterministic rules with thresholds and weights"],
        ["Reproducible", "No (sampling, model versions)", "Yes: same data, same decision"],
        ["Cost per decision", "Several API calls", "About 0.6 ms, offline"],
        [
            "Data",
            "Stocks: fundamentals, news, social media",
            "Binance candles, funding rate, long/short ratio, Fear & Greed, news headlines",
        ],
        ["Use of an LLM", "Every decision", "Only offline: one news score per day, cached"],
    ],
    [1800, 3300, 3926],
    "TradingAgents compared with this project's agent.",
)
heading("8.2 One candle through the pipeline", 2)
para(
    "Seven analysts score the market from −1 (bearish) to +1 (bullish) with a confidence; an analyst without data "
    "abstains. The researchers debate in several rounds, and rebuttal rules discount the other side's arguments "
    '(for example, "oversold in a downtrend is a falling knife"). The research manager turns the smoothed '
    "conviction into five ratings. The trader sets a target BTC share with an ATR-based stop-loss and "
    "take-profit; the risk team trims it; the portfolio manager applies hard limits (a 25% drawdown kill switch, "
    "a cooldown and a minimum trade size so fees do not eat the wallet). A memory scores every decision 6 candles "
    "later and re-weights the analysts that have been right."
)
figure("10_agent_pipeline.png", "The multi-agent trader: one candle through the pipeline.")
heading("8.3 Settings chosen without the test window", 2)
para(
    "Rule thresholds are textbook values. The only tuned settings (conviction smoothing, minimum holding time and "
    "minimum rebalance per candle size) and the analyst team were chosen by Sharpe ratio on the **development "
    "period 2023-01 → 2025-06 only**: a 48-point grid with the core team, then four teams at the chosen settings. "
    "The test window (2025-07-09 → 2026-09-30) was used only to report results."
)
table(
    ["Candles", "Selected team", "Uses the ML model?", "Uses news?"],
    [
        ["1 hour", "trend, momentum, volatility, volume, sentiment (+ quant)", "yes", "no"],
        ["4 hours", "the same + news (lexicon scores)", "no", "yes, word-list scores"],
        ["1 day", "trend, momentum, volatility, volume", "no", "no"],
    ],
    [1300, 4000, 1800, 1926],
    "Analyst team selected on the development period for each candle size.",
)
para(
    "The team that reads LLM-scored news ranked last on every candle size, so it was not selected. The ML model only "
    "runs in the 1-hour agent."
)
heading("8.4 Data and dashboard", 2)
bullets(
    [
        (
            "**Always up to date:** the frozen snapshot (to 2026-09-30) is never modified; each sync appends only "
            "the candles that closed since, plus the funding rate and the Fear & Greed index."
        ),
        (
            "**Dashboard:** an admin web page shows the official verdict, how fresh every input is (stale news is "
            "flagged), replays of the selected teams, and the agents trading a paper wallet in **replay** (stored "
            "candles, works offline) or **live** (Binance price) mode, with every decision's full pipeline."
        ),
        "**Paper trading only:** no order is ever sent to an exchange.",
    ]
)

heading("Phase 9 — News Sentiment Study")
heading("9.1 Data and scoring", 2)
para(
    "We collected 3,642 Bitcoin headlines from Hacker News (2022-01 → 2026-09; at least one headline on 80% of "
    "days). Each day was scored from −1 to +1 by an open-weights LLM (NVIDIA Nemotron 3 Ultra on OpenRouter) and, as "
    "a control, by a 110-word lexicon. The scores are cached, and a score for day D is only used from D+1, so no "
    "backtest can see the future."
)
heading("9.2 Does the news predict the next day?", 2)
table(
    ["Test", "LLM score", "Lexicon score", "Reading"],
    [
        ["Spearman vs same-day return", "ρ = +0.069, p = 0.01", "ρ = +0.074, p = 0.10", "Headlines describe the day"],
        ["Spearman vs next-day return", "ρ = −0.014, p = 0.62", "ρ = −0.049, p = 0.27", "No forecast"],
        ["Granger: score → return", "p = 0.75–0.92", "p = 0.34–0.42", "No"],
        ["Granger: return → score", "p < 0.0001", "p = 0.05–0.07", "News follows price"],
        [
            "5 days after the most bullish 10% of days",
            "−0.0% [−1.2, +1.1]",
            "−1.2% [−3.9, +0.9]",
            "Like an average day",
        ],
    ],
    [2900, 2000, 2000, 2126],
    "Does the daily news score predict Bitcoin's next move?",
)
para(
    "**Free daily headlines have no predictive value** for the next day's return or volatility: they describe and "
    "follow the price. The news analyst was kept as an option, and the 4-hour team that uses it did not do better "
    "than the team without it on the test window."
)
figure(
    "09_event_study.png",
    "Average cumulative return after the most bullish and most bearish news days, with 95% intervals.",
)

heading("Phase 10 — Business Evaluation of the Agent")
heading("10.1 Protocol", 2)
para(
    "The business criterion (Section 1.4): **the agent's Sharpe ratio must beat buy-and-hold's on the unseen test "
    "window, net of 0.1% fees per trade**. A daily strategy can only trade just before a candle closes, so a pass "
    "must also hold when every trade fills **one candle later**. The agent is also compared with six simpler "
    "strategies, including a **200-candle moving-average filter** (hold Bitcoin only above its 200-candle average), "
    "because beating buy-and-hold in a falling market is easy. Differences are tested with a paired circular "
    "block bootstrap."
)
heading("10.2 Results on the test window", 2)
table(
    [
        "Candles",
        "Agent Sharpe (same / next candle)",
        "Buy-and-hold",
        "SMA200 filter",
        "p",
        "Max drawdown agent / B&H",
        "Verdict",
    ],
    [
        ["1 hour", "−1.17 / −1.24", "−0.31", "−1.01", "0.88", "−32% / −54%", "FAIL"],
        ["4 hours", "−0.05 / +0.05", "−0.32", "+0.22", "0.39", "−20% / −53%", "**PASS**"],
        ["1 day", "+0.18 / −1.04", "−0.34", "+0.41", "0.26", "−16% / −53%", "FAIL (same-candle fills only)"],
    ],
    [900, 1700, 1100, 1100, 700, 1700, 1826],
    (
        "Test window 2025-07-09 → 2026-09-30 (Bitcoin −23 to −25%). p: bootstrap test of the Sharpe difference with "
        "buy-and-hold."
    ),
)
figure(
    "10_verdict_fills.png",
    "Test-window Sharpe ratio of the agent under both fill timings, buy-and-hold and the SMA200 filter.",
)
heading("10.3 Verdict", 2)
bullets(
    [
        (
            "**The criterion is met on 4-hour candles only.** 1 day passes only if every trade fills at the exact "
            "decision price; 1 hour fails because of fees (about 260 trades in the test window)."
        ),
        (
            "**It is not convincing.** No difference is statistically significant (p = 0.26–0.39), and the SMA200 "
            "filter has a higher Sharpe in 5 of the 6 out-of-sample cases. The agent's edge over buy-and-hold is "
            "mostly being out of the market in a downtrend, which the one-line filter also does."
        ),
        (
            "**Its clear benefit is risk and explanation:** a maximum drawdown of −16 to −20% instead of −53%, with "
            "a written reason for every trade."
        ),
    ]
)
figure("08_test_equity.png", "Wallet value on the test window: the agent, buy-and-hold and the simple baselines.")
heading("10.4 Multiple testing", 2)
para(
    "Each selected team is the best of 51 configurations tried on the development period. The best of many noisy "
    "results is high by luck alone, so we computed the **Deflated Sharpe Ratio** (Bailey & López de Prado): the "
    "probability that the true Sharpe is above zero once that selection, the skew and the fat tails are taken into "
    "account."
)
table(
    [
        "Candles",
        "Development Sharpe",
        "Deflated Sharpe (51 / 153 trials)",
        "Test Sharpe",
        "Probabilistic Sharpe (test)",
    ],
    [
        ["1 hour", "+1.04", "0.71 / 0.64", "−1.17", "0.10"],
        ["4 hours", "+1.85", "**0.98 / 0.97**", "−0.05", "0.48"],
        ["1 day", "+1.42", "0.91 / 0.89", "+0.18", "0.58"],
    ],
    [1300, 1800, 2400, 1500, 2026],
    "Is the Sharpe ratio more than luck? 0.95 or more counts as evidence.",
)
para(
    "Only the 4-hour development result survives the correction. On the test window no candle size shows evidence "
    "of a positive true Sharpe: the 4-hour pass is a smaller loss than buy-and-hold, not a positive return."
)
heading("10.5 What helps, and how robust it is", 2)
bullets(
    [
        (
            "**Ablation:** removing one part at a time, only conviction smoothing helps consistently (it keeps fees "
            "down). Most analysts change the Sharpe by less than ±0.4, with signs that flip between periods."
        ),
        "**Fees:** the 4-hour test Sharpe goes from +0.05 at 0.05% fees to −0.44 at 0.2% plus slippage.",
        (
            "**Rule parameters:** reasonable changes move the 4-hour test Sharpe between −0.44 and +0.51, so the "
            "sign of the result is not stable."
        ),
        (
            "**Trend filter as the backbone** (exploratory, development period only): no Sharpe gain over the agent "
            "alone on any candle size."
        ),
    ]
)
heading("10.6 Forward test on new data", 2)
para(
    "All results above use data that existed when the settings were chosen. For the forward test the settings and "
    "the code version were **frozen in git first**, then the candles published after the snapshot were downloaded "
    "(2026-10-01 → 2026-11-29). Nothing was re-tuned. The LLM news team was not forward-tested: it was never "
    "selected, and scoring the new days would have used paid API quota."
)
table(
    ["Candles", "Agent", "Buy-and-hold", "SMA200 filter", "Cash"],
    [
        ["1 hour", "−6.6%", "−28.1%", "−15.8%", "0.0%"],
        ["4 hours", "−3.6%", "−28.5%", "−8.2%", "0.0%"],
        ["1 day", "−5.6%", "−30.1%", "−16.0%", "0.0%"],
    ],
    [1800, 1800, 1800, 1800, 1826],
    "Forward test, total return of the frozen agent and the baselines (2026-10-01 → 2026-11-29).",
)
figure(
    "10_forward_test.png", "Forward test: wallet value of the frozen agent and the baselines on data nobody had seen."
)
para(
    "Bitcoin fell again, so holding less of it won by construction: the agent beat buy-and-hold and the SMA200 "
    "filter on every candle size, but **holding cash beat every strategy**, and of 12 bootstrap tests only one "
    "survives a correction for multiple testing. Two months are too short to confirm the verdict; they are "
    "consistent with it."
)

heading("Phase 11 — Conclusions and Next Steps")
heading("11.1 Answers to the research questions", 2)
table(
    ["Question", "Answer"],
    [
        [
            "Q1: Can past price changes predict the direction?",
            "A little, at 1 hour only: 54% accuracy, beyond the reversal effect. Not at 1 day.",
        ],
        [
            "Q2: How do Bitcoin price changes behave?",
            "Fat-tailed, negatively skewed, volatility clusters; extreme days are real events.",
        ],
        ["Q3: Does high activity predict bigger moves?", "Yes, the size of the next move, not its direction."],
        [
            "Q4: What should we predict?",
            "The 1-hour direction (binary) for the model; the agent trades 4-hour candles best.",
        ],
        [
            "Business: does the agent beat buy-and-hold?",
            (
                "On 4-hour candles, under both fill timings, but not significantly, and no better than a 200-candle "
                "moving-average filter."
            ),
        ],
        ["Does free news sentiment help?", "No: it describes and follows the price; it does not predict it."],
    ],
    [3810, 5216],
    "Summary of findings.",
)
heading("11.2 Limitations", 2)
bullets(
    [
        "One cryptocurrency (Bitcoin) on one exchange (Binance).",
        (
            "One 15-month test window and a 2-month forward test, **both in falling markets**: a strategy that "
            "holds less Bitcoin wins there by construction; a rising market would be a harder exam."
        ),
        "Small samples: development-period rankings of the teams did not carry over to the test window.",
        "One tech-leaning news source; no on-chain data.",
        "No shorting, no leverage, fixed fees; fills at the candle close or one candle later.",
    ]
)
heading("11.3 Future work", 2)
bullets(
    [
        (
            "**Keep the forward test running** with the same frozen settings on a longer window, ideally including "
            "a rising market."
        ),
        "**Walk-forward re-tuning** over several out-of-sample years instead of one split, with fewer tuned choices.",
        "**Simpler agents:** start from the trend filter and add analysts only when they beat it out of sample.",
        "**Better news:** more sources, intraday timing, and on-chain data.",
        (
            "**Other cryptocurrencies:** the pipeline is symbol-agnostic; check whether the findings hold for "
            "Ethereum and others."
        ),
    ]
)

# --------------------------------------------------------------------------- 4. references, numbering, contents
refs = [
    "Bailey, D. H., & López de Prado, M. (2012). The Sharpe ratio efficient frontier. Journal of Risk, 15(2), 3–44.",
    (
        "Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, "
        "backtest overfitting and non-normality. Journal of Portfolio Management, 40(5), 94–107."
    ),
    (
        "Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural "
        "Information Processing Systems 30."
    ),
    (
        "Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized "
        "likelihood methods. Advances in Large Margin Classifiers, 61–74."
    ),
    (
        "Politis, D. N., & Romano, J. P. (1992). A circular block-resampling procedure for stationary data. "
        "Exploring the Limits of Bootstrap, 263–270."
    ),
    (
        "Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. "
        "Econometrica, 37(3), 424–438."
    ),
    (
        "Xiao, Y., Sun, E., Luo, D., & Wang, W. (2024). TradingAgents: multi-agents LLM financial trading "
        "framework. arXiv:2412.20138. https://github.com/TauricResearch/TradingAgents"
    ),
]
P2 = doc.paragraphs
ref_anchor = next(p for p in P2 if p.text.startswith("Project code and data:"))
for text in refs:
    el = copy.deepcopy(ref_anchor._p)
    set_runs(el, text)
    ref_anchor._p.addprevious(el)
for p in doc.paragraphs:
    if p.text.startswith("Project code and data:"):
        set_runs(
            p._p,
            p.text.replace("notebooks 01–04", "notebooks 01–09, docs/, scripts/"),
            p.runs[0]._r.find(W + "rPr") if p.runs else None,
        )
    if p.text.startswith("Tools:"):
        set_runs(
            p._p,
            (
                "Tools: Python, pandas, NumPy, SciPy, statsmodels, scikit-learn, LightGBM, XGBoost, Optuna, "
                "matplotlib, FastAPI, Chart.js."
            ),
            p.runs[0]._r.find(W + "rPr") if p.runs else None,
        )

# Renumber the table captions that follow the new ones (team contributions).
n = 0
for p in doc.paragraphs:
    m = re.match(r"Table (\d+)\. ", p.text)
    if m:
        n += 1
        if int(m.group(1)) != n:
            first = p.runs[0]
            first.text = first.text.replace(f"Table {m.group(1)}.", f"Table {n}.")

# Contents: one entry per Heading 1/2, linked to its bookmark; Word fills the page numbers on open.
sdt = body.find(f".//{W}sdtContent")
entries = list(sdt.findall(W + "p"))
tpl1 = next(e for e in entries if e.find(f"{W}pPr/{W}pStyle").get(W + "val") == "TOC1")
tpl2 = next(e for e in entries if e.find(f"{W}pPr/{W}pStyle").get(W + "val") == "TOC2")
field_begin = copy.deepcopy(entries[0].find(W + "r"))  # TOC field start lives in the first entry
field_end = copy.deepcopy(entries[-1].findall(W + "r")[-1]) if entries[-1].findall(W + "r") else None
for e in entries:
    sdt.remove(e)
headings = [p for p in doc.paragraphs if p.style.name in ("Heading 1", "Heading 2")]
for k, h in enumerate(headings):
    bm = h._p.find(W + "bookmarkStart")
    e = copy.deepcopy(tpl1 if h.style.name == "Heading 1" else tpl2)
    for r in e.findall(W + "r"):
        e.remove(r)
    link = e.find(W + "hyperlink")
    link.set(W + "anchor", bm.get(W + "name"))
    link.find(f"{W}r/{W}t").text = h.text
    link.find(f".//{W}instrText").text = f"PAGEREF {bm.get(W + 'name')} \\h"
    if k == 0:
        e.find(W + "pPr").addnext(copy.deepcopy(field_begin))
    sdt.append(e)
if field_end is not None and field_end.find(W + "fldChar") is not None:
    sdt.findall(W + "p")[-1].append(field_end)

doc.core_properties.title = "Predicting Cryptocurrency Price Movements — Final Report"
doc.save(str(OUT))
print("saved", OUT, "tables", _counters["Table"], "figures", _counters["Figure"])

"""Extend docs/project_guide.pdf with part 2 (the agent, the news study, the business evaluation).

Pages 2-16 of the committed guide are kept unchanged; the cover is rebuilt with the wider scope and
part 2 is appended in the same visual style (blue headings, blue table headers, callout boxes, footer).
Numbers are docs/13's; figures come from reports/figures/.
"""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO = Path(__file__).resolve().parents[2]
FIG = REPO / "reports/figures"
BASE_COMMIT = "4e23f2a"  # the teammate's 16-page guide; never re-extended twice
OUT = Path(sys.argv[1])  # python tools/report/build_guide.py OUT.pdf
FIRST_PAGE = 17

FONTS = Path("/System/Library/Fonts/Supplemental")
pdfmetrics.registerFont(TTFont("Body", str(FONTS / "Arial.ttf")))
pdfmetrics.registerFont(TTFont("Body-Bold", str(FONTS / "Arial Bold.ttf")))
pdfmetrics.registerFont(TTFont("Body-Italic", str(FONTS / "Arial Italic.ttf")))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic", boldItalic="Body-Bold")

BLUE = colors.HexColor("#2a78d6")
INK = colors.HexColor("#1f1f1f")
MUTED = colors.HexColor("#6b6b6b")
GRID = colors.HexColor("#d8d7d3")
TINT = colors.HexColor("#eef4fc")
ZEBRA = colors.HexColor("#f5f5f3")

body = ParagraphStyle("body", fontName="Body", fontSize=9.5, leading=13.5, textColor=INK, spaceAfter=6)
h1 = ParagraphStyle(
    "h1", parent=body, fontName="Body-Bold", fontSize=17, leading=21, textColor=BLUE, spaceBefore=4, spaceAfter=8
)
h2 = ParagraphStyle(
    "h2", parent=body, fontName="Body-Bold", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4, keepWithNext=1
)
cell = ParagraphStyle("cell", parent=body, fontSize=8.3, leading=10.5, spaceAfter=0)
head = ParagraphStyle("head", parent=cell, fontName="Body-Bold", textColor=colors.white)
cap = ParagraphStyle(
    "cap",
    parent=body,
    fontName="Body-Italic",
    fontSize=8,
    leading=10,
    textColor=MUTED,
    alignment=TA_CENTER,
    spaceAfter=10,
)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=3)
WIDTH = A4[0] - 4 * cm

story: list = []
_fig = [22]  # the base guide ends at Figure 22


def p(text: str) -> None:
    story.append(Paragraph(text, body))


def bullets(items: list[str]) -> None:
    for item in items:
        story.append(Paragraph(item, bullet, bulletText="•"))


def table(rows: list[list[str]], widths: list[float]) -> None:
    data = [[Paragraph(c, head) for c in rows[0]]] + [[Paragraph(c, cell) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * WIDTH for w in widths], repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), BLUE),
                ("GRID", (0, 0), (-1, -1), 0.5, GRID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ZEBRA]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([t, Spacer(1, 8)])


def callout(title: str, text: str) -> None:
    inner = [Paragraph(f"<b>{title}</b>", body), Paragraph(text, body)]
    t = Table([[inner]], colWidths=[WIDTH])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), TINT),
                ("LINEBEFORE", (0, 0), (0, -1), 3, BLUE),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([t, Spacer(1, 10)])


def figure(name: str, text: str, width: float = 1.0) -> None:
    from PIL import Image as PILImage

    path = FIG / f"{name}.png"
    w, h = PILImage.open(path).size
    shown = WIDTH * width
    _fig[0] += 1
    story.append(
        KeepTogether(
            [Image(str(path), width=shown, height=shown * h / w), Paragraph(f"Figure {_fig[0]} · {text}", cap)]
        )
    )


# ─────────────────────────────────────────────────────────────── part 2 content
story.append(Paragraph("6 · From predictions to decisions: the trading agent", h1))
p(
    "Part 1 ended with a small but real edge: the 1-hour model is right 54 % of the time. Part 2 asks the question "
    "the project was built for: <b>can an AI agent turn this, plus market indicators and news, into a better "
    "portfolio than simply holding Bitcoin?</b>"
)
callout(
    "Part 2 in one paragraph",
    "We built a team of rule-based 'agents' that decides how much of a $1,000 wallet to keep in Bitcoin. We "
    "chose its settings on 2023-01 → 2025-06 only, then judged it once on 15 months it never saw and on two "
    "months of brand-new data. Result: on 4-hour candles it beats buy-and-hold's Sharpe ratio, also when every "
    "trade fills one candle late, but the difference is not statistically significant and a one-line "
    "200-candle moving-average filter does as well. Its clear benefit is risk: a worst loss of about 20 % "
    "instead of 53 %. Free news headlines turned out not to predict the next day.",
)
story.append(Paragraph("Glossary for part 2", h2))
table(
    [
        ["Term", "Meaning in this project"],
        [
            "Sharpe ratio",
            "Average return divided by its variability, per year. Higher = more return for the risk taken. "
            "The business criterion compares Sharpe ratios, after 0.1 % fees per trade",
        ],
        ["Buy-and-hold", "Put the $1,000 in Bitcoin on day one and never trade. The benchmark to beat"],
        [
            "SMA200 filter",
            "Hold Bitcoin only while its price is above its 200-candle average, otherwise hold cash. "
            "A one-line rule used as a tougher benchmark",
        ],
        ["Max drawdown", "The worst fall of the wallet from a previous peak, e.g. −53 %"],
        [
            "Same / next-candle fill",
            "A decision made at a candle's close is filled at that close (same) or at the "
            "next candle's close (next). A pass must survive both",
        ],
        ["Development period", "2023-01-01 → 2025-06-30: the only data used to choose settings"],
        ["Test window", "2025-07-09 → 2026-09-30: unseen data, used once to report results"],
        ["Forward test", "2026-10-01 → 2026-11-29: data published after the settings were frozen in git"],
        [
            "Bootstrap test",
            "Re-sample blocks of days many times to see how often the difference could be luck (p-value)",
        ],
        [
            "Deflated Sharpe",
            "Probability that the true Sharpe is above zero, after correcting for having tried many "
            "configurations and picked the best",
        ],
        [
            "LLM / lexicon",
            "Two ways to score a headline: a large language model, or a fixed list of positive and negative words",
        ],
    ],
    [0.24, 0.76],
)

story.append(Paragraph("6.1 Why rules, and not an LLM, make the decisions", h2))
p(
    "Our agent copies the organisation of <b>TradingAgents</b> (Tauric Research): analysts, bull and bear "
    "researchers, a trader, a risk team and a portfolio manager. In TradingAgents each role is a prompt to a large "
    "language model. In ours <b>each role is an explicit Python rule</b>:"
)
table(
    [
        ["", "TradingAgents", "This project"],
        ["Agents", "LLM prompts", "Rules with thresholds and weights"],
        ["Same data, same decision?", "No (sampling, model versions)", "Yes"],
        ["Cost per decision", "Several API calls", "About 0.6 ms, offline"],
        ["Use of an LLM", "Every decision", "Only offline: one cached news score per day"],
    ],
    [0.3, 0.32, 0.38],
)
p("This makes every backtest free and reproducible, and every trade can be explained line by line.")

story.append(CondPageBreak(9 * cm))
story.append(Paragraph("6.2 One candle through the pipeline", h2))
figure("10_agent_pipeline", "Each new candle flows from the analysts to the wallet.")
bullets(
    [
        "<b>Seven analysts</b> score the market from −1 (bearish) to +1 (bullish): trend, momentum, volatility, "
        "volume, sentiment (funding rate, Fear &amp; Greed), the quant (the 1-hour model from part 1) and news. "
        "An analyst without data abstains.",
        "<b>Bull and bear researchers</b> debate over several rounds; rebuttal rules discount weak arguments, e.g. "
        "'oversold in a downtrend is a falling knife'.",
        "<b>The research manager</b> smooths the conviction over time and gives one of five ratings, Buy to Sell.",
        "<b>The trader</b> sets a target share of Bitcoin with a stop-loss and take-profit; <b>the risk team</b> "
        "trims it; <b>the portfolio manager</b> applies hard limits: a 25 % drawdown kill switch, a cooldown and a "
        "minimum trade size so fees do not eat the wallet.",
        "<b>Memory:</b> each decision is scored 6 candles later and analysts that have been right get more weight.",
    ]
)

story.append(Paragraph("6.3 Choosing the settings without peeking", h2))
p(
    "Indicator thresholds are textbook values. The few tuned settings (how much to smooth the conviction, how long "
    "to hold, the minimum trade size) and the analyst team were picked by Sharpe ratio on the <b>development period "
    "only</b>: a 48-point grid, then four teams. The test window was never used to choose anything."
)
table(
    [
        ["Candles", "Selected team", "Uses the 1h model?", "Uses news?"],
        ["1 hour", "trend, momentum, volatility, volume, sentiment, quant", "yes", "no"],
        ["4 hours", "the same without quant, plus news (word-list scores)", "no", "yes"],
        ["1 day", "trend, momentum, volatility, volume", "no", "no"],
    ],
    [0.14, 0.52, 0.17, 0.17],
)

story.append(Paragraph("6.4 The dashboard", h2))
bullets(
    [
        "Shows the official verdict, how fresh every input is (stale news is flagged), replays of the selected teams, "
        "and the agents trading a paper wallet, with the full reasoning behind every decision.",
        "<b>Replay</b> mode uses stored candles and works offline; <b>live</b> mode reads the Binance price. No order "
        "is ever sent to an exchange.",
        "Start it with <font face='Courier'>python -m dashboard</font>; HOW_TO_RUN.md explains the projector view.",
    ]
)

story.append(PageBreak())
story.append(Paragraph("7 · Does the news help?", h1))
p("Part 1 found that price alone cannot predict the daily direction. The usual hope is that news can. We tested it.")
story.append(Paragraph("7.1 Data and scoring", h2))
bullets(
    [
        "<b>3,642 Bitcoin headlines</b> from Hacker News, 2022-01 → 2026-09, at least one headline on 80 % of days.",
        "Each day scored from −1 to +1 by an open-weights <b>LLM</b> (NVIDIA Nemotron on OpenRouter) and by a "
        "110-word <b>lexicon</b>, as a control.",
        "<b>No peeking:</b> a score for day D is used only from day D+1, so a backtest never reads tomorrow's news.",
    ]
)
story.append(Paragraph("7.2 Results", h2))
table(
    [
        ["Test", "LLM score", "Lexicon score", "What it means"],
        ["Correlation with the same day's return", "+0.07, p = 0.01", "+0.07, p = 0.10", "Headlines describe the day"],
        ["Correlation with the next day's return", "−0.01, p = 0.62", "−0.05, p = 0.27", "No forecast"],
        ["Granger: news → return", "p = 0.75–0.92", "p = 0.34–0.42", "No"],
        ["Granger: return → news", "p &lt; 0.0001", "p = 0.05–0.07", "News follows the price"],
        ["5 days after the 10 % most bullish days", "−0.0 % [−1.2, +1.1]", "−1.2 % [−3.9, +0.9]", "Like any day"],
    ],
    [0.34, 0.2, 0.2, 0.26],
)
figure("09_event_study", "Average 5-day return after the most bearish days, all days and the most bullish days.", 0.8)
callout(
    "Takeaway",
    "Free daily headlines <b>describe and follow</b> the price; they do not predict it. The news "
    "analyst stays available, but the team reading LLM-scored news ranked last and was not selected.",
)

story.append(PageBreak())
story.append(Paragraph("8 · Does the agent beat buy-and-hold?", h1))
story.append(Paragraph("8.1 The rule", h2))
p(
    "The agent must have a <b>higher Sharpe ratio than buy-and-hold on the test window, after 0.1 % fees</b>, and "
    "it must still be higher when every trade fills one candle later. We also compare it with the SMA200 filter "
    "and test every difference with a bootstrap."
)
story.append(Paragraph("8.2 Results on the test window (Bitcoin fell about 25 %)", h2))
table(
    [
        [
            "Candles",
            "Agent Sharpe (same / next fill)",
            "Buy-and-hold",
            "SMA200 filter",
            "p",
            "Worst loss agent / B&amp;H",
            "Verdict",
        ],
        ["1 hour", "−1.17 / −1.24", "−0.31", "−1.01", "0.88", "−32 % / −54 %", "Fail (fees)"],
        ["4 hours", "−0.05 / +0.05", "−0.32", "+0.22", "0.39", "−20 % / −53 %", "<b>Pass</b>"],
        ["1 day", "+0.18 / −1.04", "−0.34", "+0.41", "0.26", "−16 % / −53 %", "Fail (late fills)"],
    ],
    [0.1, 0.2, 0.13, 0.13, 0.07, 0.2, 0.17],
)
figure("10_verdict_fills", "Test-window Sharpe ratios under both fill timings.")
callout(
    "Honest reading",
    "The criterion is met on <b>4-hour candles only</b>. No difference is statistically significant, and the "
    "SMA200 filter has a higher Sharpe in 5 of the 6 cases. The agent wins mainly by holding less Bitcoin in a "
    "falling market, which the one-line filter also does. Its clear benefit is a much smaller worst loss.",
)

story.append(Paragraph("8.3 Is it more than luck?", h2))
p(
    "Each selected team is the best of <b>51</b> configurations. Picking the best of many noisy results flatters it, "
    "so we computed the <b>Deflated Sharpe Ratio</b> (Bailey &amp; López de Prado); 0.95 or more counts as evidence."
)
table(
    [
        [
            "Candles",
            "Development Sharpe",
            "Deflated Sharpe (51 / 153 trials)",
            "Test Sharpe",
            "Probabilistic Sharpe (test)",
        ],
        ["1 hour", "+1.04", "0.71 / 0.64", "−1.17", "0.10"],
        ["4 hours", "+1.85", "<b>0.98 / 0.97</b>", "−0.05", "0.48"],
        ["1 day", "+1.42", "0.91 / 0.89", "+0.18", "0.58"],
    ],
    [0.14, 0.2, 0.26, 0.16, 0.24],
)
p(
    "Only the 4-hour development result survives. On the test window no candle size shows evidence of a positive "
    "Sharpe: the 4-hour pass is a smaller loss, not a profit."
)
story.append(Paragraph("8.4 How robust is it?", h2))
bullets(
    [
        "<b>Removing one part at a time:</b> only the conviction smoothing helps every time (it keeps fees down).",
        "<b>Higher fees:</b> the 4-hour test Sharpe drops from +0.05 (0.05 % fees) to −0.44 (0.2 % plus slippage).",
        "<b>Other reasonable rule parameters:</b> between −0.44 and +0.51, so even the sign is not stable.",
    ]
)
story.append(Paragraph("8.5 Forward test on brand-new data", h2))
p(
    "We committed the settings and the code in git, then downloaded the candles published after the snapshot "
    "(2026-10-01 → 2026-11-29). Nothing was re-tuned."
)
table(
    [
        ["Candles", "Agent", "Buy-and-hold", "SMA200 filter", "Cash"],
        ["1 hour", "−6.6 %", "−28.1 %", "−15.8 %", "0.0 %"],
        ["4 hours", "−3.6 %", "−28.5 %", "−8.2 %", "0.0 %"],
        ["1 day", "−5.6 %", "−30.1 %", "−16.0 %", "0.0 %"],
    ],
    [0.2, 0.2, 0.2, 0.2, 0.2],
)
figure("10_forward_test", "Wallet value of the frozen agent and the benchmarks on data nobody had seen.")
p(
    "Bitcoin fell again, so holding less of it won: the agent beat buy-and-hold and the SMA200 filter on every "
    "candle size, but <b>cash beat everything</b> and only 1 of 12 tests survives a correction for multiple testing. "
    "Two months agree with the verdict; they are too short to confirm it."
)

story.append(PageBreak())
story.append(Paragraph("9 · Conclusions", h1))
story.append(Paragraph("Limitations", h2))
bullets(
    [
        "One coin on one exchange, one free news source, no on-chain data.",
        "The test window and the forward test were <b>both falling markets</b>: any strategy that holds less Bitcoin "
        "wins there. A rising market would be a harder exam.",
        "Small samples: team rankings on the development period did not carry over to the test window.",
        "No shorting or leverage; fixed fees; fills at the close or one candle later.",
    ]
)
story.append(Paragraph("Next steps", h2))
bullets(
    [
        "Keep the forward test running with the same frozen settings, ideally through a rising market.",
        "Start the agent from the trend filter and add analysts only when they beat it out of sample.",
        "Better news (more sources, intraday timing) and other coins.",
    ]
)
callout(
    "The whole project in one minute",
    "From nine years of hourly Bitcoin prices we built 43 features and tested 9 models, always training on the "
    "past only. Daily direction is not predictable from price; hourly direction is, a little (54 %, 61 % when "
    "most confident). We then built a team of rule-based agents that uses this model, market indicators and "
    "news to manage a $1,000 paper wallet. On unseen data it beats buy-and-hold on 4-hour candles and loses far "
    "less in bad times, but not significantly, and a simple 200-candle moving-average filter does as well. Free "
    "news headlines do not predict the next day. We report these results as they are.",
)
story.append(Paragraph("Where to find part 2", h2))
table(
    [
        ["Topic", "Notebook", "Document"],
        ["The rule-based agents", "–", "docs/11_rule_based_agents.md"],
        ["News sentiment study", "notebooks/09_news_sentiment.ipynb", "docs/12_news_sentiment.md"],
        ["Business evaluation, forward test", "notebooks/08_agent_evaluation.ipynb", "docs/13_agent_evaluation.md"],
        ["Running everything, the dashboard", "–", "HOW_TO_RUN.md"],
    ],
    [0.32, 0.36, 0.32],
)


# ─────────────────────────────────────────────────────────────── page furniture
def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "Predicting Bitcoin's Next Move · beginner guide")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page + FIRST_PAGE - 1}")
    canvas.restoreState()


def render(flow: list, on_page=None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=1.8 * cm,
        bottomMargin=2 * cm,
        title="Predicting Bitcoin's Next Move — beginner guide",
    )
    if on_page:
        doc.build(flow, onFirstPage=on_page, onLaterPages=on_page)
    else:
        doc.build(flow)
    return buf.getvalue()


def cover() -> bytes:
    title = ParagraphStyle("t", parent=body, fontName="Body-Bold", fontSize=24, leading=30, alignment=TA_CENTER)
    sub = ParagraphStyle("s", parent=body, fontSize=11, leading=15, alignment=TA_CENTER, textColor=MUTED)
    small = ParagraphStyle("x", parent=cap)
    return render(
        [
            Spacer(1, 7 * cm),
            Paragraph("Predicting Bitcoin's Next Move", title),
            Spacer(1, 0.4 * cm),
            Paragraph(
                "A beginner-friendly guide to the project, from feature engineering to the trading agent and its "
                "honest evaluation",
                sub,
            ),
            Spacer(1, 1.2 * cm),
            Paragraph("BTCUSDT on Binance · 1-hour, 4-hour and daily bars · 2017-08 → 2026-11", sub),
            Paragraph(
                "Part 1: Data Preparation, Modeling, Evaluation · Part 2: the multi-agent trader, the news study "
                "and the business evaluation",
                sub,
            ),
            Spacer(1, 6 * cm),
            Paragraph(
                "Companion to notebooks 04–09 and docs 04–13 of the repository. Every number in this guide comes "
                "from the saved results in reports/results/.",
                small,
            ),
        ]
    )


base = PdfReader(
    io.BytesIO(
        subprocess.run(
            ["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:docs/project_guide.pdf"], check=True, capture_output=True
        ).stdout
    )
)
writer = PdfWriter()
writer.add_page(PdfReader(io.BytesIO(cover())).pages[0])
for page in base.pages[1:]:
    writer.add_page(page)
for page in PdfReader(io.BytesIO(render(story, footer))).pages:
    writer.add_page(page)
writer.add_metadata({"/Title": "Predicting Bitcoin's Next Move — beginner guide"})
with OUT.open("wb") as f:
    writer.write(f)
print("pages", len(writer.pages))

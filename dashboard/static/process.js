/* The Process tab: the project's path from raw data to the final pick, one step per notebook (01-08).
   Content is fixed text and the PNGs the notebooks export to reports/figures (served at /figures).
   Numbers come from the notebooks and docs/02-15; update them here when a notebook is rerun. */
"use strict";

const PROCESS_STEPS = [
  {
    id: "data", title: "Data collection", notebook: "01_data_collection",
    did: "Downloaded every hourly BTCUSDT candle from the Binance spot API, from the first listing to the end of the research snapshot, and froze it as a file so every later step reads the same data.",
    numbers: [["79,836", "hourly candles"], ["2017-08 → 2026-09", "nine years, bull and bear markets"], ["11", "fields per candle (OHLC, volume, trades, taker buys)"]],
    figures: [["03_price_vs_returns.png", "Price trends for years at a time (non-stationary); daily returns hover around zero (stationary). Models are built on returns, not prices."]],
    learned: "One clean, reproducible source. Daily and 4-hour candles are built from the same hourly file, so every frequency sees the same market.",
  },
  {
    id: "quality", title: "Data quality", notebook: "02_data_quality",
    did: "Checked completeness, duplicates, impossible prices and outliers before trusting any result.",
    numbers: [["99.84%", "complete (128 missing hours in 28 gaps)"], ["0", "duplicates or invalid prices"], ["49", "extreme days, all real events, kept"]],
    figures: [
      ["02_gaps.png", "Missing hours cluster in 2018–2021 and often start at 02:00 UTC: exchange maintenance, not a data bug. Short gaps (≤ 3 h) are filled, longer ones left empty."],
      ["02_outliers.png", "Extreme days (COVID crash −39.5%, FTX −14.1%) are real. Removing them would make any backtest look safer than reality, so they stay."],
    ],
    learned: "The data is clean enough to model. The one decision that matters is keeping the crashes: risk measures must see them.",
  },
  {
    id: "eda", title: "Exploratory analysis", notebook: "03_eda",
    did: "Measured how Bitcoin returns behave and asked four research questions: is direction predictable, what do returns look like, does activity tell us anything, and which horizon is worth the fees?",
    numbers: [["−0.05", "lag-1 autocorrelation: direction barely predictable"], ["16–37", "excess kurtosis: fat tails"], ["7×", "median daily move vs the 0.2% round-trip fee"]],
    figures: [
      ["03_return_distribution.png", "Returns have far fatter tails than a normal curve: big moves happen much more often than a textbook model expects."],
      ["03_acf.png", "Past returns say almost nothing about the next one; past volatility says a lot about the next volatility."],
      ["03_bh_sharpe_by_year.png", "Simply holding Bitcoin swings from great to terrible year by year: the benchmark we must beat is itself unstable."],
    ],
    learned: "Direction is nearly random; the size of the next move is more predictable than its sign. Fees will matter at short horizons.",
  },
  {
    id: "features", title: "Feature engineering", notebook: "04_feature_engineering",
    did: "Built 43 candidate indicators (momentum, volatility, volume, candle shape, intraday activity), split the data by time before choosing anything, then kept only features that carry information on the training years.",
    numbers: [["43 → 16", "candidates to selected features"], ["70 / 15 / 15", "train / validation / test, by date, never shuffled"], ["0", "leakage: every step fit on train only"]],
    figures: [
      ["04_split_timeline.png", "The split is chronological with a gap at each boundary, so no future information leaks into training."],
      ["04_selection_funnel.png", "Noise filters (ANOVA and mutual information) remove 19 features; near-duplicates (|ρ| > 0.85) remove 8 more."],
    ],
    learned: "Fewer, justified features. Short-term intraday indicators earned their place; the raw volume level did not, because it only trends up.",
  },
  {
    id: "modeling", title: "Modeling", notebook: "05_modeling",
    did: "Trained 9 model families on 3 frequencies (1h, 4h, 1D) and 3 targets, each tested walk-forward: a model trained only on the past predicts a later year it has never seen.",
    numbers: [["9", "models (logistic regression → LightGBM, stacking)"], ["3 × 3", "frequencies × targets"], ["4", "walk-forward test windows (bear, bull, range, latest)"]],
    figures: [
      ["05_walk_forward.png", "Each test window (green) is predicted by a model trained only on what came before it (blue), tuned on the orange slice."],
      ["05_highlow_bands.png", "A second model predicts the next candle's high and low as price levels, with 10/50/90% bands."],
    ],
    learned: "Testing on several market regimes, not one lucky split, is what makes the later results believable.",
  },
  {
    id: "evaluation", title: "Evaluation", notebook: "06_evaluation",
    did: "Compared every model with simple rules that cost nothing: always the majority, same as the last candle, and opposite of the last candle.",
    numbers: [["4 / 4", "windows where the 1h model beats every simple rule"], ["0.54", "sign-AUC (0.50 = coin flip)"], ["61%", "accuracy on its 5% most confident hours"]],
    figures: [
      ["06_model_vs_baselines_1h.png", "At 1h the LightGBM model (blue) beats every simple rule in every window, but only just ahead of 'opposite of last bar' (green)."],
      ["06_selective_accuracy.png", "The more confident the model, the more often it is right: its probabilities mean something."],
      ["06_band_breaches.png", "The high/low bands are breached about as often as promised (~10%): the range model is well calibrated."],
    ],
    learned: "The hourly signal is real and statistically significant, but small. The daily model has no edge over the simple rules.",
  },
  {
    id: "iteration", title: "Modeling iteration", notebook: "07_modeling_iteration",
    did: "Five rounds of changes, each driven by the previous result: new horizons, targets, features, calibration and a reversal baseline.",
    numbers: [["5", "iterations"], ["~1–1.5", "macro-F1 points of real edge beyond 'reverse the last bar'"], ["1h", "final model: binary LightGBM, calibrated"]],
    figures: [
      ["07_lift_by_iteration.png", "Most of the improvement over persistence (blue) is the reversal effect; what is left over reversal (orange) is the model's own edge."],
      ["07_pipeline.png", "The final pipeline: hourly candles → selected features → calibrated LightGBM → probability of the next hour going up."],
    ],
    learned: "Honest baselines change the story: a model that looked +7 points better was mostly a known market effect.",
  },
  {
    id: "agents", title: "From predictions to trading", notebook: "08_agent_evaluation",
    did: "Turned the models into strategies and tested them on the unseen test window (2025-07-09 → 2026-09-30) against the business criterion: a higher Sharpe than buy-and-hold, net of 0.1% fees per side. Three approaches: rules on the ML models, a multi-agent team, and a single LLM agent.",
    numbers: [["−1.05", "Sharpe: trading the 1h model alone (fees eat the edge)"], ["1.52", "Sharpe: single LLM agent, Inkling-2-Mini, 1h, long/short"], ["−0.31", "Sharpe: buy-and-hold on the same window"]],
    figures: [
      ["08_breakeven_fee.png", "The 1h signal only breaks even at ~0.02% per side. Binance charges 0.1%: rules on the ML models cannot pay their fees."],
      ["08_final_scoreboard.png", "Every approach on the test window. Blue bars are the LLM agent; the top one, Inkling at 1h, is the final pick."],
      ["08_inkling_equity.png", "The final pick's wallet: +82% while buy-and-hold lost 23%, with only 13 position changes in 10,752 hours."],
      ["08_leakage_probe.png", "Leakage test: the LLMs recognise the year from anonymised data, but not what BTC did next, so the result is not memory."],
    ],
    learned: "Prediction alone did not pay. One LLM reading trend, on-chain, sentiment, news and the ML models, and trading rarely, met the criterion. It is strong, not proven: after correcting for the runs tried it is not significant, and it does not clearly beat a daily trend rule (see the Overview).",
    cta: true,
  },
];

function figureHTML([file, caption], stepTitle) {
  const src = "/figures/" + encodeURIComponent(file);
  return `<figure class="p-fig">
    <a href="${src}" target="_blank" rel="noopener" title="Open full size">
      <img src="${src}" alt="${esc(stepTitle)}: ${esc(caption)}" loading="lazy" decoding="async"
           onerror="this.closest('figure').classList.add('missing')">
    </a>
    <figcaption>${esc(caption)}</figcaption>
  </figure>`;
}

function stepHTML(s, i) {
  const nums = s.numbers.map(([v, l]) => `<div class="p-num"><span class="v">${esc(v)}</span><span class="l">${esc(l)}</span></div>`).join("");
  return `<section class="p-step card" id="step-${s.id}" aria-labelledby="steph-${s.id}">
    <header class="p-head">
      <span class="p-index" aria-hidden="true">${i + 1}</span>
      <div>
        <h2 id="steph-${s.id}">${esc(s.title)}</h2>
        <p class="small muted">notebooks/${esc(s.notebook)}.ipynb</p>
      </div>
    </header>
    <p class="p-did">${esc(s.did)}</p>
    <div class="p-nums">${nums}</div>
    <div class="p-figs${s.figures.length === 1 ? " one" : ""}">${s.figures.map((f) => figureHTML(f, s.title)).join("")}</div>
    <p class="p-learned"><b>What we learned.</b> ${esc(s.learned)}</p>
    ${s.cta ? '<button type="button" class="btn primary p-cta" data-goto="overview">See the final pick in detail →</button>' : ""}
  </section>`;
}

function renderProcess() {
  const rail = $("#processRail"), body = $("#processSteps");
  if (!rail || !body) return;
  rail.innerHTML = PROCESS_STEPS.map((s, i) =>
    `<li><a href="#step-${s.id}" data-step="${s.id}"><span class="n">${i + 1}</span><span class="t">${esc(s.title)}</span></a></li>`).join("");
  body.innerHTML = PROCESS_STEPS.map(stepHTML).join("");

  // Jump without touching the URL hash: the hash names the open tab.
  rail.addEventListener("click", (e) => {
    const a = e.target.closest("a[data-step]");
    if (!a) return;
    e.preventDefault();
    document.getElementById("step-" + a.dataset.step).scrollIntoView({ behavior: "smooth", block: "start" });
  });
  body.addEventListener("click", (e) => {
    const b = e.target.closest("[data-goto]");
    if (!b) return;
    showTab(b.dataset.goto);
    history.replaceState(null, "", location.search + "#" + b.dataset.goto);
    window.scrollTo({ top: 0 });
  });

  // Highlight the step being read.
  const links = new Map($$("#processRail a").map((a) => [a.dataset.step, a]));
  const setCurrent = (id) => links.forEach((a, k) => a.toggleAttribute("aria-current", k === id));
  setCurrent(PROCESS_STEPS[0].id);
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      const seen = entries.filter((en) => en.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (seen.length) setCurrent(seen[0].target.id.replace("step-", ""));
    }, { rootMargin: "-30% 0px -60% 0px" });
    $$(".p-step").forEach((el) => io.observe(el));
  }
}

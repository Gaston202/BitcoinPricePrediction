/* Overview tab: the final pick (its verdict, numbers and replay). Multi-agent trading tab: the earlier approach
   (right now → the verdict → how it compares; everything else behind Details).
   Every value comes from /api/overview; this file only lays it out. */
"use strict";

const SERIES = [
  { key: "agent", label: "Agent", color: "s1" },
  { key: "bh", label: "Buy-and-hold", color: "s2" },
  { key: "sma", label: "SMA200 rule", color: "s3", dashed: true },
];
const TIPS = {
  criterion: "The agent must beat buy-and-hold's Sharpe ratio on data it never saw, after 0.1% fees, both when each trade fills at the decision price and when it fills one candle later.",
  sharpe: "Return per unit of risk, annualized. Below 0 means a loss on a risk-adjusted basis.",
  sma: "SMA200 rule: hold Bitcoin only while its price is above its 200-candle average. If the agent cannot beat it, its extra complexity has not paid off.",
  p: "Bootstrap p-value of the Sharpe difference against buy-and-hold; below 0.05 counts as significant.",
  psr: "Probabilistic Sharpe: the chance that the true Sharpe ratio is above 0. 0.95 or more is evidence.",
};

let overviewData = null, overviewFailures = 0, overviewTimer = null, finalPickShown = false;

/* Exactly one pending overview poll at a time, however many retries or sync events ask for one. */
function scheduleOverview(ms) {
  clearTimeout(overviewTimer);
  overviewTimer = setTimeout(loadOverview, ms);
}

function showOverviewError(msg) {
  $("#overviewLoading").hidden = true;
  $("#overviewError").hidden = false;
  $("#overviewErrorText").textContent = msg;
}

/* The multi-agent replays failed: say so on their tab. The final pick reads committed files and stays up. */
function showMultiError(msg) {
  $("#multiLoading").hidden = true;
  $("#multiError").hidden = false;
  $("#multiErrorText").textContent = msg;
}

/* The final pick needs no build (committed files only), so it shows on the first answer, before the replays finish. */
function showFinalPick(ev) {
  $("#overviewLoading").hidden = true;
  $("#overviewError").hidden = true;
  $("#overviewBody").hidden = false;
  renderFinalPickSections(ev);
  finalPickShown = true;
}

function renderFinalPickSections(ev) {
  renderSection("the final pick", "#finalStats", () => renderFinalPick(ev));
  initFinalPickReplay();
}

async function loadOverview() {
  let d;
  try {
    d = await getJSON("/api/overview");
  } catch (e) {  // only a failed request lands here: a rendering bug must never pass for a network error
    overviewFailures += 1;
    if (overviewFailures >= 3) showOverviewError(`The dashboard server does not answer (${e.message}). Is python -m dashboard still running?`);
    return scheduleOverview(3000);
  }
  overviewFailures = 0;
  if (d.evaluation && !finalPickShown) showFinalPick(d.evaluation);
  if (d.status === "loading") return scheduleOverview(1500);
  if (d.status === "error") return showMultiError("Could not replay the multi-agent trader: " + d.error);
  overviewData = d;
  $("#overviewLoading").hidden = true;
  $("#overviewBody").hidden = false;
  $("#multiLoading").hidden = true;
  $("#multiError").hidden = true;
  $("#multiBody").hidden = false;
  finalPickShown = true;
  renderOverview(d);
  renderSection("the data freshness", "#freshList", () => renderFreshness(d));
}

/* An error the server reported (its text is meant for the reader), as opposed to a bug in this page. */
function serverError(message) {
  return Object.assign(new Error(message), { server: true });
}

/* Render one section; if it fails, log why and say so in that section with a retry, so every other section
   still renders and no box is left silently empty. */
function renderSection(label, selector, render) {
  const target = $(selector);
  const host = target && (target.closest(".card") || target.parentElement);  // never inside a list or a grid
  if (host) host.querySelectorAll(":scope > .section-error").forEach((el) => el.remove());
  try {
    render();
  } catch (e) {
    console.error(`Overview: could not render ${label}.`, e);
    const reason = e && e.server ? ` (${String(e.message).slice(0, 160)})` : "";
    if (host) host.insertAdjacentHTML("afterbegin", `<p class="section-error" role="alert">Couldn't load ${esc(label)}${esc(reason)} — `
      + `<button type="button" class="link" data-retry>retry</button></p>`);
  }
}

async function retryOverview() {
  $("#overviewError").hidden = true;
  $("#multiError").hidden = true;
  if (!finalPickShown) $("#overviewLoading").hidden = false;
  $("#multiLoading").hidden = false;
  try { await getJSON("/api/overview/refresh", { method: "POST" }); } catch (e) { /* loadOverview reports it */ }
  scheduleOverview(1000);
}

/* ------------------------------------------------------------------ 0. the final pick (docs/15) */
const DSR_CONFIDENCE = 0.95;  // the deflated Sharpe ratio a result needs to count as significant

/* The p-value is one comparison; the deflated Sharpe counts every strategy tried on the test window. */
function deflatedNote(d, significant) {
  if (!d) return "";
  const passes = d.dsr >= DSR_CONFIDENCE;
  const verdict = passes ? (significant ? "it stays significant" : "it is significant") : (significant ? "it is not significant" : "it is not significant either");
  return `Deflated for the ${d.n_trials} strategies tried on this window, ${verdict} (DSR ${d.dsr.toFixed(2)}; docs/15 §10). `;
}

function renderFinalPick(ev) {
  if (ev.error) throw serverError(ev.error);
  const f = ev.final_pick;
  if (!f) throw serverError("no reports/results/llm_agent/ results for the final pick: run make llm");
  if (f.error) throw serverError(f.error);
  const bh = f.rivals.find((r) => r.key === "buy_and_hold");
  if (!bh) throw serverError("the final pick's results have no buy-and-hold row");
  $("#finalInfo").innerHTML = info(`Model ${f.model} (local), prompt v1, one decision per ${CANDLE[f.interval]} candle: LONG, SHORT (a 1x perpetual, paying funding), FLAT or HOLD. 0.1% fee per side.`, "Final pick");
  $("#finalHeadline").innerHTML = `${mark(f.passed, f.passed ? "Passes" : "Fails")} the business criterion: Sharpe ${fmt.signed(f.sharpe)} vs ${fmt.signed(bh.sharpe)} for buy-and-hold`;
  const late = f.late_sharpe > bh.sharpe ? "It also holds" : "It does not hold";
  const significant = f.significant ? "significant" : "not significant";
  $("#finalLead").textContent = `${CANDLE[f.interval]} decisions on data the agent was never tuned on (${fmt.range(f.from, f.to)}), with ${f.model}. `
    + `${late} with fills one candle late (Sharpe ${fmt.signed(f.late_sharpe)}), and the gap over buy-and-hold is ${significant} (p = ${fmt.prob(bh.p_value)}). `
    + deflatedNote(f.deflated, f.significant)
    + "Caveats: one prompt, one falling-market window, and the model recognises the era (docs/15 §3, §7).";
  $("#finalStats").innerHTML = [
    stat("Return", `${fmt.frac(f.return, 1)} <span class="small secondary">vs ${fmt.frac(bh.return, 1)}</span>`),
    stat("Sharpe", `${fmt.signed(f.sharpe)} <span class="small secondary">vs ${fmt.signed(bh.sharpe)}</span>`),
    stat("Worst loss", `${fmt.frac(f.max_dd, 1, false)} <span class="small secondary">vs ${fmt.frac(bh.max_dd, 1, false)}</span>`),
    stat("Position changes", `${fmt.int(f.position_changes)} <span class="small secondary">in ${fmt.int(f.decisions)} hours</span>`),
    stat("Held at the end", esc(f.last_action === "LONG" ? "Long" : f.last_action === "SHORT" ? "Short" : "Cash")),
  ].join("");
  $("#finalTable").innerHTML = `<thead><tr><th>Against</th><th class="n">Its return</th><th class="n">Its Sharpe</th><th class="n">p ${info(TIPS.p, "p-value")}</th></tr></thead><tbody>`
    + f.rivals.map((r) => `<tr><td>${esc(r.key === "trend_long_short" ? "SMA200 rule, long/short" : r.label)}</td>
      <td class="n">${fmt.frac(r.return, 1)}</td><td class="n">${fmt.signed(r.sharpe)}</td><td class="n">${fmt.prob(r.p_value)}</td></tr>`).join("") + "</tbody>";
}

/* ------------------------------------------------------------------ 1. right now */
function renderNow(d) {
  const data = d.data, now = d.now;
  $("#nowPriceTime").textContent = fmt.dateTime(data.last);
  $("#nowPrice").textContent = fmt.usd(data.last_price);
  $("#nowChange").textContent = data.change_24h_pct == null ? "" : `${fmt.pct(data.change_24h_pct)} in 24 hours`;
  if (!now) {  // say what is missing: an older server sends no "now" at all
    $("#nowAgent").textContent = "Multi-agent trader now · 4-hour candles";
    $("#nowPosition").textContent = "No current view";
    $("#nowWhy").textContent = "Missing: " + (d.now_missing
      || ("now" in d ? "the server sent no reason" : "this server runs older code than the page: restart it"));
    return;
  }
  const tip = `Code name: ${now.team}. Decided at the close of the ${fmt.dateTime(now.time)} candle.`;
  $("#nowAgent").innerHTML = `Multi-agent trader now · 4-hour candles · ${esc(now.team_label)} ${info(tip, "About this agent")}`;
  $("#nowPosition").innerHTML = `<span class="chip">${esc(now.rating)}</span><span>holds ${fmt.share(now.btc_share)} in Bitcoin</span>`;
  $("#nowWhy").textContent = "Why: " + now.why;
}

/* ------------------------------------------------------------------ 2. the verdict */
function verdictCard(r) {
  return `<article class="card verdict">
    <p class="status-line">${mark(r.passed, r.passed ? "Passes" : "Fails")}<span class="secondary">· ${CANDLE[r.interval]} candles</span></p>
    <p class="team">${esc(r.team_label)} ${info(`Code name: ${r.team}`, "Team")}</p>
    <p>${esc(r.headline)}</p>
    <p class="numbers">Sharpe ${fmt.signed(r.agent_sharpe)} vs buy-and-hold ${fmt.signed(r.bh_sharpe)} · ${fmt.int(r.trades)} trades</p>
  </article>`;
}

function renderVerdict(ev) {
  const rows = ev.verdict || [];
  $("#criterionInfo").innerHTML = info(TIPS.criterion, "Business criterion");
  $("#headline").textContent = $("#headlineDetail").textContent = $("#verdicts").innerHTML = "";
  if (ev.error) throw serverError(ev.error);  // the server could not read the results: shown as a section error
  if (!rows.length) {
    $("#headline").textContent = "No evaluation results yet.";
    $("#headlineDetail").textContent = "Run python scripts/run_agent_evaluation.py all.";
    return;
  }
  $("#headline").textContent = ev.headline.title;
  $("#headlineDetail").textContent = ev.headline.detail;
  $("#verdicts").innerHTML = rows.map(verdictCard).join("");
}

/* ------------------------------------------------------------------ 3. how it compares */
const COMPARE = {
  sharpe: { agent: "agent_sharpe", bh: "bh_sharpe", sma: "sma_sharpe", format: (v) => fmt.signed(v) },
  drawdown: { agent: "agent_max_dd", bh: "bh_max_dd", sma: "sma_max_dd", format: (v) => fmt.frac(v, 0, false) },
};

/* The candle size, and under the one that passes the criterion "✓ passes": in words, not by colour alone. */
function compareCategory(r) {
  return r.passed ? [CANDLE[r.interval], "✓ passes"] : CANDLE[r.interval];
}

/* A series with no value at all (results written by an older evaluation) is named under its chart, not left out
   silently: the legend would otherwise promise bars that never appear. */
function missingNote(id, series) {
  const missing = series.filter((s) => s.data.every((v) => v === null || v === undefined)).map((s) => s.label);
  const note = $(`#${id}Missing`);
  note.hidden = !missing.length;
  note.textContent = missing.length ? `No ${missing.join(" or ")} values in the results files: rerun make agent.` : "";
}

function renderCompareCharts(rows) {
  const c = palette();
  const categories = rows.map(compareCategory);
  const series = (metric) => SERIES.map((s) => ({ label: s.label, color: c[s.color], dashed: s.dashed, data: rows.map((r) => r[COMPARE[metric][s.key]] ?? null) }));
  for (const [id, metric, opts] of [["sharpeBars", "sharpe", {}], ["drawdownBars", "drawdown", { max: 0 }]]) {
    const s = series(metric);
    groupedBars(id, categories, s, COMPARE[metric].format, opts);
    missingNote(id, s);
  }
}

function renderCompareTable(rows) {
  const group = (title, metric) => `<tr class="group"><td colspan="4">${title}</td></tr>` + rows.map((r) =>
    `<tr><td>${CANDLE[r.interval]}</td>${SERIES.map((s) => `<td class="n">${COMPARE[metric].format(r[COMPARE[metric][s.key]])}</td>`).join("")}</tr>`).join("");
  $("#compareTable").innerHTML = `<thead><tr><th>Candles</th>${SERIES.map((s) => `<th class="n">${s.label}</th>`).join("")}</tr></thead>
    <tbody>${group("Sharpe ratio (higher is better)", "sharpe")}${group("Worst loss (closer to 0 is better)", "drawdown")}</tbody>`;
}

function renderCompare(ev) {
  const rows = ev.verdict || [];
  if (ev.test_window) $("#compareSub").textContent = `${fmt.range(ev.test_window[0], ev.test_window[1])} · after 0.1% fees · each trade fills at the decision price`;
  $("#sharpeInfo").innerHTML = info(TIPS.sharpe, "Sharpe ratio");
  $("#smaInfo").innerHTML = info(TIPS.sma, "SMA200 rule");
  renderCompareTable(rows);
  if (rows.length) renderCompareCharts(rows);
}

function showCompareView() {
  const table = $("#viewTable").checked;
  $("#compareCharts").hidden = table;
  $("#compareTableWrap").hidden = !table;
}

/* ------------------------------------------------------------------ details */
function renderFullTable(ev) {
  const rows = ev.verdict || [];
  if (ev.development) $("#fullSub").textContent = `teams chosen on ${fmt.range(ev.development[0], ev.development[1])} only`;
  $("#fullTable").innerHTML = !rows.length ? "" : `<thead><tr><th>Candles</th><th class="n">Agent Sharpe</th>
      <th class="n">p ${info(TIPS.p, "p-value")}</th><th class="n">Prob. Sharpe ${info(TIPS.psr, "Probabilistic Sharpe")}</th><th>Result</th></tr></thead><tbody>` +
    rows.map((r) => `<tr><td>${CANDLE[r.interval]}</td>
      <td class="n">${fmt.signed(r.agent_sharpe)}<span class="line2">late fill ${fmt.signed(r.next_candle_sharpe)}</span></td>
      <td class="n">${fmt.prob(r.p_value)}</td><td class="n">${fmt.prob(r.psr)}</td>
      <td>${mark(r.passed, r.passed ? "Pass" : "Fail")}</td></tr>`).join("") + "</tbody>";
}

function renderForward(ev) {
  const fwd = ev.forward || [];
  $("#forwardSub").textContent = fwd.length ? `${fmt.range(fwd[0].start, fwd[0].end)} · settings frozen first` : "Not run yet";
  $("#forwardTable").innerHTML = !fwd.length ? "" : `<thead><tr><th>Candles</th><th class="n">Agent</th><th class="n">Buy-and-hold</th>
      <th class="n">SMA200 rule</th><th class="n">Cash</th></tr></thead><tbody>` +
    fwd.map((r) => `<tr><td>${CANDLE[r.interval]}</td><td class="n">${fmt.frac(r.agent_return)}</td><td class="n">${fmt.frac(r.bh_return)}</td>
      <td class="n">${fmt.frac(r.sma_return)}</td><td class="n">${fmt.frac(r.cash_return)}</td></tr>`).join("") + "</tbody>";
  $("#forwardNote").textContent = ev.forward_note ? `Return over the period. ${ev.forward_note}` : "";
}

function renderTestWallet(ev) {
  const c = palette(), curves = ev.test_curves_4h || {};
  makeChart("testWallet", {
    type: "line",
    data: { datasets: [
      { label: "Agent", data: xy(curves.agent), borderColor: c.s1, order: 1 },
      { label: "Buy-and-hold", data: xy(curves.bh), borderColor: c.s2, order: 2 },
      { label: "SMA200 rule", data: xy(curves.sma), borderColor: c.s3, borderDash: [6, 4], order: 3 },
    ] },
    options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: { x: timeScale("month"), y: valueScale({ ticks: usdAxis }) },
      plugins: { tooltip: { callbacks: { title: timeTitle(true), label: (it) => ` ${it.dataset.label}: ${fmt.usd(it.parsed.y)}` } } } },
  });
}

function renderReplays(d) {
  const rows = d.backtests || [];
  $("#replayTable").innerHTML = `<thead><tr><th>Period</th><th>Candles</th><th class="n">Agent</th><th class="n">Buy-and-hold</th><th class="n">Trades</th></tr></thead><tbody>` +
    rows.map((b) => `<tr><td>${esc(b.period)}<span class="line2">${fmt.range(b.from, b.to)}</span></td>
      <td>${CANDLE[b.interval]} ${info(`${b.team_label} (${b.team}) · Sharpe ${fmt.signed(b.agent_sharpe)} vs ${fmt.signed(b.bh_sharpe)} · worst loss ${fmt.pct(b.max_dd_pct, 1, false)}`, "Replay details")}</td>
      <td class="n">${fmt.pct(b.agent_pct)}</td><td class="n">${fmt.pct(b.bh_pct)}</td><td class="n">${fmt.int(b.trades)}</td></tr>`).join("") + "</tbody>";
  $("#builtAt").textContent = `Replayed ${fmt.ago(d.built_at)} on data up to ${fmt.dateTime(d.data.last)}; rebuilt after every data sync.`;
}

function renderAnalystsNow(d) {
  const state = d.agent_now;
  $("#analystsSub").textContent = state ? `4-hour agent · ${fmt.dateTime(state.timestamp)}` : "";
  $("#analystsNow").innerHTML = state ? state.reports.map(analystRow).join("")
    : `<p class="secondary">No current view: ${esc(d.now_missing || "the server sent none")}.</p>`;
}

function renderPriceHistory(d) {
  const c = palette(), data = d.data;
  const last = d.price.length ? d.price[d.price.length - 1].t : data.snapshot_end;
  makeChart("priceHistory", {
    type: "line",
    data: { datasets: [{ label: "Close", data: xy(d.price), borderColor: c.s1 }] },
    options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: { x: timeScale("year"), y: valueScale({ type: "logarithmic", ticks: { callback: (v) =>
        [1000, 3000, 10000, 30000, 100000].includes(Number(v)) ? fmt.usd(v) : "" } }) },
      plugins: { tooltip: { callbacks: { title: timeTitle(false), label: (it) => ` Close ${fmt.usd(it.parsed.y)}` } },
        bands: { items: [{ from: data.snapshot_end, to: last, label: "new" }] } } },
  });
}

function renderFearGreed(d) {
  const c = palette(), fg = d.fear_greed || [];
  $("#fgEmpty").hidden = fg.length > 0;
  makeChart("fearGreed", {
    type: "line",
    data: { datasets: [{ label: "Fear & Greed", data: xy(fg.slice(-730)), borderColor: c.s1 }] },
    options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: { x: timeScale("month"), y: valueScale({ min: 0, max: 100 }) },
      plugins: { tooltip: { callbacks: { title: timeTitle(false), label: (it) => ` Fear & Greed: ${it.parsed.y}` } },
        bands: { items: [{ yFrom: 0, yTo: 25, label: "Extreme fear" }, { yFrom: 75, yTo: 100, label: "Extreme greed" }] } } },
  });
}

function renderOverview(d) {
  const ev = d.evaluation || {};
  renderFinalPickSections(ev);
  renderSection("the agent's current view", "#nowPosition", () => renderNow(d));
  renderSection("the verdict", "#verdicts", () => renderVerdict(ev));
  renderSection("the comparison", "#compareCharts", () => { if (ev.error) throw serverError(ev.error); renderCompare(ev); });
  renderSection("the full results", "#fullTable", () => renderFullTable(ev));
  renderSection("the forward test", "#forwardTable", () => renderForward(ev));
  renderSection("the test-window wallets", "#testWallet", () => renderTestWallet(ev));
  renderSection("the recent replays", "#replayTable", () => renderReplays(d));
  renderSection("the analysts' views", "#analystsNow", () => renderAnalystsNow(d));
  renderSection("the price history", "#priceHistory", () => renderPriceHistory(d));
  renderSection("the Fear & Greed index", "#fearGreed", () => renderFearGreed(d));
}

/* ------------------------------------------------------------------ analyst row (also used by the pipeline) */
function scorebar(score) {
  const step = Math.round(Math.min(Math.abs(score), 1) * 5);  // 0..5 → width class w0..w5 (half the bar = |score| 1)
  return `<div class="scorebar" aria-hidden="true"><span class="w${step} ${score >= 0 ? "pos" : "neg"}"></span></div>`;
}

function evidenceItem(e) {
  const rebutted = e.discounted < 1 ? `, rebutted ×${e.discounted.toFixed(2)}` : "";
  return `<li>${e.direction > 0 ? "▲" : "▼"} ${esc(e.text)} <span class="muted">(strength ${e.strength.toFixed(2)}${rebutted})</span></li>`;
}

function analystRow(r) {
  const abstains = r.confidence === 0;
  const detail = abstains ? "abstains" : `confidence ${fmt.share(r.confidence)} · weight ×${r.weight.toFixed(2)}`;
  return `<div class="analyst">
    <span class="name">${esc(ANALYSTS[r.analyst] || r.title)}</span>${scorebar(r.score)}<span class="num">${fmt.signed(r.score)}</span>
    <span class="summary">${detail} · ${esc(r.summary)}</span>
    ${r.evidence.length ? `<details><summary>${r.evidence.length} argument${r.evidence.length > 1 ? "s" : ""}</summary><ul>${r.evidence.map(evidenceItem).join("")}</ul></details>` : ""}
  </div>`;
}

/* Agent trading tab: controls → wallet line → the price chart (focal) → the decision timeline.
   Records stream from /api/session/state; a decision's full pipeline is fetched when it is opened. */
"use strict";

const T = { records: [], history: [], next: 0, polling: null, mode: "replay", interval: "4h", lastRating: null,
  latestPrice: null, liveAllowed: true };
const PRICE_SERIES = ["price", "stop", "buy", "sell", "before"];  // liveChart's datasets, in order: the legend's data-series
const MAX_TIMELINE = 500;
const withTime = () => T.mode === "live" || T.interval !== "1D";
const INTERVALS = {
  replay: [["4h", "4-hour (recommended)"], ["1D", "1-day"], ["1h", "1-hour (+ quant model)"]],
  live: [["1m", "1-minute"], ["5m", "5-minute"], ["15m", "15-minute"], ["1h", "1-hour (+ quant model)"], ["4h", "4-hour"]],
};
const RATING_ZONES = [
  { yFrom: 0.4, yTo: 1, label: "Buy" }, { yFrom: 0.15, yTo: 0.4, label: "Overweight" },
  { yFrom: -0.4, yTo: -0.15, label: "Underweight" }, { yFrom: -1, yTo: -0.4, label: "Sell" },
];
const selectedMode = () => $('input[name="mode"]:checked').value;

/* ------------------------------------------------------------------ charts */
function lineChart(id, datasets, yScale, label) {
  return makeChart(id, {
    type: "line",
    data: { datasets },
    options: { maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      scales: { x: timeScale(T.mode === "replay" && T.interval === "1D" ? "month" : undefined), y: yScale },
      plugins: { tooltip: { callbacks: { title: timeTitle(withTime()), label } } } },
  });
}

function buildPriceChart() {
  const c = palette();
  const marker = (label, rotation) => ({ label, type: "scatter", data: [], pointStyle: "triangle", rotation,
    pointRadius: 8, pointHoverRadius: 10, backgroundColor: c.ink, borderColor: c.surface, borderWidth: 2 });
  const chart = lineChart("liveChart", [
    { label: "Price", data: [], borderColor: c.s1, order: 3 },
    { label: "Stop-loss", data: [], borderColor: c.muted, borderDash: [5, 4], borderWidth: 1.5, order: 4 },
    { ...marker("Buy", 0), order: 1 },
    { ...marker("Sell", 180), order: 2 },
    { label: "Before the session", data: [], borderColor: c.muted, borderWidth: 1.5, order: 5 },
  ], valueScale({ ticks: usdAxis }), (it) => ` ${it.dataset.label}: ${fmt.usd(it.parsed.y)}`);
  chart.options.interaction = { mode: "nearest", axis: "x", intersect: false };
}

function rebuildTradingCharts(keepData) {
  const c = palette();
  buildPriceChart();
  lineChart("walletChart", [
    { label: "Agent", data: [], borderColor: c.s1 }, { label: "Buy-and-hold", data: [], borderColor: c.s2 },
  ], valueScale({ ticks: usdAxis }), (it) => ` ${it.dataset.label}: ${fmt.usd(it.parsed.y, 2)}`);
  const conviction = lineChart("convictionChart", [
    { label: "Smoothed", data: [], borderColor: c.s1 }, { label: "Per candle", data: [], borderColor: c.muted, borderWidth: 1 },
  ], valueScale({ min: -1, max: 1 }), (it) => ` ${it.dataset.label}: ${fmt.signed(it.parsed.y)}`);
  conviction.options.plugins.bands = { items: RATING_ZONES };
  lineChart("exposureChart", [
    { label: "BTC share", data: [], borderColor: c.s1, stepped: true },
  ], valueScale({ min: 0, max: 1, ticks: { callback: (v) => fmt.share(v) } }), (it) => ` BTC share ${fmt.share(it.parsed.y)}`);
  makeChart("memoryChart", {
    type: "bar",
    data: { labels: [], datasets: [{ label: "Hit rate", data: [], backgroundColor: c.s1, borderRadius: 4, borderSkipped: "start" }] },
    options: { indexAxis: "y", maintainAspectRatio: false,
      scales: { x: valueScale({ min: 0.3, max: 0.7, ticks: { callback: (v) => fmt.share(v) } }), y: { grid: { display: false } } },
      plugins: { tooltip: { callbacks: { label: (it) => ` Hit rate ${fmt.share(it.parsed.x)}` } } } },
  });
  if (keepData) {
    const recs = T.records;
    T.records = [];
    clearTimeline();
    addRecords(recs);
    setHistory(T.history);
  }
}

function setHistory(h) {
  T.history = h || [];
  if (!charts.liveChart) return;
  charts.liveChart.data.datasets[4].data = T.history.map((p) => ({ x: p.timestamp, y: p.price }));
  charts.liveChart.update("none");
  syncPriceLegend();
}

/* The price chart's legend lists only what the chart draws (no "Stop-loss" or "▲ Buy" before any). */
function syncPriceLegend() {
  const sets = charts.liveChart.data.datasets;
  PRICE_SERIES.forEach((name, i) => {
    const el = $(`#priceLegend [data-series="${name}"]`);
    if (el) el.hidden = !sets[i].data.some((p) => p.y !== null && p.y !== undefined);
  });
}

/* No session on screen yet: no records, nothing polling. */
const idle = () => T.next === 0 && !T.polling && !T.records.length;

/* Before Start: the stored price the chosen session would start from, as the grey line, and the latest price. */
let previewSeq = 0;  // only the newest preview request may draw: an older one can answer last
const PREVIEW_RETRY_MS = 3000;  // a fresh server may still be seeding its data (503)

async function loadPreview() {
  const seq = ++previewSeq;
  const mode = selectedMode(), interval = $("#interval").value, period = $("#period").value;
  let h;
  try {
    h = await getJSON(`/api/market/history?mode=${mode}&interval=${encodeURIComponent(interval)}&period=${encodeURIComponent(period)}`);
  } catch (e) {
    if (seq !== previewSeq) return;
    $("#liveEmpty").textContent = "Couldn't load the stored price (" + e.message + "): retrying. Press Start to watch the agent trade.";
    setTimeout(() => { if (seq === previewSeq && idle()) loadPreview(); }, PREVIEW_RETRY_MS);
    return;
  }
  if (seq !== previewSeq) return;
  $("#liveEmpty").textContent = "Press Start to watch the agent trade";
  T.latestPrice = h.last_price;
  if (!idle()) return;  // a session started meanwhile: its chart wins
  Object.assign(T, { mode, interval: h.interval });
  rebuildTradingCharts(false);
  setHistory(h.prices);
  renderIdleStats();
}

function addRecords(recs) {
  if (!recs.length) return;
  $("#liveEmpty").hidden = true;
  const lc = charts.liveChart.data.datasets, wc = charts.walletChart.data.datasets;
  const cc = charts.convictionChart.data.datasets, ec = charts.exposureChart.data.datasets[0];
  for (const r of recs) {
    T.records.push(r);
    const at = (y) => ({ x: r.timestamp, y });
    lc[0].data.push(at(r.price));
    lc[1].data.push(at(r.stop_loss ?? null));
    if (r.action === "BUY") lc[2].data.push(at(r.price));
    if (r.action === "SELL") lc[3].data.push(at(r.price));
    wc[0].data.push(at(r.equity));
    wc[1].data.push(at(r.bh_equity));
    ec.data.push(at(r.exposure));
    if (r.is_decision) {
      cc[0].data.push(at(r.smoothed));
      cc[1].data.push(at(r.conviction));
    }
  }
  for (const id of ["liveChart", "walletChart", "convictionChart", "exposureChart"]) charts[id].update("none");
  syncPriceLegend();
  addToTimeline(recs);
}

/* ------------------------------------------------------------------ decision timeline */
function clearTimeline() {
  T.lastRating = null;
  $("#timeline").innerHTML = `<li class="muted" id="timelineEmpty">No decision yet.</li>`;
}

function timelineItem(r) {
  const what = r.is_decision ? `<span class="chip">${esc(r.rating)}</span>` : `<span class="secondary">between candles</span>`;
  const shares = r.previous != null && r.previous !== r.exposure ? `${fmt.share(r.previous)} → ${fmt.share(r.exposure)}` : fmt.share(r.exposure);
  /* A candle that neither trades nor changes the rating is routine: hidden unless "Every candle" is chosen. */
  const routine = r.action === "HOLD" && r.is_decision && r.rating === T.lastRating;
  if (r.is_decision) T.lastRating = r.rating;
  const cells = `<span class="num">${withTime() ? fmt.dateTime(r.timestamp) : fmt.date(r.timestamp)}</span>
      ${what}<span class="action">${esc(r.action)}</span><span class="num">BTC ${shares}</span><span class="reason">${esc(r.reason)}</span>`;
  if (!r.is_decision) return `<li><div class="tl-head static">${cells}</div></li>`;
  return `<li${routine ? ' class="routine"' : ""}><button type="button" class="tl-head" data-i="${r.i}" aria-expanded="false">${cells}</button>
    <div class="tl-body" hidden></div></li>`;
}

function addToTimeline(recs) {
  const items = recs.filter((r) => r.is_decision || r.action !== "HOLD");
  if (!items.length) return;
  const empty = $("#timelineEmpty");
  if (empty) empty.remove();
  $("#timeline").insertAdjacentHTML("afterbegin", items.map(timelineItem).reverse().join(""));
  const list = $("#timeline");
  while (list.children.length > MAX_TIMELINE) {
    const routine = list.querySelectorAll("li.routine");
    (routine.length ? routine[routine.length - 1] : list.lastElementChild).remove();
  }
}

async function toggleDecision(head) {
  const body = head.nextElementSibling;
  const open = head.getAttribute("aria-expanded") === "true";
  head.setAttribute("aria-expanded", String(!open));
  body.hidden = open;
  if (open || body.dataset.loaded) return;
  body.innerHTML = `<p class="secondary">Loading the decision…</p>`;
  try {
    body.innerHTML = renderPipeline(await getJSON("/api/session/step/" + head.dataset.i));
    body.dataset.loaded = "1";
  } catch (e) {
    body.innerHTML = `<p class="secondary">This decision is no longer stored: only the latest 600 are kept.</p>`;
  }
}

/* ------------------------------------------------------------------ one decision's pipeline */
function debateStage(p) {
  const rounds = Math.max(...p.debate.map((t) => t.round));
  return `<div class="stage"><h3><span>2 · Bull vs. bear debate</span><span class="small secondary">${rounds} round${rounds > 1 ? "s" : ""}</span></h3>
    ${p.debate.map((t) => `<p class="turn ${t.speaker.startsWith("Bull") ? "bull" : "bear"}"><b>${esc(t.speaker)} · round ${t.round}</b>${esc(t.text)}</p>`).join("")}
    <p>Research manager: bull ${p.bull_strength.toFixed(2)} vs bear ${p.bear_strength.toFixed(2)} → <span class="chip">${esc(p.rating)}</span></p>
    <p class="small secondary">${esc(p.rationale)}</p></div>`;
}

function traderStage(tp) {
  return `<div class="stage"><h3>3 · Trader</h3>
    <dl class="kv"><dt>Proposal</dt><dd><b>${esc(tp.action)}</b></dd><dt>BTC share</dt><dd>${fmt.share(tp.current_exposure)} → ${fmt.share(tp.target_exposure)}</dd>
      <dt>Entry</dt><dd>${fmt.usd(tp.entry_price)}</dd><dt>Stop-loss</dt><dd>${tp.stop_loss ? fmt.usd(tp.stop_loss) : DASH}</dd>
      <dt>Take-profit</dt><dd>${tp.take_profit ? fmt.usd(tp.take_profit) : DASH}</dd></dl>
    <p class="small secondary">${esc(tp.reasoning)}</p></div>`;
}

function riskStage(views) {
  const last = Math.max(...views.map((v) => v.round));
  return `<div class="stage"><h3><span>4 · Risk team</span><span class="small secondary">${last} round${last > 1 ? "s" : ""}</span></h3>
    ${views.map((v) => `<p class="small"><b>${esc(v.speaker)}${last > 1 ? ` · round ${v.round}` : ""}: ${fmt.share(v.target_exposure)}</b><br><span class="secondary">${esc(v.argument)}</span></p>`).join("")}</div>`;
}

function managerStage(d) {
  return `<div class="stage"><h3>5 · Portfolio manager</h3>
    <p><span class="action">${esc(d.action)}</span> · BTC share ${fmt.share(d.previous_exposure)} → ${fmt.share(d.target_exposure)} · ${d.approved ? "approved" : "no change"}</p>
    <ul class="plain-list">${d.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></div>`;
}

function renderPipeline(s) {
  return `<div class="pipeline">
    <div class="stage wide"><h3><span>1 · Analysts</span><span class="small secondary">${s.reports.length} analysts</span></h3>
      <div class="analysts">${s.reports.map(analystRow).join("")}</div></div>
    ${debateStage(s.plan)}${traderStage(s.proposal)}${riskStage(s.risk_views)}${managerStage(s.decision)}</div>`;
}

/* ------------------------------------------------------------------ wallet line and status */
function stat(label, value) { return `<div class="stat"><span class="label">${label}</span><span class="value">${value}</span></div>`; }

const NOT_YET = `<span class="muted" title="Starts with the session">—</span>`;

/* Before a session: the starting wallet and today's price are known; the rest has not happened yet. */
function renderIdleStats(wallet = parseFloat($("#cash").value)) {
  $("#tradeStats").innerHTML = [
    stat("Wallet", wallet > 0 ? fmt.usd(wallet, 2) : NOT_YET),
    stat("vs. buy-and-hold", NOT_YET),
    stat("BTC share", NOT_YET),
    stat("Bitcoin price", T.latestPrice == null ? NOT_YET : fmt.usd(T.latestPrice)),
    stat("Trades", NOT_YET),
    stat("Worst loss", NOT_YET),
  ].join("");
}

function renderStats(s) {
  if (!s) return;
  if (!T.records.length && !s.n_trades) { renderIdleStats(s.equity); return; }  // still preparing: its own wallet
  const vsHold = s.vs_bh_pct ? mark(s.vs_bh_pct > 0, fmt.pct(s.vs_bh_pct, 2)) : fmt.pct(0, 2, false);
  $("#tradeStats").innerHTML = [
    stat("Wallet", fmt.usd(s.equity, 2)),
    stat("vs. buy-and-hold", vsHold),
    stat("BTC share", fmt.share(s.exposure)),
    stat("Bitcoin price", fmt.usd(s.price ?? T.latestPrice)),
    stat("Trades", `${fmt.int(s.n_trades)} <span class="small secondary">fees ${fmt.usd(s.fees_paid, 2)}</span>`),
    stat("Worst loss", fmt.pct(s.max_drawdown_pct, 1, false)),
  ].join("");
}

function renderMemory(summary) {
  const hr = summary.hit_rates || {};
  const keys = Object.keys(hr).filter((k) => hr[k].calls >= 1).sort((a, b) => hr[b].hit_rate - hr[a].hit_rate);
  const ch = charts.memoryChart;
  ch.data.labels = keys.map((k) => `${ANALYSTS[k] || k} (${hr[k].hits}/${hr[k].calls})`);
  ch.data.datasets[0].data = keys.map((k) => hr[k].hit_rate);
  ch.update("none");
  $("#lessons").innerHTML = (summary.lessons || []).map((l) => `<li>${esc(l)}</li>`).join("") ||
    `<li class="muted">Lessons appear once decisions start to settle.</li>`;
}

function setStatus(st) {
  const pill = $("#statusPill");
  pill.textContent = st.status;
  pill.className = "run-pill " + st.status;
  const offline = st.status === "error" && st.mode === "live";
  $("#statusMsg").textContent = (st.message || "") + (offline ? " Binance may be unreachable: switch to Replay, which runs on stored data." : "");
  const running = st.status === "running" || st.status === "starting";
  $("#startBtn").disabled = running;
  $("#stopBtn").disabled = !running;
  const showProgress = st.mode === "replay" && st.total_steps;
  $("#progressWrap").hidden = !showProgress;
  if (showProgress) $("#progressBar").style.width = (100 * st.next_index / st.total_steps).toFixed(1) + "%";
  $("#notes").innerHTML = (st.notes || []).map((n) => `<p>${esc(n)}</p>`).join("");
}

let inFlight = false;
async function poll() {
  if (inFlight) return;
  inFlight = true;
  try {
    const st = await getJSON("/api/session/state?since=" + T.next);
    if (st.status === "idle") {  /* no session for this tab: never started, or closed to make room for another visitor */
      stopPolling();
      if (T.next > 0) setStatus({ status: "idle", message: "This session was closed to make room for another visitor. Start a new one." });
      return;
    }
    if (T.next === 0 && st.history && st.history.length) setHistory(st.history);
    addRecords(st.records || []);
    T.next = st.next_index ?? T.next;
    renderStats(st.summary);
    renderMemory(st.summary);
    setStatus(st);
    if (["finished", "stopped", "error"].includes(st.status) && !(st.records || []).length) stopPolling();
  } catch (e) {
    $("#statusMsg").textContent = "Lost the connection to the dashboard server…";
  } finally { inFlight = false; }
}
function startPolling() { stopPolling(); T.polling = setInterval(poll, 600); poll(); }
function stopPolling() { if (T.polling) clearInterval(T.polling); T.polling = null; }

/* ------------------------------------------------------------------ controls */
function syncControls() {
  if (!T.liveAllowed && $("#modeLive").checked) $("#modeReplay").checked = true;
  const mode = selectedMode(), prev = $("#interval").value;
  $("#interval").innerHTML = INTERVALS[mode].map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  $("#interval").value = INTERVALS[mode].some(([v]) => v === prev) ? prev : mode === "live" ? "5m" : "4h";
  $("#periodField").hidden = mode === "live";
  $("#speedField").hidden = mode === "live";
  const iv = $("#interval").value, team = defaultTeams[iv];
  if (team && iv !== lastTeamInterval) {  /* a new candle size starts from its team; ticks made since are kept */
    $$("#analystChecks input").forEach((el) => { el.checked = team.analysts.includes(el.value); });
    lastTeamInterval = iv;
  }
  renderNewsNote();
  $("#presetHint").textContent = [
    team ? (team.selected ? `Ticked: the team selected for this candle size (${team.label}).` : `Ticked: ${team.label} (no team was selected for this candle size).`) : "",
    ["1m", "5m", "15m", "1h"].includes(iv) ? "Short candles flip often: in the backtests, 1-hour candles lost to fees." : "",
    iv !== "1h" ? "The quant analyst abstains: its model is trained on 1-hour candles." : "",
  ].filter(Boolean).join(" ");
  if (idle()) loadPreview();
}

/* A read-only demo (BTC_ALLOW_SYNC=0) runs Replay only: Live is shown, disabled, with the reason on hover. */
function disableLive(reason) {
  T.liveAllowed = false;
  const input = $("#modeLive"), label = $('label[for="modeLive"]');
  input.disabled = true;
  label.title = reason;
  label.setAttribute("aria-disabled", "true");
  label.insertAdjacentHTML("beforeend", `<span class="visually-hidden"> (${esc(reason)})</span>`);
}

/* The news analyst reads cached daily scores: say which, and when they stop, before a session starts. */
let sessionNews = null;
let defaultTeams = {}, lastTeamInterval = null;  /* interval -> {team, label, analysts, selected}, from the API */
function renderNewsNote() {
  const on = !!$('#analystChecks input[value="news"]:checked');
  const n = sessionNews && sessionNews[$("#interval").value], el = $("#newsNote");
  el.hidden = !on || !n;
  if (!n) return;
  el.innerHTML = !n.last_day ? `<span class="stale">No news scores cached:</span> the news analyst abstains on every candle.`
    : n.stale ? `News analyst: ${esc(n.scorer)} scores up to ${fmt.date(n.last_day)}. <span class="stale">Stale</span>, so it abstains on later candles.`
      : `News analyst: ${esc(n.scorer)} scores up to ${fmt.date(n.last_day)}.`;
}

function sessionRequest() {
  return {
    mode: selectedMode(), interval: $("#interval").value, period: $("#period").value,
    speed: parseFloat($("#speed").value), initial_cash: parseFloat($("#cash").value) || 1000,
    risk_profile: $("#riskProfile").value, analysts: $$("#analystChecks input:checked").map((x) => x.value),
    max_debate_rounds: parseInt($("#debateRounds").value, 10), max_risk_rounds: parseInt($("#riskRounds").value, 10),
  };
}

async function startSession() {
  const body = sessionRequest();
  if (!body.analysts.length) { setStatus({ status: "error", message: "Pick at least one analyst under More settings." }); return; }
  Object.assign(T, { mode: body.mode, interval: body.interval, records: [], history: [], next: 0 });
  clearTimeline();
  $("#liveEmpty").hidden = true;
  rebuildTradingCharts(false);
  setStatus({ status: "starting", message: body.mode === "live" ? "Connecting to Binance…" : "Preparing candles and indicators…" });
  try {
    await getJSON("/api/session/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) { setStatus({ status: "error", message: "Could not start: " + e.message }); return; }
  startPolling();
}

async function stopSession() {
  try { await getJSON("/api/session/stop", { method: "POST" }); } catch (e) { /* already stopped: poll shows the state */ }
  poll();
}

function initTrading() {
  $("#analystChecks").innerHTML = Object.entries(ANALYSTS).map(([k, v]) => `<label><input type="checkbox" value="${k}"> ${v}</label>`).join("");
  $("#modeInfo").innerHTML = info("Replay trades stored Binance candles and works offline. Live reads the real Binance price and decides each time a candle closes.", "Mode");
  $("#convictionInfo").innerHTML = info("Bull strength minus bear strength, from −1 to +1. The shaded bands are the rating thresholds.", "Balance");
  $$('input[name="mode"]').forEach((el) => el.addEventListener("change", syncControls));
  $("#interval").addEventListener("change", syncControls);
  $("#period").addEventListener("change", () => { if (idle()) loadPreview(); });
  $("#cash").addEventListener("input", () => { if (idle()) renderIdleStats(); });
  $("#analystChecks").addEventListener("change", renderNewsNote);
  $("#speed").addEventListener("input", (e) => { $("#speedVal").textContent = e.target.value; });
  $("#startBtn").addEventListener("click", startSession);
  $("#stopBtn").addEventListener("click", stopSession);
  $$('input[name="timelineView"]').forEach((el) => el.addEventListener("change", () =>
    $("#timeline").classList.toggle("changes-only", $("#tlChanges").checked)));
  $("#timeline").addEventListener("click", (e) => { const head = e.target.closest("button.tl-head"); if (head) toggleDecision(head); });
  getJSON("/api/agents/config").then((cfg) => {
    sessionNews = cfg.news || null;
    defaultTeams = cfg.default_teams || {};
    if (cfg.live_allowed === false) disableLive("Live mode runs locally; this demo uses Replay");
    syncControls();
  }).catch(() => {  /* no team list: start from every analyst except the quant, whose model is the costly one */
    $$("#analystChecks input").forEach((el) => { el.checked = el.value !== "quant"; });
    renderNewsNote();
  });
  rebuildTradingCharts(false);
  renderIdleStats();
  syncControls();
  /* A session started before a page reload keeps running on the server: pick it up. */
  getJSON("/api/session/state?since=0").then((st) => {
    if (st.status && st.status !== "idle") { T.mode = st.mode; T.interval = st.interval; rebuildTradingCharts(false); startPolling(); }
  }).catch(() => {});
}

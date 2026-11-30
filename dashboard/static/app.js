/* The page shell: tabs, theme and projector toggles, the header's data-status pill, then boot.
   Each tab's own code lives in overview.js and trading.js. */
"use strict";

/* ------------------------------------------------------------------ tabs */
function showTab(name) {
  const btn = $(`.tab[data-tab="${CSS.escape(name)}"]`);
  if (!btn) return false;
  $$(".tab").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
  return true;
}

function initTabs() {
  $$(".tab").forEach((btn) => btn.addEventListener("click", () => {
    showTab(btn.dataset.tab);
    history.replaceState(null, "", location.search + "#" + btn.dataset.tab);  // a link or a refresh reopens the same tab
  }));
  // An unknown hash (an old #figures link) keeps the Process tab and drops the hash, never a blank page.
  if (location.hash && !showTab(location.hash.slice(1))) history.replaceState(null, "", location.pathname + location.search);
}

/* ------------------------------------------------------------------ theme and projector */
function redrawCharts() {
  applyChartDefaults();
  if (overviewData) renderOverview(overviewData);
  redrawReplay();
  rebuildTradingCharts(true);
}

function initToggles() {
  const root = document.documentElement;
  $("#sizeToggle").setAttribute("aria-pressed", String(root.dataset.size === "large"));
  $("#themeToggle").addEventListener("click", () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    storePref("theme", root.dataset.theme);
    redrawCharts();
  });
  $("#sizeToggle").addEventListener("click", () => {
    root.dataset.size = root.dataset.size === "large" ? "normal" : "large";
    $("#sizeToggle").setAttribute("aria-pressed", String(root.dataset.size === "large"));
    storePref("size", root.dataset.size);
    redrawCharts();
  });
}

/* ------------------------------------------------------------------ data-status pill */
const FRESH_DOT = { ok: "ok", stale: "stale", off: "" };
let lastSeenCandle = null, dataStatus = null;

function freshItem(item) {
  const when = item.last ? (item.name === "Prices" ? fmt.dateTime(item.last) : fmt.date(item.last)) : "no data";
  return `<li><span class="dot ${FRESH_DOT[item.state]}"></span><span><b>${esc(item.name)}</b> · ${when}</span>
    <span class="note">${esc(item.note)}</span></li>`;
}

/* The pill's dot is the worst input state; the popover lists every input from the overview. */
function renderFreshness(d) {
  const items = d.freshness || [];
  $("#freshList").innerHTML = items.map(freshItem).join("");
  $("#newData").textContent = d.data.new_candles
    ? `${fmt.int(d.data.new_candles)} hourly candles added since the research snapshot ended (${fmt.date(d.data.snapshot_end)}).` : "";
  renderPill();
}

/* The pill's state, worst first. Red means something is broken; live sync being off is a setting, not an error. */
function pillState(st, stale) {
  const upTo = st.last_candle ? `data up to ${fmt.dateTime(st.last_candle)}` : "the stored snapshot";
  if (st.code_changed) return { dot: "err", text: "Restart the server",
    sync: "The dashboard's files changed after this server started: restart python -m dashboard to load them." };
  if (st.syncing) return { dot: "busy", text: "Syncing with Binance…", sync: "Syncing…" };
  const data = st.last_candle ? `Data up to ${fmt.dateTime(st.last_candle)}` : "Stored snapshot only";
  if (!st.ok) return { dot: "err", text: data,  // also with auto-sync off: a "Sync now" that failed
    sync: `Last sync failed ${fmt.ago(st.last_attempt)}: ${(st.error || "unknown error").slice(0, 140)}. Showing stored data; Replay still works.` };
  if (!st.auto_sync) return { dot: "off", text: "Snapshot data · live sync off",
    sync: `Live sync is off on this server: it shows ${upTo}. Replay works on all of it.` };
  return { dot: stale ? "stale" : "ok", text: data,
    sync: st.last_sync ? `Synced with Binance ${fmt.ago(st.last_sync)} · every ${Math.round(st.every_seconds / 60)} min.`
      : "Not synced with Binance in this session." };
}

/* The pill's colour in one plain sentence, e.g. why it is amber when only one input is behind. */
function pillTooltip(state, items) {
  const behind = items.filter((i) => i.state !== "ok");
  if (state.dot !== "stale" || !behind.length) return state.sync;
  const pricesOk = items.some((i) => i.name === "Prices" && i.state === "ok");
  return `Amber: ${behind.map((i) => `${i.name} is behind (${i.note.replace(/\.$/, "")})`).join("; ")}.`
    + (pricesOk ? " Prices are up to date, and the final pick's results are fixed files, so neither is affected." : "");
}

function renderPill() {
  const st = dataStatus;
  if (!st) return;
  const items = (overviewData && overviewData.freshness) || [];
  const state = pillState(st, items.some((i) => i.state !== "ok"));
  $("#dataDot").className = "dot " + state.dot;
  $("#dataText").textContent = state.text;
  $("#syncText").textContent = state.sync;
  $("#dataPill").title = pillTooltip(state, items);
  $("#restartBanner").hidden = !st.code_changed;
  $("#syncBtn").hidden = !st.sync_allowed;
  $("#syncBtn").disabled = !!st.syncing;
}

async function pollData() {
  try {
    dataStatus = await getJSON("/api/data/status");
    renderPill();
    if (lastSeenCandle && dataStatus.last_candle && dataStatus.last_candle !== lastSeenCandle) scheduleOverview(4000);
    lastSeenCandle = dataStatus.last_candle;
  } catch (e) {
    $("#dataDot").className = "dot err";
    $("#dataText").textContent = "Dashboard server unreachable";
  }
}

async function syncNow() {
  $("#dataDot").className = "dot busy";
  $("#syncText").textContent = "Syncing with Binance…";
  try { await getJSON("/api/data/sync", { method: "POST" }); }
  catch (e) { $("#syncText").textContent = "Sync failed: Binance may be unreachable. Stored data is still used."; }
  setTimeout(pollData, 1500);
}

function setPopover(open) {
  $("#dataPopover").hidden = !open;
  $("#dataPill").setAttribute("aria-expanded", String(open));
}

function initDataPill() {
  $("#dataPill").addEventListener("click", (e) => { e.stopPropagation(); setPopover($("#dataPopover").hidden); });
  $("#dataPopover").addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => setPopover(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setPopover(false); });
  $("#syncBtn").addEventListener("click", syncNow);
}

/* ------------------------------------------------------------------ boot */
applyChartDefaults();
renderProcess();
initTabs();
initToggles();
initDataPill();
initTrading();
$("#overviewRetry").addEventListener("click", retryOverview);
$("#multiRetry").addEventListener("click", retryOverview);
initFinalPickControls();
document.addEventListener("click", (e) => { if (e.target.closest("[data-retry]")) retryOverview(); });
$$('input[name="compareView"]').forEach((el) => el.addEventListener("change", showCompareView));
loadOverview();
pollData();
setInterval(pollData, 15000);

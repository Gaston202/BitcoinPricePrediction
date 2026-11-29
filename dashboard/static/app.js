/* The page shell: tabs, theme and projector toggles, the header's data-status pill, then boot.
   Each tab's own code lives in overview.js, trading.js and figures.js. */
"use strict";

/* ------------------------------------------------------------------ tabs */
function showTab(name) {
  const btn = $(`.tab[data-tab="${CSS.escape(name)}"]`);
  if (!btn) return;
  $$(".tab").forEach((b) => b.setAttribute("aria-selected", String(b === btn)));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
}

function initTabs() {
  $$(".tab").forEach((btn) => btn.addEventListener("click", () => {
    showTab(btn.dataset.tab);
    history.replaceState(null, "", location.search + "#" + btn.dataset.tab);  // a link or a refresh reopens the same tab
  }));
  if (location.hash) showTab(location.hash.slice(1));
}

/* ------------------------------------------------------------------ theme and projector */
function redrawCharts() {
  applyChartDefaults();
  if (overviewData) renderOverview(overviewData);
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

function renderPill() {
  const st = dataStatus;
  if (!st) return;
  const items = (overviewData && overviewData.freshness) || [];
  const stale = items.some((i) => i.state !== "ok");
  $("#dataDot").className = "dot " + (st.syncing ? "busy" : !st.ok ? "err" : stale ? "stale" : "ok");
  $("#dataText").textContent = st.syncing ? "Syncing with Binance…"
    : st.last_candle ? `Data up to ${fmt.dateTime(st.last_candle)}` : "Stored snapshot only";
  $("#syncText").textContent = st.syncing ? "Syncing…"
    : !st.ok ? `Binance unreachable (${fmt.ago(st.last_attempt)}): showing stored data. Replay still works.`
      : st.last_sync ? `Synced with Binance ${fmt.ago(st.last_sync)}${st.auto_sync ? ` · every ${Math.round(st.every_seconds / 60)} min` : ""}.`
        : "Not synced with Binance in this session.";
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
initTabs();
initToggles();
initDataPill();
initFigures();
initTrading();
$("#overviewRetry").addEventListener("click", retryOverview);
$$('input[name="compareView"]').forEach((el) => el.addEventListener("change", showCompareView));
loadOverview();
pollData();
setInterval(pollData, 15000);

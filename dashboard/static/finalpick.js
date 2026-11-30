/* The final pick's replay on the Overview: its cached hourly decisions, replayed in the browser. No model runs.
   It opens at the end, so the whole result shows at once; Play replays it hour by hour from the start. */
"use strict";

const FP_FPS = 20;  // frames per second while playing
const FP_MARKS = {  // how each position change is drawn on the price chart (colour: a palette key)
  LONG: { style: "triangle", rotation: 0, label: "Long", color: "s1" },
  SHORT: { style: "triangle", rotation: 180, label: "Short", color: "s2" },
  FLAT: { style: "circle", rotation: 0, label: "Cash", color: "muted" },
};

const DECIMATION = { enabled: true, algorithm: "lttb", samples: 900 };  // ~10,000 hourly points, smooth and fast
const fp = { data: null, points: null, pos: 0, timer: null, loading: null, shownChanges: -1 };

/* Load the replay once; a failed load can be retried. */
function initFinalPickReplay() {
  if (fp.loading) return fp.loading;
  fp.loading = getJSON("/api/final-pick/replay").then((d) => {
    fp.data = d;
    const ms = d.t.map((s) => s * 1000);
    fp.points = {
      agent: ms.map((x, i) => ({ x, y: d.agent[i] })),
      bh: ms.map((x, i) => ({ x, y: d.bh[i] })),
      close: ms.map((x, i) => ({ x, y: d.close[i] })),
    };
    fp.pos = ms.length;
    buildReplayCharts();
    renderReplay();
  }).catch((e) => {
    fp.loading = null;
    console.error("Overview: could not load the final-pick replay.", e);
    $("#fpNow").innerHTML = `<span class="section-error" role="alert">Couldn't load the replay (${esc(String(e.message).slice(0, 160))}) — `
      + `<button type="button" class="link" id="fpRetry">retry</button></span>`;
    $("#fpRetry").addEventListener("click", initFinalPickReplay);
  });
  return fp.loading;
}

const fpLength = () => fp.points.close.length;
const fpShown = () => Math.max(1, Math.floor(fp.pos));

/* The whole window's range as suggestions: the axis rounds them to its own ticks ($400 … $2,000), never "$1,966". */
function fixedRange(series) {
  const ys = series.flatMap((s) => s.map((p) => p.y));
  return { suggestedMin: Math.min(...ys), suggestedMax: Math.max(...ys) };
}

/* Both charts keep the whole window's axes from the first hour, so the lines grow instead of rescaling. */
function buildReplayCharts() {
  const c = palette(), p = fp.points;
  const x = { ...timeScale("month"), min: p.close[0].x, max: p.close[fpLength() - 1].x };
  const common = (y) => ({
    maintainAspectRatio: false, parsing: false, normalized: true,
    interaction: { mode: "nearest", axis: "x", intersect: false },
    scales: { x, y: valueScale({ ...y, ticks: usdAxis }) },
    plugins: { decimation: DECIMATION },
  });
  makeChart("finalWallet", {
    type: "line",
    data: { datasets: [
      { label: "LLM agent", data: [], borderColor: c.s1, order: 1 },
      { label: "Buy-and-hold", data: [], borderColor: c.s2, order: 2 },
    ] },
    options: { ...common(fixedRange([p.agent, p.bh])),
      plugins: { decimation: DECIMATION,
        tooltip: { callbacks: { title: timeTitle(true), label: (it) => ` ${it.dataset.label}: ${fmt.usd(it.parsed.y)}` } } } },
  });
  makeChart("fpPrice", {
    type: "line",
    data: { datasets: [
      { label: "BTC price", data: [], borderColor: c.muted, order: 2 },
      { label: "Position change", data: [], showLine: false, order: 1, pointRadius: large() ? 9 : 7, pointHoverRadius: 9,
        backgroundColor: c.s1, borderColor: c.surface, borderWidth: 2 },
    ] },
    options: { ...common(fixedRange([p.close])),
      plugins: { decimation: DECIMATION,
        tooltip: { filter: (it) => it.datasetIndex === 1, callbacks: { title: timeTitle(true),
          label: (it) => ` ${it.raw.change.from} → ${it.raw.change.to} at ${fmt.usd(it.parsed.y)}` } } } },
  });
}

function visibleChanges(n) {
  return fp.data.changes.filter((ch) => ch.i < n);
}

function renderReasons(changes) {
  if (changes.length === fp.shownChanges) return;  // the list only changes when a new position change is reached
  fp.shownChanges = changes.length;
  $("#fpCount").textContent = `${changes.length} of ${fp.data.changes.length}`;
  $("#fpReasons").innerHTML = changes.slice().reverse().map((ch) => `<li>
      <p class="fp-when"><b>${esc(FP_MARKS[ch.from].label)} → ${esc(FP_MARKS[ch.to].label)}</b>
        <span class="secondary">· ${fmt.dateTime(ch.t)} · BTC ${fmt.usd(ch.close)}</span></p>
      <p class="why">${esc(ch.reason)}</p></li>`).join("");
}

function renderReplay() {
  const n = fpShown(), p = fp.points, changes = visibleChanges(n);
  const wallet = charts.finalWallet, price = charts.fpPrice;
  wallet.data.datasets[0].data = p.agent.slice(0, n);
  wallet.data.datasets[1].data = p.bh.slice(0, n);
  price.data.datasets[0].data = p.close.slice(0, n);
  const marks = price.data.datasets[1];
  marks.data = changes.map((ch) => ({ x: p.close[ch.i].x, y: ch.close, change: { from: FP_MARKS[ch.from].label, to: FP_MARKS[ch.to].label } }));
  marks.pointStyle = changes.map((ch) => FP_MARKS[ch.to].style);
  marks.rotation = changes.map((ch) => FP_MARKS[ch.to].rotation);
  marks.backgroundColor = changes.map((ch) => palette()[FP_MARKS[ch.to].color]);
  wallet.update("none");
  price.update("none");
  renderReasons(changes);
  const last = changes.length ? FP_MARKS[changes[changes.length - 1].to].label : "Cash";
  $("#fpNow").textContent = `${fmt.dateTime(p.close[n - 1].x)} · agent ${fmt.usd(p.agent[n - 1].y)} vs buy-and-hold `
    + `${fmt.usd(p.bh[n - 1].y)} · holds: ${last}`;
  const atEnd = n >= fpLength();
  $("#fpPlay").textContent = fp.timer ? "⏸ Pause" : atEnd ? "▶ Replay from the start" : "▶ Play";
  $("#fpEnd").disabled = atEnd;
}

function stopReplay() {
  clearInterval(fp.timer);
  fp.timer = null;
}

function stepReplay() {
  const hoursPerSecond = Number($("#fpSpeed").value);
  fp.pos = Math.min(fpLength(), fp.pos + hoursPerSecond / FP_FPS);
  if (fp.pos >= fpLength()) stopReplay();
  renderReplay();
}

function togglePlay() {
  if (!fp.data) return;
  if (fp.timer) { stopReplay(); renderReplay(); return; }
  if (fpShown() >= fpLength()) { fp.pos = 1; fp.shownChanges = -1; }
  fp.timer = setInterval(stepReplay, 1000 / FP_FPS);
  renderReplay();
}

function jumpToEnd() {
  if (!fp.data) return;
  stopReplay();
  fp.pos = fpLength();
  renderReplay();
}

/* Theme or projector mode changed: rebuild the charts in the new colours at the same moment of the replay. */
function redrawReplay() {
  if (!fp.data) return;
  buildReplayCharts();
  renderReplay();
}

function initFinalPickControls() {
  $("#fpPlay").addEventListener("click", togglePlay);
  $("#fpEnd").addEventListener("click", jumpToEnd);
}

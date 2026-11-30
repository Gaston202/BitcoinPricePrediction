/* Chart.js theme and builders shared by the tabs. Colors are read from the CSS tokens, so a theme or
   projector switch only has to rebuild the charts. */
"use strict";

const charts = {};
const token = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const large = () => document.documentElement.dataset.size === "large";

/* The token colors, read once per theme or size change (applyChartDefaults), not on every draw. */
let cachedPalette = null;
const palette = () => cachedPalette;

function applyChartDefaults() {
  cachedPalette = {
    ink: token("--ink"), ink2: token("--ink-2"), muted: token("--ink-muted"), grid: token("--grid"),
    surface: token("--surface"), band: token("--band"),
    s1: token("--series-1"), s2: token("--series-2"), s3: token("--series-3"),
  };
  const c = palette();
  Object.assign(Chart.defaults, { color: c.ink2, borderColor: c.grid, animation: false });
  Chart.defaults.font.family = token("--font");
  Chart.defaults.font.size = large() ? 15 : 13;
  Chart.defaults.plugins.legend.display = false;  // every chart has an HTML legend above it
  Object.assign(Chart.defaults.plugins.tooltip, {
    backgroundColor: c.surface, titleColor: c.ink, bodyColor: c.ink2, borderColor: c.grid, borderWidth: 1, padding: 10,
    boxPadding: 4, usePointStyle: true,
  });
  Chart.defaults.elements.line.borderWidth = large() ? 3 : 2;
  Chart.defaults.elements.point.radius = 0;
  Chart.defaults.elements.point.hoverRadius = 5;
}

function makeChart(id, config) {
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(document.getElementById(id), config);
  return charts[id];
}

const timeScale = (unit) => ({ type: "time", time: unit ? { unit } : {}, grid: { display: false }, ticks: { maxRotation: 0, autoSkipPadding: 24 } });
const valueScale = (opts = {}) => ({ grid: { color: palette().grid }, border: { display: false }, ...opts });
/* Dollar ticks rounded to the axis's own step: $55k, $60k for a price, $1,020 for a wallet. Before any data
   Chart.js draws a 0-1 axis, so a step under $1 would read "$0, $1, $1": callers add data first. */
const usdAxis = {
  callback: (v, i, ticks) => {
    const step = ticks.length > 1 ? Math.abs(ticks[1].value - ticks[0].value) : Math.abs(v);
    if (step >= 1000) return fmt.usd(v / 1000) + "k";
    if (step >= 100 && Math.abs(v) >= 10000) return "$" + (v / 1000).toFixed(1) + "k";
    return fmt.usd(v, step < 1 ? 2 : 0);
  },
};
const timeTitle = (withTime) => (items) => withTime ? fmt.dateTime(items[0].parsed.x) : fmt.date(items[0].parsed.x);
const xy = (points) => (points || []).map((p) => ({ x: p.t, y: p.v }));

/* Shaded bands behind a chart: vertical (from/to dates) or horizontal (yFrom/yTo), with an optional label. */
Chart.register({
  id: "bands",
  beforeDatasetsDraw(chart, _args, opts) {
    if (!opts || !opts.items) return;
    const { ctx, chartArea: a, scales: { x, y } } = chart;
    ctx.save();
    ctx.font = `${Chart.defaults.font.size - 1}px ${Chart.defaults.font.family}`;
    for (const b of opts.items) {
      let x0 = a.left, x1 = a.right, y0 = a.top, y1 = a.bottom;
      if (b.from !== undefined) {
        x0 = Math.max(x.getPixelForValue(+new Date(b.from)), a.left);
        x1 = Math.min(x.getPixelForValue(+new Date(b.to)), a.right);
      } else {
        y0 = Math.max(y.getPixelForValue(b.yTo), a.top);
        y1 = Math.min(y.getPixelForValue(b.yFrom), a.bottom);
      }
      if (x1 <= x0 || y1 <= y0) continue;
      ctx.fillStyle = palette().band;
      ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
      if (b.label && ctx.measureText(b.label).width + 12 <= x1 - x0) {
        ctx.fillStyle = palette().ink2;
        ctx.textAlign = "right";
        ctx.fillText(b.label, x1 - 6, y0 + 14);
      }
    }
    ctx.restore();
  },
});

/* Value labels at the end of each bar (the grouped comparison bars: color is never the only cue). */
Chart.register({
  id: "valueLabels",
  afterDatasetsDraw(chart, _args, opts) {
    if (!opts || !opts.format) return;
    const { ctx } = chart;
    ctx.save();
    ctx.fillStyle = palette().ink;
    ctx.font = `600 ${Chart.defaults.font.size - 1}px ${Chart.defaults.font.family}`;
    ctx.textAlign = "center";
    chart.data.datasets.forEach((ds, i) => {
      chart.getDatasetMeta(i).data.forEach((bar, j) => {
        const v = ds.data[j];
        if (v == null) return;
        ctx.textBaseline = v >= 0 ? "bottom" : "top";
        ctx.fillText(opts.format(v), bar.x, bar.y + (v >= 0 ? -4 : 4));
      });
    });
    ctx.restore();
  },
});

/**
 * Grouped bars: one group per category, one bar per series, a value on every bar.
 * series = [{ label, color, data, dashed }]; dashed adds an outline for the series whose fill is low-contrast.
 */
function groupedBars(id, categories, series, format, { min, max } = {}) {
  const c = palette();
  return makeChart(id, {
    type: "bar",
    data: {
      labels: categories,
      datasets: series.map((s) => ({
        label: s.label, data: s.data, backgroundColor: s.color, borderRadius: 4,
        borderColor: s.dashed ? c.ink2 : c.surface, borderWidth: s.dashed ? 1.5 : 0, borderSkipped: false,
        categoryPercentage: 0.66, barPercentage: 0.82,
      })),
    },
    options: {
      maintainAspectRatio: false,
      layout: { padding: { top: 24, bottom: 12 } },  // room for a two-line category label
      scales: {
        // A category may be ["4-hour", "✓ passes"]: Chart.js draws an array as lines under the group.
        x: { grid: { display: false }, border: { display: false }, ticks: { padding: 10 } },
        // 22% grace keeps the value label under the lowest bar clear of the category labels.
        y: valueScale({ min, max, grace: "22%", ticks: { maxTicksLimit: 6, callback: (v) => format(v) } }),
      },
      plugins: {
        valueLabels: { format },
        tooltip: { callbacks: {
          title: (items) => [].concat(categories[items[0].dataIndex]).join(" · "),  // a two-line label on one line
          label: (it) => ` ${it.dataset.label}: ${format(it.parsed.y)}`,
        } },
      },
    },
  });
}

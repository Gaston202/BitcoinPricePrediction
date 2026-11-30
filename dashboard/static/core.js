/* Shared by every tab: DOM and fetch helpers, the one number and date formatter, theme and projector size.
   Loaded first, in <head>, so the theme is set before the page paints. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* fetch + JSON with the HTTP status checked: a 500 page must not be parsed as data. */
/* A random id per browser tab: the server keeps one trading session per id, so visitors never share one. It
   survives a reload (sessionStorage), which lets the page pick up its own running session; a duplicated tab
   copies sessionStorage, so it shares the original's session. */
const VISITOR = (() => {
  const fresh = () => (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36));
  try {
    const id = sessionStorage.getItem("visitor") || fresh();
    sessionStorage.setItem("visitor", id);
    return id;
  } catch (e) { return fresh(); }
})();

async function getJSON(url, opts = {}) {
  const r = await fetch(url, { ...opts, headers: { ...(opts.headers || {}), "X-Visitor": VISITOR } });
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
  return r.json();
}

/* ------------------------------------------------------------------ formatting
   Every number and date on the page goes through here, so a value prints the same way everywhere. */
const MINUS = "−";
const DASH = "–";
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const pad2 = (n) => String(n).padStart(2, "0");

function fixed(v, digits, signed) {
  const n = Number(v);
  const body = Math.abs(n).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  if (Number(body.replace(/,/g, "")) === 0) return body;  // never "−0.00"
  return (n < 0 ? MINUS : signed ? "+" : "") + body;
}
const missing = (v) => v == null || Number.isNaN(Number(v));

const fmt = {
  /** $91,234 (or with cents). */
  usd: (v, digits = 0) => missing(v) ? DASH : (v < 0 ? MINUS : "") + "$" + fixed(Math.abs(v), digits, false),
  /** A percentage given in percent points: −1.2%. `signed` adds "+" to gains. */
  pct: (v, digits = 1, signed = true) => missing(v) ? DASH : fixed(v, digits, signed) + "%",
  /** A fraction shown as a percentage (the result files store returns and drawdowns as fractions). */
  frac: (v, digits = 1, signed = true) => missing(v) ? DASH : fixed(v * 100, digits, signed) + "%",
  /** BTC share of the wallet: 35%. */
  share: (v) => missing(v) ? DASH : fixed(v * 100, 0, false) + "%",
  /** Sharpe ratio and other signed scores: +0.05, −1.17. */
  signed: (v, digits = 2) => missing(v) ? DASH : fixed(v, digits, true),
  /** p-values and probabilities: 0.39. */
  prob: (v) => missing(v) ? DASH : v < 0.01 ? "< 0.01" : fixed(v, 2, false),
  int: (v) => missing(v) ? DASH : fixed(v, 0, false),
  /** 29 Nov 2026 (UTC, like the data). */
  date(iso) {
    if (!iso) return DASH;
    const d = new Date(iso);
    return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
  },
  /** 29 Nov 2026, 17:00 (UTC). */
  dateTime(iso) {
    if (!iso) return DASH;
    const d = new Date(iso);
    return `${fmt.date(iso)}, ${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}`;
  },
  range: (from, to) => `${fmt.date(from)} → ${fmt.date(to)}`,
  ago(iso) {
    if (!iso) return "never";
    const s = (Date.now() - new Date(iso).getTime()) / 1000;
    if (s < 90) return "just now";
    if (s < 5400) return Math.round(s / 60) + " min ago";
    if (s < 129600) return Math.round(s / 3600) + " h ago";
    return Math.round(s / 86400) + " days ago";
  },
};

/** ✓ / ✗ with the semantic color: the only place green and red are used for text. */
const mark = (ok, text) => `<span class="${ok ? "good" : "bad"}">${ok ? "✓" : "✗"} ${text}</span>`;
/** An ⓘ button whose text shows on hover and keyboard focus. */
const info = (tip, label = "More information") => `<button type="button" class="info" aria-label="${esc(label)}: ${esc(tip)}" data-tip="${esc(tip)}">ⓘ</button>`;

const ANALYSTS = { trend: "Trend", momentum: "Momentum", volatility: "Volatility", volume: "Volume", sentiment: "Market sentiment", quant: "Quant model", news: "News" };
const CANDLE = { "1m": "1-minute", "5m": "5-minute", "15m": "15-minute", "1h": "1-hour", "4h": "4-hour", "1D": "1-day" };

/* ------------------------------------------------------------------ theme and projector size */
const urlOpts = new URLSearchParams(location.search);
function storedPref(key) { try { return localStorage.getItem(key); } catch (e) { return null; } }
function storePref(key, value) { try { localStorage.setItem(key, value); } catch (e) { /* storage unavailable */ } }

function initialTheme() {
  const asked = urlOpts.get("theme");
  if (asked === "light" || asked === "dark") return asked;
  return storedPref("theme") || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
}
document.documentElement.dataset.theme = initialTheme();
document.documentElement.dataset.size = urlOpts.get("size") === "large" || storedPref("size") === "large" ? "large" : "normal";

/* One labelled figure of a stats row (the trading wallet line, the final pick's numbers). */
function stat(label, value) { return `<div class="stat"><span class="label">${label}</span><span class="value">${value}</span></div>`; }

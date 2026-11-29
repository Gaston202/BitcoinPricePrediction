/* Report figures tab: the four key figures first, then every figure by phase, with a lightbox. */
"use strict";

function figureTile(f) {
  const src = "/figures/" + encodeURIComponent(f.file);
  return `<figure class="figure" tabindex="0" data-src="${src}" data-cap="${esc(f.caption)}">
    <img loading="lazy" src="${src}" alt="${esc(f.caption)}">
    <figcaption>${esc(f.caption)}<span class="file">${esc(f.file)}</span></figcaption></figure>`;
}

function figureSection(title, intro, items, key) {
  return `<section class="stack"><div class="section-head"><h2>${esc(title)}</h2>${intro ? `<p class="secondary">${esc(intro)}</p>` : ""}</div>
    <div class="figure-grid${key ? " key" : ""}">${items.map(figureTile).join("")}</div></section>`;
}

function renderFigures(figs) {
  $("#galleryEmpty").hidden = figs.length > 0;
  const sections = new Map();
  for (const f of figs.filter((x) => !x.key)) {
    if (!sections.has(f.section)) sections.set(f.section, { intro: f.intro, items: [] });
    sections.get(f.section).items.push(f);
  }
  const key = figs.filter((f) => f.key);
  $("#gallery").innerHTML = (key.length ? figureSection("Key figures", "The four figures the defense slides lead with.", key, true) : "") +
    [...sections].map(([name, s]) => figureSection(name, s.intro, s.items, false)).join("");
}

function openLightbox(fig) {
  const lb = $("#lightbox");
  lb.querySelector("img").src = fig.dataset.src;
  lb.querySelector("img").alt = fig.dataset.cap;
  lb.querySelector("p").textContent = fig.dataset.cap;
  lb.hidden = false;
}

function initFigures() {
  const open = (e) => { const fig = e.target.closest(".figure"); if (fig) openLightbox(fig); };
  $("#gallery").addEventListener("click", open);
  $("#gallery").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(e); } });
  $("#lightbox").addEventListener("click", () => { $("#lightbox").hidden = true; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").hidden = true; });
}

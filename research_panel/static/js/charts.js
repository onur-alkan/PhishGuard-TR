/* PhishGuard TR — lightweight SVG charts + table alternatives */
(function (global) {
  "use strict";
  const PG = (global.PG = global.PG || {});
  const esc = PG.esc;
  const fmt = PG.fmt;

  /** Missing values stay unavailable — never coerced to zero for display scale claims. */
  PG.barChart = function barChart(items, { title, valueKey, labelKey, yMax, yUnit, caption }) {
    const w = 680,
      h = 280,
      pad = 44;
    const vals = items.map((i) => {
      const v = i[valueKey];
      return v === null || v === undefined || v === "" || !Number.isFinite(Number(v))
        ? null
        : Number(v);
    });
    const finite = vals.filter((v) => v !== null);
    const max = yMax != null ? yMax : Math.max(...finite, 1e-9);
    const bw = (w - pad * 2) / Math.max(items.length, 1);
    let bars = "";
    items.forEach((it, i) => {
      const v = vals[i];
      const x = pad + i * bw + 8;
      if (v === null) {
        bars += `<text x="${x + (bw - 16) / 2}" y="${h / 2}" fill="#9aabbf" font-size="10" text-anchor="middle">N/A</text>`;
      } else {
        const bh = ((h - pad * 2) * v) / max;
        const y = h - pad - bh;
        bars += `<rect x="${x}" y="${y}" width="${Math.max(bw - 16, 4)}" height="${Math.max(bh, 0)}" fill="#2dd4bf" opacity="0.85"></rect>`;
        bars += `<text x="${x + (bw - 16) / 2}" y="${y - 4}" fill="#e8eef8" font-size="10" text-anchor="middle">${esc(fmt(v, 3))}</text>`;
      }
      bars += `<text x="${x + (bw - 16) / 2}" y="${h - 12}" fill="#9aabbf" font-size="10" text-anchor="middle">${esc(it[labelKey])}</text>`;
    });
    const alt = items
      .map((it, i) => `${it[labelKey]}: ${vals[i] === null ? "unavailable" : fmt(vals[i], 4)}${yUnit || ""}`)
      .join("; ");
    return `<figure class="chart-wrap">
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
        <text x="${pad}" y="18" fill="#e8eef8" font-size="13">${esc(title)}${yUnit ? " (" + esc(yUnit) + ")" : ""}</text>
        <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#2a3a55"/>
        <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#2a3a55"/>
        ${bars}
      </svg>
      <figcaption class="muted">${esc(caption || title)} · Tablo: ${esc(alt)}</figcaption>
    </figure>`;
  };

  PG.signedBars = function signedBars(items, { title, caption }) {
    const w = 680,
      h = 260,
      pad = 40;
    const vals = items.map((i) => Number(i.value) || 0);
    const max = Math.max(...vals.map(Math.abs), 1e-9);
    const mid = h / 2;
    const bw = (w - pad * 2) / Math.max(items.length, 1);
    let bars = "";
    items.forEach((it, i) => {
      const v = vals[i];
      const bh = ((h / 2 - 20) * Math.abs(v)) / max;
      const x = pad + i * bw + 6;
      const y = v >= 0 ? mid - bh : mid;
      const fill = v >= 0 ? "#f87171" : "#34d399";
      bars += `<rect x="${x}" y="${y}" width="${Math.max(bw - 12, 3)}" height="${bh}" fill="${fill}" opacity="0.85"></rect>`;
      bars += `<text x="${x + (bw - 12) / 2}" y="${h - 8}" fill="#9aabbf" font-size="9" text-anchor="middle">${esc(it.label)}</text>`;
    });
    return `<figure class="chart-wrap"><svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
      <text x="${pad}" y="16" fill="#e8eef8" font-size="12">${esc(title)}</text>
      <line x1="${pad}" y1="${mid}" x2="${w - pad}" y2="${mid}" stroke="#2a3a55"/>
      ${bars}
    </svg><figcaption class="muted">${esc(caption || "")}</figcaption></figure>`;
  };

  /**
   * Grouped bars: one group per model, two series (normal / heldout).
   * items: [{ model, normal, heldout }] with values already on 0–100 scale or null.
   */
  PG.groupedProtocolChart = function groupedProtocolChart(items, { title, caption, yUnit }) {
    const w = 720,
      h = 300,
      padL = 48,
      padR = 20,
      padT = 36,
      padB = 56;
    const colors = { normal: "#2dd4bf", heldout: "#5b8def" };
    const max = 100;
    const gw = (w - padL - padR) / Math.max(items.length, 1);
    let bars = "";
    items.forEach((it, i) => {
      const baseX = padL + i * gw;
      ["normal", "heldout"].forEach((series, si) => {
        const v = it[series];
        const bw = Math.max((gw - 24) / 2, 10);
        const x = baseX + 12 + si * (bw + 4);
        if (v === null || v === undefined || !Number.isFinite(Number(v))) {
          bars += `<text x="${x + bw / 2}" y="${h / 2}" fill="#9aabbf" font-size="10" text-anchor="middle">N/A</text>`;
        } else {
          const bh = ((h - padT - padB) * Number(v)) / max;
          const y = h - padB - bh;
          bars += `<rect x="${x}" y="${y}" width="${bw}" height="${Math.max(bh, 0)}" fill="${colors[series]}" opacity="0.9"></rect>`;
          bars += `<text x="${x + bw / 2}" y="${y - 4}" fill="#e8eef8" font-size="9" text-anchor="middle">${esc(fmt(v, 1))}</text>`;
        }
      });
      bars += `<text x="${baseX + gw / 2}" y="${h - 18}" fill="#9aabbf" font-size="11" text-anchor="middle">${esc(it.model)}</text>`;
    });
    const legend = `<rect x="${w - 200}" y="10" width="12" height="12" fill="${colors.normal}"/><text x="${w - 184}" y="20" fill="#9aabbf" font-size="11">normal</text>
      <rect x="${w - 110}" y="10" width="12" height="12" fill="${colors.heldout}"/><text x="${w - 94}" y="20" fill="#9aabbf" font-size="11">held-out</text>`;
    const alt = items
      .map(
        (it) =>
          `${it.model}: normal=${it.normal == null ? "N/A" : fmt(it.normal, 2)}${yUnit || ""}, heldout=${
            it.heldout == null ? "N/A" : fmt(it.heldout, 2)
          }${yUnit || ""}`
      )
      .join("; ");
    return `<figure class="chart-wrap">
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
        <text x="${padL}" y="22" fill="#e8eef8" font-size="13">${esc(title)}${yUnit ? " (" + esc(yUnit) + ")" : ""}</text>
        ${legend}
        <line x1="${padL}" y1="${h - padB}" x2="${w - padR}" y2="${h - padB}" stroke="#2a3a55"/>
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${h - padB}" stroke="#2a3a55"/>
        <text x="${padL - 6}" y="${padT + 4}" fill="#9aabbf" font-size="10" text-anchor="end">100</text>
        <text x="${padL - 6}" y="${h - padB}" fill="#9aabbf" font-size="10" text-anchor="end">0</text>
        ${bars}
      </svg>
      <figcaption class="muted">${esc(caption || title)} · ${esc(alt)}</figcaption>
    </figure>`;
  };

  PG.heatmapCM = function heatmapCM(cm, { title }) {
    let mat = cm && cm.matrix ? cm.matrix : cm;
    if (!mat || !mat.length) return '<div class="empty">Karışıklık matrisi kullanılamıyor.</div>';
    const labels = (cm && cm.labels) || ["legitimate", "phishing"];
    let cells = "";
    for (let i = 0; i < mat.length; i++) {
      for (let j = 0; j < mat[i].length; j++) {
        cells += `<div class="hm-cell" style="grid-column:${j + 2};grid-row:${i + 2}">${esc(mat[i][j])}</div>`;
      }
    }
    const top = labels.map((l, j) => `<div class="hm-lab" style="grid-column:${j + 2};grid-row:1">pred ${esc(l)}</div>`).join("");
    const side = labels.map((l, i) => `<div class="hm-lab" style="grid-column:1;grid-row:${i + 2}">true ${esc(l)}</div>`).join("");
    return `<div class="card" style="margin:0"><h3>${esc(title || "Confusion matrix")}</h3>
      <p class="muted">Eksenler: satır=gerçek, sütun=tahmin · birim=adet</p>
      <div class="heatmap" style="display:grid;grid-template-columns:auto repeat(${labels.length},minmax(4rem,1fr));gap:4px">
        <div></div>${top}${side}${cells}
      </div></div>`;
  };
})(window);

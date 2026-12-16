/* PhishGuard TR — shared DOM/format helpers (no eval). */
(function (global) {
  "use strict";
  const PG = (global.PG = global.PG || {});

  PG.$ = (sel, el) => (el || document).querySelector(sel);
  PG.$$ = (sel, el) => [...(el || document).querySelectorAll(sel)];

  PG.esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  PG.fmt = (n, d) => {
    if (n === null || n === undefined || n === "") return "—";
    const x = Number(n);
    if (!Number.isFinite(x)) return "—";
    return x.toFixed(d == null ? 4 : d);
  };

  PG.pct = (n) => {
    if (n === null || n === undefined || n === "") return "—";
    const x = Number(n);
    if (!Number.isFinite(x)) return "—";
    return (x * 100).toFixed(2) + "%";
  };

  PG.modeBadge = (mode) => {
    if (mode === "LIVE_MODEL_INFERENCE")
      return '<span class="badge live">LIVE_MODEL_INFERENCE</span>';
    return '<span class="badge frozen">FROZEN_EXPERIMENT_RESULTS</span>';
  };

  PG.setText = (el, text) => {
    if (el) el.textContent = text == null ? "" : String(text);
  };

  PG.table = (headers, rows) => {
    if (!rows || !rows.length) return '<div class="empty">Kayıt yok / kullanılamıyor.</div>';
    const th = headers.map((h) => `<th scope="col">${PG.esc(h.label)}</th>`).join("");
    const tr = rows
      .map((r) => {
        const tds = headers
          .map((h) => {
            let v = r[h.key];
            if (h.fmt) v = h.fmt(v, r);
            return `<td>${PG.esc(v)}</td>`;
          })
          .join("");
        return `<tr>${tds}</tr>`;
      })
      .join("");
    return `<div class="scroll" role="region" tabindex="0"><table><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table></div>`;
  };

  PG.navState = { panel: "overview", reqSeq: 0 };
})(window);

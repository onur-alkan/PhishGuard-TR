(() => {
  "use strict";
  const { $, $$, esc, fmt, pct, modeBadge, table, navState } = PG;
  const api = PG.api;
  const barChart = PG.barChart;
  const groupedProtocolChart = PG.groupedProtocolChart;
  const signedBars = PG.signedBars;
  const heatmapCM = PG.heatmapCM;

  let liveSeq = 0;

  function showPanel(id) {
    navState.panel = id;
    $$(".panel").forEach((p) => p.classList.toggle("active", p.id === id));
    $$("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.panel === id));
    const drawer = $("#nav-drawer");
    if (drawer) drawer.classList.remove("open");
  }

  function modelLabel(id) {
    return (
      {
        word_tfidf_logreg: "Word TF-IDF + Lojistik Regresyon",
        char_tfidf_linearsvc: "Char TF-IDF + LinearSVM",
        berturk: "BERTurk (CPU)",
      }[id] || id
    );
  }

  async function renderOverview() {
    const el = $("#overview");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/overview");
      const clean = d.clean_macro_f1_table || [];
      const modelOrder = ["word_tfidf_logreg", "char_tfidf_linearsvc", "berturk"];
      const shortName = {
        word_tfidf_logreg: "Word TF-IDF+LR",
        char_tfidf_linearsvc: "Char TF-IDF+SVM",
        berturk: "BERTurk",
      };
      const grouped = modelOrder.map((mid) => {
        const n = clean.find((r) => r.model_id === mid && r.protocol === "normal");
        const h = clean.find((r) => r.model_id === mid && r.protocol === "heldout");
        return {
          model: shortName[mid] || mid,
          normal: n && n.macro_f1 != null ? Number(n.macro_f1) * 100 : null,
          heldout: h && h.macro_f1 != null ? Number(h.macro_f1) * 100 : null,
        };
      });
      const focus = d.berturk_case_change_high_focus || [];
      const focusNormal = focus.filter((x) => x.protocol === "normal");
      const winners = d.winners || {};
      const winnerRows = Object.entries(winners).map(([k, v]) => ({ k, v }));
      const cleanTable = clean.map((r) => ({
        ...r,
        model_label: modelLabel(r.model_id),
      }));
      el.innerHTML = `
        <div class="card">
          <h2>Araştırma Özeti ${modeBadge(d.result_mode)}</h2>
          <p class="muted">${esc(d.app.name)} — ${esc(d.app.edition)} v${esc(d.app.version)}</p>
          <p class="warn" style="margin:0.4rem 0 0.75rem">Araştırma arayüzü; canlı etiketler güvenlik garantisi değildir. Ayrıntılı sınırlamalar: Yöntem / Sistem.</p>
          <div class="grid-3">
            <div class="metric"><div class="k">Final koşul</div><div class="v">${esc(d.n_final_conditions)}</div></div>
            <div class="metric"><div class="k">Validasyon koşul</div><div class="v">${esc(d.n_validation_conditions)}</div></div>
            <div class="metric"><div class="k">Kontrol noktası</div><div class="v">${esc(d.n_checkpoints)}</div></div>
            <div class="metric"><div class="k">Model ailesi</div><div class="v">${esc(d.n_model_families)}</div></div>
            <div class="metric"><div class="k">Protokol</div><div class="v">${esc(d.n_protocols)}</div></div>
            <div class="metric"><div class="k">Pertürbasyon</div><div class="v">${esc(d.n_perturbation_methods)}</div></div>
          </div>
          <h3>Temiz Macro-F1 — modeller × protokol (0–100%)</h3>
          ${groupedProtocolChart(grouped, {
            title: "Temiz Macro-F1",
            yUnit: "%",
            caption: "Kaynak: dondurulmuş clean table; normal vs held-out (Education) yan yana",
          })}
          <h3>BERTurk büyük/küçük harf (high): temiz → bozulmuş → normalize</h3>
          ${barChart(
            focusNormal.map((x) => ({
              label: ({ clean: "Temiz", perturbed: "Bozulmuş", normalized: "Normalize" }[x.kind] || x.kind),
              value: x.available ? Number(x.macro_f1) * 100 : null,
            })),
            {
              title: "BERTurk · normal protokol",
              valueKey: "value",
              labelKey: "label",
              yMax: 100,
              yUnit: "%",
              caption: "case_change|high + turkish_lower kazananı",
            }
          )}
          <h3>Validasyonda seçilen normalizasyon kazananları</h3>
          ${table(
            [
              { key: "k", label: "Model|protokol" },
              { key: "v", label: "Kazanan" },
            ],
            winnerRows
          )}
          <h3>Temiz performans tablosu</h3>
          ${table(
            [
              { key: "model_label", label: "Model" },
              { key: "protocol", label: "Protokol" },
              { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
              { key: "accuracy", label: "Accuracy", fmt: (v) => fmt(v) },
              { key: "n", label: "n" },
            ],
            cleanTable
          )}
          <p class="muted">PR-AUC: N/A (kabul edilmiş sürekli skor yok). İnceleme: PENDING. content_fp=${esc(
            (d.content_fingerprint || "").slice(0, 12)
          )}…</p>
        </div>`;
    } catch (e) {
      el.innerHTML = `<div class="error-box">Özet yüklenemedi: ${esc(e.message)}</div>`;
    }
  }

  function liveFormHtml() {
    return `
      <div class="card">
        <h2>Canlı E-posta Analizi ${modeBadge("LIVE_MODEL_INFERENCE")}</h2>
        <p class="warn">Araştırma tahmini; güvenlik garantisi değildir. «legitimate» etiketi güvenli olduğu anlamına gelmez. SVM skorları olasılık değildir.</p>
        <div class="filters">
          <label>Model
            <select id="live-model">
              <option value="word_tfidf_logreg">${esc(modelLabel("word_tfidf_logreg"))}</option>
              <option value="char_tfidf_linearsvc">${esc(modelLabel("char_tfidf_linearsvc"))}</option>
              <option value="berturk">${esc(modelLabel("berturk"))}</option>
            </select>
          </label>
          <label>Protokol
            <select id="live-protocol">
              <option value="normal">normal</option>
              <option value="heldout">heldout (Education hariç)</option>
            </select>
          </label>
          <label>Seçili normalizasyon
            <select id="live-norm">
              <option value="1">Uygula (kazanan)</option>
              <option value="0">Uygulama (yalnız H4-SAFE)</option>
            </select>
          </label>
        </div>
        <label class="muted" for="live-text">Türkçe e-posta metni</label>
        <textarea id="live-text" maxlength="20000" placeholder="Metni yapıştırın… (URL’ler açılmaz, metin saklanmaz)"></textarea>
        <p class="muted"><span id="live-count">0</span> / 20000 karakter</p>
        <p style="margin-top:0.6rem">
          <button type="button" id="live-run">Analiz et (CPU)</button>
          <button type="button" class="secondary" id="live-clear">Temizle</button>
        </p>
        <div id="live-out" class="empty">Sonuç burada. Otomatik çalışmaz. Kullanıcı metni diske yazılmaz.</div>
      </div>`;
  }

  async function renderLive() {
    const el = $("#live");
    el.innerHTML = liveFormHtml();
    const seqAtMount = ++liveSeq;
    $("#live-text").addEventListener("input", () => {
      $("#live-count").textContent = String($("#live-text").value.length);
    });
    $("#live-clear").onclick = () => {
      liveSeq += 1;
      $("#live-text").value = "";
      $("#live-count").textContent = "0";
      $("#live-out").innerHTML = '<div class="empty">Temizlendi.</div>';
    };
    $("#live-run").onclick = async () => {
      const mySeq = ++liveSeq;
      const out = $("#live-out");
      out.innerHTML = '<div class="loading">Çıkarım çalışıyor (CPU)…</div>';
      $("#live-run").disabled = true;
      try {
        const data = await api("/api/infer", {
          method: "POST",
          body: JSON.stringify({
            email: $("#live-text").value,
            model_id: $("#live-model").value,
            protocol: $("#live-protocol").value,
            apply_normalization: $("#live-norm").value === "1",
          }),
        });
        if (mySeq !== liveSeq || navState.panel !== "live") return; // stale
        const p = data.prediction;
        const n = data.normalized_prediction;
        let localHtml = "";
        if (data.local_explainability && data.local_explainability.reconstruction_ok != null) {
          const L = data.local_explainability;
          const pos = (L.positive_features || []).slice(0, 12).map((f) => ({
            label: String(f.feature_safe || "").slice(0, 18),
            value: Number(f.contribution),
          }));
          const neg = (L.negative_features || []).slice(0, 12).map((f) => ({
            label: String(f.feature_safe || "").slice(0, 18),
            value: Number(f.contribution),
          }));
          localHtml = `
            <h3>Yerel katkılar (klasik, H4-SAFE orijinal)</h3>
            <p class="muted">Karar skoru=${fmt(L.decision_score, 6)} · intercept=${fmt(L.intercept, 6)} ·
            artığı=${Number(L.residual).toExponential(2)} · OK=${esc(L.reconstruction_ok)}
            ${L.margin_not_probability ? " · SVM marjı olasılık değildir" : ""}</p>
            ${signedBars(pos.concat(neg), { title: "İmzalı katkılar", caption: "Pozitif≈phishing yönü, negatif≈legitimate; nedensel değil" })}
            <div class="grid-2">
              <div><h3 class="contrib-pos">Pozitif</h3>
                <ul>${pos.map((f) => `<li class="mono">${esc(f.label)}: ${fmt(f.value, 5)}</li>`).join("") || "<li>—</li>"}</ul></div>
              <div><h3 class="contrib-neg">Negatif</h3>
                <ul>${neg.map((f) => `<li class="mono">${esc(f.label)}: ${fmt(f.value, 5)}</li>`).join("") || "<li>—</li>"}</ul></div>
            </div>`;
        } else if (data.local_explainability) {
          localHtml = `<p class="muted">${esc(data.local_explainability.note || "")}</p>`;
        }
        out.innerHTML = `
          <div class="card" style="margin:0">
            ${modeBadge(data.result_mode)}
            <p>${esc(data.disclaimer)}</p>
            <div class="grid-2">
              <div class="metric"><div class="k">H4-SAFE tahmin</div><div class="v">${esc(p.label_name)}</div>
                <div class="muted">skor=${p.decision_score == null ? "—" : fmt(p.decision_score, 5)} · ${fmt(p.inference_seconds, 3)}s</div></div>
              <div class="metric"><div class="k">Normalize tahmin</div><div class="v">${n ? esc(n.label_name) : "—"}</div>
                <div class="muted">${n ? esc(n.normalization) + (n.identity_prediction_reused ? " · identity yeniden kullanıldı" : "") : "uygulanmadı"} · ${n ? fmt(n.inference_seconds, 3) + "s" : ""}</div></div>
            </div>
            <p class="muted mono">${esc(modelLabel(data.model_id))} | ${esc(data.protocol)} | norm=${esc(data.selected_normalization)} | artifact=${esc(data.artifact_sha256_12)}… | duvar=${fmt(data.wall_seconds, 3)}s</p>
            ${localHtml}
          </div>`;
      } catch (e) {
        if (mySeq !== liveSeq) return;
        const d = (e.payload && (e.payload.message || e.payload.error)) || e.message;
        out.innerHTML = `<div class="error-box">Analiz başarısız: ${esc(d)}</div>`;
      } finally {
        if (mySeq === liveSeq) $("#live-run").disabled = false;
      }
    };
    void seqAtMount;
  }

  async function renderCompare() {
    const el = $("#compare");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/results?kind=clean");
      const row0 = (d.rows && d.rows[0]) || null;
      let cmHtml = "";
      if (row0 && row0.confusion_matrix) {
        cmHtml = heatmapCM(row0.confusion_matrix, { title: `Örnek CM: ${row0.condition_id}` });
      }
      el.innerHTML = `
        <div class="card">
          <h2>Model Karşılaştırma ${modeBadge(d.result_mode)}</h2>
          <div class="filters">
            <label>Model<select id="cm-model"><option value="">(tümü)</option>
              <option>berturk</option><option>word_tfidf_logreg</option><option>char_tfidf_linearsvc</option></select></label>
            <label>Protokol<select id="cm-proto"><option value="">(tümü)</option>
              <option>normal</option><option>heldout</option></select></label>
            <label>Tür<select id="cm-kind"><option value="clean">clean</option><option value="perturbed">perturbed</option><option value="normalized">normalized</option><option value="">(tümü)</option></select></label>
            <label>Şiddet<select id="cm-sev"><option value="">(tümü)</option><option>low</option><option>medium</option><option>high</option></select></label>
            <button type="button" id="cm-go">Uygula</button>
          </div>
          <p class="muted">PR-AUC: N/A (kabul edilmiş sürekli skor yok). n=<span id="cm-n">${esc(d.n)}</span></p>
          <div id="cm-table"></div>
          <div id="cm-heat">${cmHtml}</div>
        </div>`;
      const draw = async () => {
        const q = new URLSearchParams();
        if ($("#cm-model").value) q.set("model_id", $("#cm-model").value);
        if ($("#cm-proto").value) q.set("protocol", $("#cm-proto").value);
        if ($("#cm-kind").value) q.set("kind", $("#cm-kind").value);
        if ($("#cm-sev").value) q.set("severity", $("#cm-sev").value);
        const r = await api("/api/results?" + q.toString());
        $("#cm-n").textContent = String(r.n);
        $("#cm-table").innerHTML = table(
          [
            { key: "condition_id", label: "Koşul" },
            { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
            { key: "accuracy", label: "Acc", fmt: (v) => fmt(v) },
            { key: "legitimate_precision", label: "Leg P", fmt: (v) => fmt(v) },
            { key: "legitimate_recall", label: "Leg R", fmt: (v) => fmt(v) },
            { key: "legitimate_f1", label: "Leg F1", fmt: (v) => fmt(v) },
            { key: "phishing_precision", label: "Phi P", fmt: (v) => fmt(v) },
            { key: "phishing_recall", label: "Phi R", fmt: (v) => fmt(v) },
            { key: "phishing_f1", label: "Phi F1", fmt: (v) => fmt(v) },
            { key: "pr_auc", label: "PR-AUC", fmt: () => "N/A" },
          ],
          r.rows
        );
        if (r.rows[0] && r.rows[0].confusion_matrix) {
          $("#cm-heat").innerHTML = heatmapCM(r.rows[0].confusion_matrix, {
            title: `CM: ${r.rows[0].condition_id}`,
          });
        }
      };
      $("#cm-go").onclick = () => draw().catch((e) => {
        $("#cm-table").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
      });
      $("#cm-table").innerHTML = table(
        [
          { key: "model_id", label: "Model" },
          { key: "protocol", label: "Protokol" },
          { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
          { key: "accuracy", label: "Acc", fmt: (v) => fmt(v) },
          { key: "legitimate_precision", label: "Leg P", fmt: (v) => fmt(v) },
          { key: "legitimate_recall", label: "Leg R", fmt: (v) => fmt(v) },
          { key: "phishing_precision", label: "Phi P", fmt: (v) => fmt(v) },
          { key: "phishing_recall", label: "Phi R", fmt: (v) => fmt(v) },
          { key: "pr_auc", label: "PR-AUC", fmt: () => "N/A" },
        ],
        d.rows
      );
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderRobust() {
    const el = $("#robust");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/robustness");
      const methods = (d.catalog && d.catalog.method_ids) || [];
      el.innerHTML = `
        <div class="card">
          <h2>Dayanıklılık Laboratuvarı ${modeBadge(d.result_mode)}</h2>
          <p class="warn">${esc(d.note)}</p>
          <p class="muted">Yöntemler (${methods.length}): ${esc(methods.join(", "))} · Şiddet: ${(d.catalog.severities || []).join(", ")}</p>
          <div class="filters">
            <label>Model<select id="rb-model"><option value="">(tümü)</option>
              <option>berturk</option><option>word_tfidf_logreg</option><option>char_tfidf_linearsvc</option></select></label>
            <label>Protokol<select id="rb-proto"><option value="">(tümü)</option>
              <option>normal</option><option>heldout</option></select></label>
            <label>Yöntem<select id="rb-method"><option value="">(tümü)</option>${methods
              .map((m) => `<option>${esc(m)}</option>`)
              .join("")}</select></label>
            <label>Şiddet<select id="rb-sev"><option value="">(tümü)</option><option>low</option><option>medium</option><option>high</option></select></label>
            <label>Sayfa<input id="rb-page" type="number" min="1" value="1" style="width:4rem" /></label>
            <button type="button" id="rb-go">Filtrele</button>
          </div>
          <p class="muted">Görünen / toplam: <span id="rb-count">—</span> (sessiz dilim yok; sayfalama)</p>
          <div id="rb-table"></div>
        </div>`;
      const draw = async () => {
        const q = new URLSearchParams();
        if ($("#rb-model").value) q.set("model_id", $("#rb-model").value);
        if ($("#rb-proto").value) q.set("protocol", $("#rb-proto").value);
        if ($("#rb-method").value) q.set("method_id", $("#rb-method").value);
        if ($("#rb-sev").value) q.set("severity", $("#rb-sev").value);
        q.set("page", $("#rb-page").value || "1");
        q.set("page_size", "40");
        const r = await api("/api/results?" + q.toString());
        $("#rb-count").textContent = `${r.rows.length} satır · toplam n=${r.n} · sayfa ${r.page}/${r.n_pages}`;
        $("#rb-table").innerHTML = table(
          [
            { key: "condition_id", label: "Koşul" },
            { key: "method_id", label: "Yöntem" },
            { key: "severity", label: "Şiddet" },
            { key: "normalization", label: "Norm" },
            { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
            { key: "robustness_drop_pp", label: "Drop pp", fmt: (v) => (v == null ? "—" : fmt(v, 2)) },
            { key: "normalization_gain_pp", label: "Gain pp", fmt: (v) => (v == null ? "—" : fmt(v, 2)) },
          ],
          r.rows
        );
      };
      $("#rb-go").onclick = () => draw().catch((e) => {
        $("#rb-table").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
      });
      await draw();
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderHeldout() {
    const el = $("#heldout");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/heldout");
      el.innerHTML = `
        <div class="card">
          <h2>Held-out Sektör Analizi ${modeBadge(d.result_mode)}</h2>
          <p>${esc(d.note)}</p>
          <p class="muted">Hariç tutulan sektör: <strong>${esc(d.excluded_sector)}</strong> · test n=${esc(d.population.n)}
          (leg=${esc(d.population.legitimate)}, phi=${esc(d.population.phishing)}) · sentetik sektör etiketleri; evrensel OOD iddiası yok.</p>
          <h3>Temiz performans</h3>
          ${table(
            [
              { key: "model_id", label: "Model" },
              { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
              { key: "accuracy", label: "Acc", fmt: (v) => fmt(v) },
              { key: "n", label: "n" },
            ],
            d.clean_rows
          )}
          <h3>Tüm held-out satırları (n=${esc(d.n_rows)})</h3>
          ${table(
            [
              { key: "condition_id", label: "Koşul" },
              { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
              { key: "accuracy", label: "Acc", fmt: (v) => fmt(v) },
              { key: "normalization_gain_pp", label: "Gain pp", fmt: (v) => (v == null ? "—" : fmt(v, 2)) },
            ],
            d.rows
          )}
        </div>`;
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderNorm() {
    const el = $("#norm");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/normalization");
      const wins = Object.entries(d.winners_validation_selected || {}).map(([k, v]) => ({ k, v }));
      const signed = (d.rows || []).map((r) => {
        const g = r.normalization_gain_pp;
        let effect = "no_change";
        if (g == null || g === "") effect = "unavailable";
        else if (Number(g) > 1e-12) effect = "positive";
        else if (Number(g) < -1e-12) effect = "negative";
        return { ...r, effect, identity: r.normalization === "identity" ? "yes" : "no" };
      });
      el.innerHTML = `
        <div class="card">
          <h2>Normalizasyon Analizi ${modeBadge(d.result_mode)}</h2>
          <p class="muted">${esc(d.selection_note)} · Identity mevcut: ${esc(d.identity_present)}</p>
          <p class="muted">Gain tanımı: ${esc(d.gain_pp_definition || "")}</p>
          ${table([{ key: "k", label: "Model|protokol" }, { key: "v", label: "Kazanan (validasyon)" }], wins)}
          <h3>Tüm normalize koşullar (n=${esc(d.n_rows)})</h3>
          ${table(
            [
              { key: "condition_id", label: "Koşul" },
              { key: "normalization", label: "Norm" },
              { key: "identity", label: "Identity" },
              { key: "normalization_gain_pp", label: "Gain pp", fmt: (v) => (v == null || v === "" ? "—" : fmt(v, 2)) },
              { key: "effect", label: "Etki" },
              { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
            ],
            signed
          )}
        </div>`;
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderExplain() {
    const el = $("#explain");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/explainability");
      el.innerHTML = `
        <div class="card">
          <h2>Açıklanabilirlik ${modeBadge(d.result_mode)}</h2>
          <p class="muted">${esc(d.note)}</p>
          <p class="muted">BERTurk token atfı: yok · Yerel katkılar: Canlı Analiz (klasik). Toplam özellik satırı: ${esc(d.n_rows)} (sessiz dilim yok).</p>
          <div class="filters">
            <label>Model<select id="exl-model"><option value="">(tümü)</option>
              <option>word_tfidf_logreg</option><option>char_tfidf_linearsvc</option></select></label>
            <label>Protokol<select id="exl-proto"><option value="">(tümü)</option>
              <option>normal</option><option>heldout</option></select></label>
            <label>Yön<select id="exl-side"><option value="">(tümü)</option>
              <option>positive</option><option>negative</option></select></label>
            <button type="button" id="exl-go">Filtrele</button>
          </div>
          <div id="exl-out"></div>
        </div>`;
      const draw = () => {
        let rows = d.rows || [];
        if ($("#exl-model").value) rows = rows.filter((r) => r.model_id === $("#exl-model").value);
        if ($("#exl-proto").value) rows = rows.filter((r) => r.protocol === $("#exl-proto").value);
        if ($("#exl-side").value) rows = rows.filter((r) => r.side === $("#exl-side").value);
        const chartRows = rows.slice(0, 30).map((r) => ({
          label: String(r.feature_safe || "").slice(0, 14),
          value: Number(r.coefficient),
        }));
        $("#exl-out").innerHTML =
          signedBars(chartRows, {
            title: "Katsayılar (ilk 30 filtreli)",
            caption: "Associative; nedensel değil · birim=katsayı",
          }) +
          table(
            [
              { key: "model_id", label: "Model" },
              { key: "protocol", label: "Protokol" },
              { key: "side", label: "Yön" },
              { key: "rank", label: "Sıra" },
              { key: "feature_safe", label: "Özellik (güvenli)" },
              { key: "coefficient", label: "Katsayı", fmt: (v) => fmt(v, 5) },
            ],
            rows
          );
      };
      $("#exl-go").onclick = draw;
      draw();
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderTokenizer() {
    const el = $("#tokenizer");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/tokenizer");
      const rows = d.rows || [];
      const byProto = { normal: [], heldout: [] };
      rows.forEach((r) => {
        if (byProto[r.protocol]) byProto[r.protocol].push(r);
      });
      const label = (v) =>
        ({ clean: "temiz", case_change_high: "case|high", case_change_high_plus_turkish_lower: "+lower" }[v] || v);
      let charts = "";
      for (const p of ["normal", "heldout"]) {
        const items = byProto[p].map((r) => ({
          label: label(r.variant),
          tokens: Number(r.mean_tokens_before_truncation),
          trunc: Number(r.truncation_rate) * 100,
          unk: Number(r.unk_rate_per_content_token || r.unk_rate_per_content_token_approx),
        }));
        charts += barChart(
          items.map((i) => ({ label: i.label, value: Number.isFinite(i.tokens) ? i.tokens : null })),
          { title: `${p}: ort. token (trunc öncesi)`, valueKey: "value", labelKey: "label", caption: "Birim: token" }
        );
        charts += barChart(
          items.map((i) => ({ label: i.label, value: Number.isFinite(i.trunc) ? i.trunc : null })),
          { title: `${p}: truncation %`, valueKey: "value", labelKey: "label", yMax: 100, yUnit: "%", caption: "Payda=n_texts" }
        );
      }
      el.innerHTML = `
        <div class="card">
          <h2>Tokenizer Analizi ${modeBadge(d.result_mode)}</h2>
          <p class="muted">${esc(d.note)} · Sıfır-UNK iddiası geri çekildi · düzeltilmiş UNK: ${esc(d.corrected_unk_definition)}</p>
          ${charts}
          ${table(
            [
              { key: "protocol", label: "Protokol" },
              { key: "variant", label: "Varyant" },
              { key: "mean_tokens_before_truncation", label: "Ort. token", fmt: (v) => fmt(v, 2) },
              { key: "truncation_rate", label: "Trunc", fmt: (v) => fmt(v, 4) },
              { key: "unk_token_count_total_content_before_trunc", label: "UNK sayı" },
              {
                key: "unk_rate_per_content_token",
                label: "UNK oran",
                fmt: (v, r) => {
                  const x = Number(v || r.unk_rate_per_content_token_approx);
                  return Number.isFinite(x) ? x.toExponential(3) : "—";
                },
              },
              {
                key: "mean_subword_fragmentation_content_tokens_per_whitespace_word",
                label: "Frag",
                fmt: (v) => fmt(v, 3),
              },
            ],
            rows
          )}
        </div>`;
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderErrors() {
    const el = $("#errors");
    el.innerHTML = '<div class="loading">Yükleniyor…</div>';
    try {
      const d = await api("/api/errors");
      el.innerHTML = `
        <div class="card">
          <h2>Hata Analizi (toplu) ${modeBadge(d.result_mode)}</h2>
          <p class="muted">Alıntılar yok · private materyaller hariç · insan incelemesi PENDING ·
          purposive selected-16 popülasyon değildir=${esc(d.purposive_selected_16_not_population)}</p>
          ${d.aggregate && d.aggregate.x018_publishable_claim ? `<p>${esc(d.aggregate.x018_publishable_claim)}</p>` : ""}
          <h3>Özet (FP/FN)</h3>
          ${table(
            [
              { key: "condition_id", label: "Koşul" },
              { key: "fp", label: "FP" },
              { key: "fn", label: "FN" },
              { key: "accepted_macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
            ],
            d.error_summary || []
          )}
          <h3>Eşleşmiş geçişler (R12 kapsamı)</h3>
          ${table(
            [
              { key: "model_id", label: "Model" },
              { key: "protocol", label: "Protokol" },
              { key: "pair", label: "Çift" },
              { key: "correct_to_wrong", label: "C→W" },
              { key: "wrong_to_correct", label: "W→C" },
              { key: "wrong_to_wrong", label: "W→W" },
              { key: "correct_to_correct", label: "C→C" },
            ],
            d.paired_transitions || []
          )}
        </div>`;
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderExplorer() {
    const el = $("#explorer");
    el.innerHTML = `
      <div class="card">
        <h2>Deney Gezgini (186) ${modeBadge("FROZEN_EXPERIMENT_RESULTS")}</h2>
        <p class="muted">Yalnız privacy-safe final kayıtlar. Kaynak hassasiyeti korunur. Ham metin yok.</p>
        <div class="filters">
          <label>Model<select id="ex-model"><option value="">(tümü)</option>
            <option>berturk</option><option>word_tfidf_logreg</option><option>char_tfidf_linearsvc</option></select></label>
          <label>Protokol<select id="ex-proto"><option value="">(tümü)</option>
            <option>normal</option><option>heldout</option></select></label>
          <label>Tür<select id="ex-kind"><option value="">(tümü)</option>
            <option value="clean">clean</option><option value="perturbed">perturbed</option><option value="normalized">normalized</option></select></label>
          <label>Yöntem<input id="ex-method" placeholder="method_id" /></label>
          <label>Şiddet<select id="ex-sev"><option value="">(tümü)</option><option>low</option><option>medium</option><option>high</option></select></label>
          <label>Norm<input id="ex-norm" placeholder="normalization" /></label>
          <label>Ara<input id="ex-q" placeholder="condition_id…" /></label>
          <label>Sayfa<input id="ex-page" type="number" min="1" value="1" style="width:4rem" /></label>
          <button type="button" id="ex-go">Sorgula</button>
          <button type="button" class="secondary" id="ex-clear">Filtreleri temizle</button>
          <a class="buttonlike" id="ex-export" href="#">CSV dışa aktar</a>
        </div>
        <div id="ex-out" class="empty">Filtre uygulayın veya tümünü listeleyin.</div>
      </div>`;
    const qsFromFilters = () => {
      const q = new URLSearchParams();
      if ($("#ex-model").value) q.set("model_id", $("#ex-model").value);
      if ($("#ex-proto").value) q.set("protocol", $("#ex-proto").value);
      if ($("#ex-kind").value) q.set("kind", $("#ex-kind").value);
      if ($("#ex-method").value.trim()) q.set("method_id", $("#ex-method").value.trim());
      if ($("#ex-sev").value) q.set("severity", $("#ex-sev").value);
      if ($("#ex-norm").value.trim()) q.set("normalization", $("#ex-norm").value.trim());
      if ($("#ex-q").value.trim()) q.set("q", $("#ex-q").value.trim());
      q.set("page", $("#ex-page").value || "1");
      q.set("page_size", "40");
      return q;
    };
    $("#ex-clear").onclick = () => {
      ["ex-model", "ex-proto", "ex-kind", "ex-method", "ex-sev", "ex-norm", "ex-q"].forEach((id) => {
        const n = $("#" + id);
        if (n) n.value = "";
      });
      $("#ex-page").value = "1";
    };
    $("#ex-export").onclick = (ev) => {
      ev.preventDefault();
      const q = qsFromFilters();
      q.delete("page");
      q.delete("page_size");
      window.location.href = "/api/results/export?" + q.toString();
    };
    $("#ex-go").onclick = async () => {
      const q = qsFromFilters();
      $("#ex-out").innerHTML = '<div class="loading">…</div>';
      try {
        const d = await api("/api/results?" + q.toString());
        $("#ex-out").innerHTML =
          `<p class="muted">Gösterilen ${esc(d.rows.length)} · filtrelenmiş n=${esc(d.n)} · sayfa ${esc(d.page)}/${esc(d.n_pages)} · beklenen toplam 186</p>` +
          table(
            [
              { key: "condition_id", label: "ID" },
              { key: "macro_f1", label: "Macro-F1", fmt: (v) => fmt(v) },
              { key: "accuracy", label: "Acc", fmt: (v) => fmt(v) },
              { key: "robustness_drop_pp", label: "Drop", fmt: (v) => (v == null ? "—" : fmt(v, 2)) },
              { key: "normalization_gain_pp", label: "Gain", fmt: (v) => (v == null ? "—" : fmt(v, 2)) },
              { key: "pr_auc", label: "PR-AUC", fmt: () => "N/A" },
            ],
            d.rows
          );
      } catch (e) {
        $("#ex-out").innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
      }
    };
  }

  async function renderMethod() {
    const el = $("#method");
    el.innerHTML = '<div class="loading">…</div>';
    try {
      const d = await api("/api/methodology");
      const ds = d.dataset || {};
      const met = d.metrics || {};
      const repro = d.reproducibility || {};
      el.innerHTML = `
        <div class="card">
          <h2>Bilimsel Yöntem</h2>
          <h3>Veri</h3>
          <p><strong>${esc(ds.name)}</strong> — ${esc(ds.version_note)}</p>
          <p class="muted">${esc(ds.representative_n_note)}</p>
          <p class="muted">Girdi: ${esc(ds.input_field)} · Çıktı: ${esc(ds.output)}</p>
          <p class="muted">Sektör sınırlaması: ${esc(ds.sector_field_limitation)}</p>
          <p class="muted">TurkPhish v2 kullanıldı mı: ${ds.turkphish_v2_used ? "evet" : "hayır / kanıt yok"} — ${esc(ds.turkphish_v2_note || "")}</p>
          <h3>Modeller ve protokoller</h3>
          <p>${esc((d.models || []).join(", "))}</p>
          <ul>${Object.entries(d.protocols || {})
            .map(([k, v]) => `<li><strong>${esc(k)}</strong>: ${esc(v)}</li>`)
            .join("")}</ul>
          <h3>Pertürbasyon / H4-SAFE / Normalizasyon</h3>
          <p class="muted">${esc((d.perturbations && d.perturbations.note) || "")}</p>
          <p>Yöntemler: ${esc(((d.perturbations && d.perturbations.method_ids) || []).join(", "))}</p>
          <p>Kazananlar (validasyon): <span class="mono">${esc(JSON.stringify(d.normalization && d.normalization.winners))}</span></p>
          <h3>Metrikler</h3>
          <p>Birincil: ${esc(met.primary)} · Ayrıca: ${esc((met.also || []).join(", "))}</p>
          <p class="muted">PR-AUC: ${esc(met.pr_auc)}</p>
          <h3>Açıklanabilirlik sınırları</h3>
          <ul>${(d.explainability_limits || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
          <h3>Yeniden üretilebilirlik</h3>
          <p class="mono muted">engine=${esc(repro.engine)} · locks=${esc(repro.locks)} · registry=${esc((repro.registry_fp || "").slice(0, 16))}… · content=${esc((repro.content_fp || "").slice(0, 16))}…</p>
          <h3>Onay durumları</h3>
          <p>İnsan: ${esc((d.approvals && d.approvals.human_review) || "PENDING")} · Yayımlama: ${esc((d.approvals && d.approvals.publication_review) || "PENDING")}</p>
        </div>`;
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  async function renderSystem() {
    const el = $("#system");
    el.innerHTML = '<div class="loading">…</div>';
    try {
      const d = await api("/api/system");
      const arts = (d.artifacts && d.artifacts.artifacts) || [];
      el.innerHTML = `
        <div class="card">
          <h2>Sistem ve Model Bilgisi</h2>
          <div class="grid-3">
            <div class="metric"><div class="k">Uygulama</div><div class="v" style="font-size:1rem">${esc(d.app && d.app.name)}</div></div>
            <div class="metric"><div class="k">Sürüm</div><div class="v" style="font-size:1rem">${esc(d.app && d.app.version)}</div></div>
            <div class="metric"><div class="k">CPU politikası</div><div class="v" style="font-size:1rem">${d.cpu_only ? "yalnız CPU" : "—"}</div></div>
          </div>
          <p class="muted">Bind: ${esc(d.bind)} · CORS: ${esc(d.cors)} · Kişisel yol yok: ${esc(!d.paths_exposed)}</p>
          <p class="muted">content_fp eşleşmesi: ${esc(d.content_fingerprint_match)} · İnsan: ${esc(d.human_review_status)} · Yayımlama: ${esc(d.publication_review_status)}</p>
          <h3>Artefakt varlığı vs doğrulanmış hazırlık</h3>
          ${table(
            [
              { key: "key", label: "Anahtar" },
              { key: "exists", label: "Dosya var", fmt: (v) => (v ? "evet" : "hayır") },
              { key: "hash_match", label: "SHA eşleşmesi", fmt: (v) => (v === true ? "evet" : v === false ? "hayır" : "—") },
              { key: "verified_ready", label: "Doğrulanmış hazır", fmt: (v) => (v ? "evet" : "hayır") },
              { key: "actual_sha256_12", label: "SHA12" },
              { key: "size_bytes", label: "Boyut", fmt: (v) => (v == null ? "—" : String(v)) },
            ],
            arts
          )}
          <h3>Çıkarım durumu</h3>
          <p class="muted">Yüklenen klasik: ${esc(((d.inference && d.inference.classic_loaded) || []).join(", ") || "—")} ·
          BERTurk: ${esc((d.inference && d.inference.berturk_loaded_protocol) || "—")} ·
          son gecikme: ${fmt(d.inference && d.inference.last_latency_s, 3)}s ·
          RSS: ${d.inference && d.inference.last_rss_bytes != null ? esc(d.inference.last_rss_bytes) : "kullanılamıyor"}</p>
          <h3>Bilinen sınırlamalar</h3>
          <ul>${(d.known_limitations || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
        </div>`;
    } catch (e) {
      el.innerHTML = `<div class="error-box">${esc(e.message)}</div>`;
    }
  }

  const renderers = {
    overview: renderOverview,
    live: renderLive,
    compare: renderCompare,
    robust: renderRobust,
    heldout: renderHeldout,
    norm: renderNorm,
    explain: renderExplain,
    tokenizer: renderTokenizer,
    errors: renderErrors,
    explorer: renderExplorer,
    method: renderMethod,
    system: renderSystem,
  };

  $$("#nav button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.panel;
      showPanel(id);
      if (renderers[id]) renderers[id]();
    });
  });

  const menuBtn = $("#menu-toggle");
  if (menuBtn) {
    menuBtn.addEventListener("click", () => {
      $("#nav-drawer").classList.toggle("open");
    });
  }

  // Optional light theme preference only (non-sensitive)
  const themeBtn = $("#theme-toggle");
  if (themeBtn) {
    const pref = localStorage.getItem("pg_theme");
    if (pref === "light") document.documentElement.dataset.theme = "light";
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      document.documentElement.dataset.theme = next === "dark" ? "" : "light";
      localStorage.setItem("pg_theme", next === "dark" ? "dark" : "light");
    });
  }

  renderOverview();
})();

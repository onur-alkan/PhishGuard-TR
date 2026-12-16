# PhishGuard TR — Türkçe Oltalama E-postası Dayanıklılık Araştırması

**English:** Defensive research comparing Word TF-IDF + Logistic Regression, Char TF-IDF + Linear SVM, and BERTurk on Turkish phishing-email classification under controlled surface-text perturbations and an education held-out protocol. This repository ships scientific source code, privacy-safe frozen aggregates (**186** final conditions; **666** validation records), and a localhost evidence panel. Trained weights and raw emails are **not** redistributed.

**Panel version:** `0.2.3-r16`  
**Code license:** not selected (`NOASSERTION`). Third-party licenses still apply.  
**HUMAN_REVIEW_PENDING** · **PUBLICATION_REVIEW_PENDING**

Course packaging follows the supplied two-page project-rules transcription (local original PDF was unavailable during preparation).

---

## Amaç ve kapsam

Türkçe oltalama / güvenilir e-posta sınıflandırmasında klasik ve BERTurk tabanlı modellerin temiz performansını karşılaştırmak; kontrollü yüzeysel bozulmalar ve eğitimde görülmeyen **Education** held-out protokolü altında dayanıklılığı ölçmek; validasyonda seçilen test-zamanı normalizasyonunun etkisini raporlamak.

Bu depo bir saldırı üretim veya kaçınma optimizasyon aracı değildir. Pertürbasyon kodu **değerlendirme protokolü** içindir.

| | |
|---|---|
| **Girdi** | `email_without_url` — URL’ler çıkarılmış Türkçe gövde (H4-SAFE) |
| **Çıktı** | `legitimate` / `phishing` |

OLTA-TR sektör etiketleri **6 sentetik kategoridir**; gerçek dünya sektör dağılımı iddiası değildir.

---

## Mimari

```mermaid
flowchart LR
  Z[OLTA-TR v1] --> S[Split + leakage guards]
  S --> M[Word LR / Char SVM / BERTurk]
  M --> V[666 validation]
  V --> N[Norm winners]
  N --> F[186 final]
  F --> P[Frozen panel]
  M --> L[Live local artifacts]
```

---

## Veri ve modeller (atıflar)

**Dataset — OLTA-TR v1**  
Open-access Labeled Turkish Anti-phishing Email Dataset · DOI [10.5281/zenodo.19472163](https://doi.org/10.5281/zenodo.19472163) · CC BY 4.0 (documented; see `docs/DATA_SOURCE.md`, `docs/THIRD_PARTY_NOTICES.md`). Ham CSV bu pakette yoktur — Zenodo’dan edinin.

**Base model — BERTurk**  
[`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased) (HF card: MIT). Bu projedeki eğitim **revision pin’i UNVERIFIED**.

**TurkPhish v2:** dondurulmuş artefaktlarda eğitim korpusu olarak **kanıtlanmamıştır**.

---

## Temiz Macro-F1 (canonical 186)

İçerik FP: `554b3402c20f8f02591bc01d22e20b69909496e776e70324041cf445a56641e6`  
Public-derived (panel) FP: `f6bb201b9500abe7c20002fa6fd26d4c7de94876b6264d34d08c6b65cc3ebe16`

| Model | Protocol | Macro-F1 | Accuracy | n |
|-------|----------|----------|----------|---|
| berturk | normal | 0.9847902631068232 | 0.98541742617572 | 2743 |
| berturk | heldout | 0.9590673228528394 | 0.9602017937219731 | 3568 |
| char_tfidf_linearsvc | normal | 0.9851356111306798 | 0.985781990521327 | 2743 |
| char_tfidf_linearsvc | heldout | 0.948073368681993 | 0.9495515695067265 | 3568 |
| word_tfidf_logreg | normal | 0.9817312975574017 | 0.982500911410864 | 2743 |
| word_tfidf_logreg | heldout | 0.9207682643631004 | 0.922085201793722 | 3568 |

**PR-AUC / AP:** N/A.

**Norm kazananları (validation):** word normal `turkish_lower`, word heldout `identity`, char normal `collapse_whitespace`, char heldout `identity`, BERTurk her iki protokol `turkish_lower`.

**Protokol kilitleri:** `results/r6/r6_protocol_config.json` (SHA256 `ef37bf18…18678`), `results/r6/r6_perturbation_design.json` (SHA256 `2bf94a34…98f70`) — Lock A/B ile eşleşir. Split ID manifestleri bilinçli olarak **hariç**.

---

## Ekran görüntüleri

![Araştırma özeti](docs/screenshots/01_overview_desktop.png)

*Şekil 1 — Dondurulmuş özet (186 / 666), v0.2.3-r16.*

![Canlı — frozen unavailable](docs/screenshots/02_live_frozen_unavailable.png)

*Şekil 2 — Frozen-only: sentetik girdi ile canlı çıkarım kapalı (dürüst hata).*

![Canlı — yerel çıkarım](docs/screenshots/03_live_inference_local.png)

*Şekil 3 — Tam yerel mod (ağırlıklar mevcutken): Word TF-IDF+LR, sentetik toplantı duyurusu → `legitimate` (araştırma tahmini; güvenlik garantisi değil).*

![Model karşılaştırma](docs/screenshots/04_model_comparison.png)

*Şekil 4 — Temiz model×protokol Macro-F1.*

![Dayanıklılık](docs/screenshots/05_robustness.png)

*Şekil 5 — Dayanıklılık laboratuvarı (kabul edilmiş koşullar; canlı saldırı üretimi yok).*

![Açıklanabilirlik](docs/screenshots/06_explainability.png)

*Şekil 6 — Global katsayılar (ilişkisel, nedensel değil).*

![Tokenizer](docs/screenshots/07_tokenizer.png)

*Şekil 7 — Tokenizer özeti (temiz vs case_change high).*

---

## Çalıştırma

### A) Frozen-only (önerilen inceleme)

**Bağımlılık:** Python 3 stdlib. pip / torch / ağırlık **gerekmez**.  
**Test edilen:** Python 3.14.4.

```powershell
python -m research_panel.app --frozen-only --host 127.0.0.1 --port 8765
# veya
.\Start-PhishGuard-Frozen.ps1
```

```bash
python -m research_panel.app --frozen-only --host 127.0.0.1 --port 8765
```

`/api/infer` → HTTP **503**.

### B) Tam yerel / canlı çıkarım

Eksik artefaktlar (bu pakette yok):

1. OLTA-TR ham CSV → `data/raw/` (Zenodo)
2. Altı checkpoint → `experiments/r7_r9/local/…` (Lock B SHA256 ile doğrula)
3. BERTurk tokenizer/base önbelleği
4. `requirements.txt` ortamı (kayıtlı: sklearn 1.9.1, torch 2.14.1+cu130, transformers 5.24.1; CUDA indeks `https://download.pytorch.org/whl/cu130`)

**pip install bu turda yeniden test edilmedi.** Klon tek başına tüm sonuçları yeniden üretmez.

```powershell
python -m research_panel.app --host 127.0.0.1 --port 8765
```

---

## Sınırlılıklar

- Genel gerçek dünya performansı iddiası yok.
- PR-AUC N/A; SVM skoru olasılık değildir; BERTurk token attribution yok.
- R12 AI-assisted inceleme: **9 SUPPORTED_DESCRIPTIVE / 7 TENTATIVE_SEMANTIC** — **insan incelemesi PENDING**.
- Cursor / ChatGPT mühendislik ve inceleme desteği kullanıldı; metrikler deney artefaktlarındandır.
- Açık kaynak lisansı seçilmedi.

---

## Ağaç (özet)

```
src/                 bilimsel kaynak
research_panel/      localhost panel + safe_data
tests/               regresyon
docs/                metodoloji, kartlar, ekran görüntüleri
results/…            gizlilik-güvenli 186/666/kilitler/R12 pub-safe + R6 config
data/raw/.gitkeep    ham veri yok
experiments/…/.gitkeep  ağırlık yok
```

Ayrıntı: `docs/REPRODUCIBILITY.md`, `docs/METHODOLOGY.md`, `docs/RESULTS.md`, `docs/THIRD_PARTY_NOTICES.md`.

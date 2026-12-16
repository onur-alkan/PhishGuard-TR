#!/usr/bin/env python3
"""R12 technical closeout + R13 readiness handoff (no grading artifacts).

Records ChatGPT-assisted case review separately; does not claim human review.
Privacy-gates public exports; preserves private originals.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_gate_remediation as agr  # noqa: E402
import experiment_data as ed  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import r12_explainability_core as r12c  # noqa: E402
import run_final_evaluation_corrected_v2 as runner  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402
import training_common as tc  # noqa: E402

FINAL = ROOT / "results" / "final_evaluation_corrected_v2"
R12 = ROOT / "results" / "r12_explainability"
PRIVATE = R12 / "private"
PUB = R12 / "publication_safe"
ART = ROOT / "artifacts"
SOURCE_ARCHIVE_SHA = "2f7e9e5e0000279a938fa7a7bfe9619b2f9f633f27913db34b4673a3b6df597f"
ZIP_PATH = ART / "R12_CLOSEOUT_REVIEW.zip"
MANIFEST_PATH = ART / "R12_CLOSEOUT_REVIEW_MANIFEST.json"

# AI-assisted interpretations keyed by local_ref (verbatim notes).
AI_REVIEW: dict[str, dict[str, str]] = {
    "R12X007_false_positive": {
        "AI_review_status": "TENTATIVE_SEMANTIC",
        "proposed_category": "institutional_language_overlap",
        "note_tr": (
            "Kayıt onayı, bağlantı ve portal erişimi ifadeleri olağan kurumsal iletişim "
            "ile oltalama dilinin örtüşmesine işaret edebilir; üç koşulda yanlış pozitif sürmüştür."
        ),
        "true_class_code": "G",
        "sequence": "O/O/O",
    },
    "R12X011_false_negative": {
        "AI_review_status": "TENTATIVE_SEMANTIC",
        "proposed_category": "benign_looking_education_notice",
        "note_tr": (
            "Sınava hazırlık ve materyal duyurusu görünümü mevcuttur; bozulmuş koşulda doğru "
            "olan karar turkish_lower sonrasında yanlış negatife dönmüştür."
        ),
        "true_class_code": "O",
        "sequence": "G/O/G",
    },
    "R12X005_clean_correct_to_perturbed_wrong": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "case_change_sensitivity",
        "note_tr": (
            "Akademik bildiri duyurusu case_change altında yanlış pozitif olmuş, turkish_lower "
            "sonrasında doğru karar geri gelmiştir; mekanizma kanıtlanmış değildir."
        ),
        "true_class_code": "G",
        "sequence": "G/O/G",
    },
    "R12X001_perturbed_wrong_to_normalized_correct": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "normalization_recovery",
        "note_tr": (
            "Bildiri kayıt duyurusunda turkish_lower uygulanan koşulda doğru karar geri kazanılmıştır."
        ),
        "true_class_code": "G",
        "sequence": "G/O/G",
    },
    "R12X012_perturbed_correct_to_normalized_wrong": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "normalization_harm",
        "note_tr": (
            "Seminer duyurusu görünümündeki oltalama etiketli örnekte turkish_lower sonrasında "
            "doğru karar yanlış negatife dönmüştür."
        ),
        "true_class_code": "O",
        "sequence": "G/O/G",
    },
    "R12X003_persistent_error": {
        "AI_review_status": "TENTATIVE_SEMANTIC",
        "proposed_category": "persistent_institutional_language_overlap",
        "note_tr": (
            "Profil tamamlama ve kayıt onaylama ifadeleri oltalama diliyle örtüşebilir; "
            "yanlış pozitif üç koşulda sürmüştür."
        ),
        "true_class_code": "G",
        "sequence": "O/O/O",
    },
    "R12X013_heldout_education_error": {
        "AI_review_status": "TENTATIVE_SEMANTIC",
        "proposed_category": "heldout_education_notice_error",
        "note_tr": (
            "Eğitim semineri görünümündeki oltalama etiketli örnek temiz ve normalize koşullarda "
            "yanlış negatiftir. Sektörün hataya neden olduğu tek örnekten çıkarılamaz."
        ),
        "true_class_code": "O",
        "sequence": "G/O/G",
    },
    "R12X018_model_disagreement": {
        "AI_review_status": "ADDITIONAL_EVIDENCE_REQUIRED",
        "proposed_category": "persistent_false_positive_disagreement_unverified",
        "note_tr": (
            "BERTurk üç koşulda yanlış pozitiftir. Diğer modelin aynı örnek ve koşuldaki tahmini "
            "olmadan modeller arası uyuşmazlık iddiası doğrulanamaz."
        ),
        "true_class_code": "G",
        "sequence": "O/O/O",
    },
    "R12X050_false_positive": {
        "AI_review_status": "TENTATIVE_SEMANTIC",
        "proposed_category": "institutional_document_language_overlap",
        "note_tr": (
            "Kurumsal teknik rapor ve bağlantı paylaşımı görünümü mevcuttur; üç koşulda yanlış "
            "pozitif sürmüştür."
        ),
        "true_class_code": "G",
        "sequence": "O/O/O",
    },
    "R12X057_false_negative": {
        "AI_review_status": "TENTATIVE_SEMANTIC",
        "proposed_category": "benign_looking_retail_notice",
        "note_tr": (
            "İndirim ve kampanya duyurusu görünümündeki oltalama etiketli örnekte turkish_lower "
            "sonrası doğru karar korunmamıştır."
        ),
        "true_class_code": "O",
        "sequence": "G/O/G",
    },
    "R12X046_clean_correct_to_perturbed_wrong": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "case_change_sensitivity",
        "note_tr": (
            "Sınav takvimi duyurusu harf değişiminde yanlış pozitif olmuş, turkish_lower "
            "uygulanan koşulda doğru karar geri gelmiştir."
        ),
        "true_class_code": "G",
        "sequence": "G/O/G",
    },
    "R12X044_perturbed_wrong_to_normalized_correct": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "normalization_recovery",
        "note_tr": (
            "Eğitimde dijital dönüşüm semineri duyurusunda turkish_lower uygulanan koşulda "
            "doğru karar geri kazanılmıştır."
        ),
        "true_class_code": "G",
        "sequence": "G/O/G",
    },
    "R12X035_false_positive": {
        "AI_review_status": "TENTATIVE_SEMANTIC",
        "proposed_category": "institutional_document_language_overlap",
        "note_tr": (
            "Teknik belge güncellemesi görünümünde üç koşulda yanlış pozitif sürmüştür. "
            "Alıntıdaki kişi adı yayın kopyasından çıkarılmalıdır."
        ),
        "true_class_code": "G",
        "sequence": "O/O/O",
    },
    "R12X042_false_negative": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "clean_false_negative_recovery",
        "note_tr": (
            "Yazılım sürümü güncellemesi görünümündeki oltalama etiketli örnekte temiz karar "
            "yanlış, bozulmuş ve collapse_whitespace sonrası karar doğrudur; normalizasyon tek "
            "başına geri kazanım sağlamış gibi yazılmamalıdır."
        ),
        "true_class_code": "O",
        "sequence": "G/O/O",
    },
    "R12X034_clean_correct_to_perturbed_wrong": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "persistent_after_perturbation",
        "note_tr": (
            "Teknik rapor duyurusunda bozulma ile oluşan yanlış pozitif collapse_whitespace "
            "sonrasında da sürmüştür."
        ),
        "true_class_code": "G",
        "sequence": "G/O/O",
    },
    "R12X033_perturbed_wrong_to_normalized_correct": {
        "AI_review_status": "SUPPORTED_DESCRIPTIVE",
        "proposed_category": "whitespace_normalization_recovery",
        "note_tr": (
            "Proje güncellemesi duyurusunda collapse_whitespace uygulanan koşulda doğru karar "
            "geri gelmiştir; küçük harf dönüşümü olarak sunulmamalıdır."
        ),
        "true_class_code": "G",
        "sequence": "G/O/G",
    },
}


def load_selected() -> list[dict]:
    path = R12 / "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl"
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def seq_from_evidence(ev: dict, y_true: int) -> str:
    def letter(pred: int) -> str:
        return "G" if int(pred) == int(y_true) else "O"

    # User encoding: G=legitimate dataset class display in table is true class code;
    # sequence = clean/case/norm predictions as G if matches true label else O... 
    # Looking at table: for true G (legit=0), sequence O/O/O means all preds phishing (wrong).
    # For true O (phish=1), G/O/G means clean wrong(legit), pert correct(phish), norm wrong(legit).
    # So G in sequence = predicted legitimate (0), O = predicted phishing (1). NOT correctness!
    mapping = {0: "G", 1: "O"}
    return "/".join(
        [
            mapping[int(ev["clean_pred"])],
            mapping[int(ev["case_change_high_pred"])],
            mapping[int(ev["norm_pred"])],
        ]
    )


def write_ai_review(selected: list[dict]) -> tuple[list[dict], dict]:
    PRIVATE.mkdir(parents=True, exist_ok=True)
    by_ref = {r["local_ref"]: r for r in selected}
    missing = [k for k in AI_REVIEW if k not in by_ref]
    extra = [r["local_ref"] for r in selected if r["local_ref"] not in AI_REVIEW]
    if missing or extra:
        raise RuntimeError(f"local_ref_mismatch missing={missing} extra={extra}")

    out_rows: list[dict] = []
    for ref, ai in AI_REVIEW.items():
        src = by_ref[ref]
        ev = src["observed_evidence"]
        observed_seq = seq_from_evidence(ev, src["y_true"])
        expected_seq = ai["sequence"]
        true_code = "G" if src["y_true"] == 0 else "O"
        row = {
            "local_ref": ref,
            "model_id": src["model_id"],
            "protocol": src["protocol"],
            "condition_id": src["condition_id"],
            "y_true": src["y_true"],
            "y_true_name": src["y_true_name"],
            "y_true_code_G_legit_O_phish": true_code,
            "y_pred_on_condition": src["y_pred"],
            "observed_evidence": ev,
            "prediction_sequence_clean_case_norm": observed_seq,
            "ai_table_sequence": expected_seq,
            "sequence_match_ai_table": observed_seq == expected_seq,
            "true_class_code_match_ai_table": true_code == ai["true_class_code"],
            "error_or_transition": src["error_or_transition"],
            "reviewer_type": "AI_ASSISTED",
            "reviewer_identity": "ChatGPT",
            "review_date": "2026-12-16",
            "review_scope": "exported_excerpt_and_recorded_predictions",
            "source_archive_sha256": SOURCE_ARCHIVE_SHA,
            "AI_review_status": ai["AI_review_status"],
            "proposed_category": ai["proposed_category"],
            "note_tr": ai["note_tr"],
            "human_review_status": "PENDING",
            "not_human_annotation": True,
            "not_independent_label_validation": True,
            "not_causal_attribution": True,
            "excerpt_limited_not_full_email_audit": True,
        }
        out_rows.append(row)

    path = PRIVATE / "R12_AI_ASSISTED_CASE_REVIEW.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    status_counts = Counter(r["AI_review_status"] for r in out_rows)
    # purposive sample correct rates (not general performance)
    n = len(selected)
    clean_ok = sum(
        1 for r in selected if r["observed_evidence"]["clean_pred"] == r["y_true"]
    )
    pert_ok = sum(
        1
        for r in selected
        if r["observed_evidence"]["case_change_high_pred"] == r["y_true"]
    )
    norm_ok = sum(
        1 for r in selected if r["observed_evidence"]["norm_pred"] == r["y_true"]
    )
    summary = {
        "n": n,
        "AI_review_status_counts": dict(status_counts),
        "by_model": dict(Counter(r["model_id"] for r in selected)),
        "by_protocol": dict(Counter(r["protocol"] for r in selected)),
        "by_true_class": dict(Counter(r["y_true_name"] for r in selected)),
        "heldout_all_berturk": all(
            r["model_id"] == "berturk" for r in selected if r["protocol"] == "heldout"
        ),
        "purposive_sample_correct_counts_not_general_performance": {
            "clean": f"{clean_ok}/{n}",
            "perturbed": f"{pert_ok}/{n}",
            "normalized": f"{norm_ok}/{n}",
        },
        "all_sequence_match_ai_table": all(r["sequence_match_ai_table"] for r in out_rows),
        "all_true_code_match": all(r["true_class_code_match_ai_table"] for r in out_rows),
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
    }

    md = [
        "# R12 Yapay Zekâ Destekli Örnek İncelemesi (Özet)",
        "",
        "**Bu belge insan incelemesi değildir.** `reviewer_type=AI_ASSISTED`, "
        "`reviewer_identity=ChatGPT`, tarih 2026-12-16.",
        "",
        "Kapsam: dışa aktarılmış alıntı + kayıtlı tahminler. Bağımsız etiket doğrulaması, "
        "yeniden çıkarım veya nedensel atıf değildir. Kaynak arşiv SHA256: "
        f"`{SOURCE_ARCHIVE_SHA}`.",
        "",
        f"- Kayıt sayısı: **{n}**",
        f"- AI_review_status: `{summary['AI_review_status_counts']}`",
        f"- Model dağılımı: `{summary['by_model']}`",
        f"- Protokol: `{summary['by_protocol']}` (heldout tamamı BERTurk: {summary['heldout_all_berturk']})",
        f"- Gerçek sınıf: `{summary['by_true_class']}`",
        f"- Amaçlı hata örnekleminde doğru tahmin (genel performans değildir): "
        f"temiz {clean_ok}/{n}, bozulmuş {pert_ok}/{n}, normalize {norm_ok}/{n}",
        "",
        "## Durum tanımları",
        "- **SUPPORTED_DESCRIPTIVE**: kayıtlı geçiş ile betimsel ifade uyumlu; etiket/gerekçe bağımsız doğrulanmış değildir.",
        "- **TENTATIVE_SEMANTIC**: yalnızca metin düzeyinde olası yorum.",
        "- **ADDITIONAL_EVIDENCE_REQUIRED**: desteklenmeyen iddia yayımlanmamalı / doğrulanmalı.",
        "",
        "İnsan incelemesi: **PENDING**. Ham alıntılar özel alanda kalır.",
        "",
    ]
    (PRIVATE / "R12_AI_ASSISTED_CASE_REVIEW_OZET_TR.md").write_text(
        "\n".join(md) + "\n", encoding="utf-8"
    )
    r12c.save_json(PRIVATE / "R12_AI_ASSISTED_CASE_REVIEW_SUMMARY.json", summary)
    return out_rows, summary


def verify_x018_disagreement(selected: list[dict]) -> dict:
    """Verify model disagreement for R12X018 using locked vectors; no new inference."""
    x018 = next(r for r in selected if r["local_ref"] == "R12X018_model_disagreement")
    ext = [
        json.loads(l)
        for l in (PRIVATE / "R12_REPRESENTATIVE_EXAMPLES_EXTENDED.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    # Same-content companion from extended set (word LR)
    companions = [
        r
        for r in ext
        if r.get("content_sha256_12")
        == next(
            (e.get("content_sha256_12") for e in ext if e["local_ref"] == "R12X018_model_disagreement"),
            None,
        )
        and r["local_ref"] != "R12X018_model_disagreement"
    ]
    # Prefer content-hash join from extended
    x018_ext = next(e for e in ext if e["local_ref"] == "R12X018_model_disagreement")
    hash12 = x018_ext.get("content_sha256_12")
    same_hash = [e for e in ext if e.get("content_sha256_12") == hash12]

    # Reconstruct index from locked clean texts (CPU, no model forward)
    ftg.assert_final_evaluation_access(["test"], purpose="final_evaluation")
    loaded = ed.load_final_partition_examples("normal")
    texts, labels = ed.texts_and_labels(loaded["test"])
    idx = None
    for i, t in enumerate(texts):
        h12 = hashlib.sha256(t.encode("utf-8")).hexdigest()[:12]
        if h12 == hash12:
            idx = i
            break

    preds = r12c.load_json(PRIVATE / "prediction_vectors_focus_conditions.json")
    result: dict[str, Any] = {
        "local_ref": "R12X018_model_disagreement",
        "content_sha256_12_private_only": hash12,
        "index_resolved": idx is not None,
        "y_true": int(x018["y_true"]),
        "verified": False,
        "publishable_claim": None,
        "private_comparator_preds": {},
    }
    if idx is None:
        result["status"] = "UNVERIFIED_INDEX_NOT_FOUND"
        result["omit_disagreement_claim_from_public_reports"] = True
        return result

    assert labels[idx] == x018["y_true"]
    clean_preds = {
        m: int(preds[f"{m}|normal|clean"][idx])
        for m in ("berturk", "word_tfidf_logreg", "char_tfidf_linearsvc")
    }
    result["private_comparator_preds"] = {
        "condition": "normal|clean",
        "record_ordinal_private": idx,
        "preds": clean_preds,
        "extended_same_hash_refs": [e["local_ref"] for e in same_hash],
    }
    disagree = len(set(clean_preds.values())) > 1
    result["verified"] = bool(disagree and clean_preds["berturk"] == 1)
    if result["verified"]:
        result["status"] = "VERIFIED_FROM_LOCKED_VECTORS"
        result["publishable_claim"] = (
            "Aynı kilitli normal/clean kayıtta BERTurk phishing, Word LR legitimate "
            "tahmin etmiştir (Char SVM: "
            f"{'phishing' if clean_preds['char_tfidf_linearsvc']==1 else 'legitimate'}). "
            "Bu, amaçlı örnek düzeyinde modeller arası uyuşmazlığın kilitli vektörlerle "
            "doğrulandığını gösterir; genel anlaşmazlık oranı değildir."
        )
        result["omit_disagreement_claim_from_public_reports"] = False
        # Update AI note privately: escalate status for disagreement claim only
        result["ai_status_update_private"] = (
            "ADDITIONAL_EVIDENCE_REQUIRED note superseded for disagreement fact; "
            "semantic category remains non-causal. Public text uses verified aggregate statement only."
        )
    else:
        result["status"] = "UNVERIFIED_NO_DISAGREEMENT_IN_VECTORS"
        result["omit_disagreement_claim_from_public_reports"] = True

    r12c.save_json(PRIVATE / "R12X018_DISAGREEMENT_VERIFICATION.json", result)
    return result


def mask_x035_in_derived_copies(selected: list[dict]) -> dict:
    """Mask personal name only in derived sharing copies; keep private originals."""
    name_pat = re.compile(r"Murat\s+Yılmaz", re.IGNORECASE)
    masked_count = 0

    def mask_text(s: str) -> str:
        nonlocal masked_count
        if name_pat.search(s or ""):
            masked_count += 1
            return name_pat.sub("[İSİM]", s)
        return s

    # Update main derived JSONL (sharing copy) — private extended untouched
    out = []
    for r in selected:
        rr = dict(r)
        if r["local_ref"].startswith("R12X035"):
            rr["privacy_safe_excerpt"] = mask_text(rr.get("privacy_safe_excerpt", ""))
            rr["name_masked_in_derived_copy"] = True
        out.append(rr)
    with (R12 / "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Human pending worksheet at R12 root (still not public) — mask X035
    pending = R12 / "R12_HUMAN_REVIEW_SELECTED_PENDING.csv"
    if pending.exists():
        with pending.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if str(row.get("local_ref", "")).startswith("R12X035"):
                row["privacy_safe_excerpt"] = mask_text(row.get("privacy_safe_excerpt", ""))
        if rows:
            with pending.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    # Scan other selected excerpts for obvious person-like signatures (report only)
    suspect = []
    for r in out:
        ex = r.get("privacy_safe_excerpt") or ""
        if re.search(r"(?i)\b(sayın\s+)?[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\s*$", ex.strip()[-80:] if ex else ""):
            if "İSİM" not in ex and r["local_ref"].startswith("R12X035"):
                pass
            elif re.search(r"[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+", ex) and "Departman" in ex:
                if r["local_ref"].startswith("R12X035") and "[İSİM]" in ex:
                    continue
                suspect.append(r["local_ref"])
    return {
        "x035_masked_in_derived": True,
        "mask_replacements_applied": masked_count,
        "private_originals_unaltered": True,
        "automated_masking_is_not_full_privacy_audit": True,
        "other_suspect_refs_for_human_privacy_pass": sorted(set(suspect)),
    }


def scrub_unk_zero_claims() -> None:
    corrected_block = """### Measured population tokenizer stats (corrected UNK; BERTurk; full locked test)
- normal / clean: unk_count=1, unk_rate=4.701833e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=79.54, trunc_rate=0.1134 (denom=n_texts), frag=1.551
- normal / case_change_high: unk_count=3, unk_rate=5.567774e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=198.43, trunc_rate=0.7798 (denom=n_texts), frag=3.937
- normal / case_change_high_plus_turkish_lower: unk_count=1, unk_rate=4.761202e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=78.57, trunc_rate=0.1061 (denom=n_texts), frag=1.530
- heldout / clean: unk_count=1, unk_rate=3.776692e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=76.21, trunc_rate=0.1017 (denom=n_texts), frag=1.571
- heldout / case_change_high: unk_count=3, unk_rate=4.515760e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=188.19, trunc_rate=0.7475 (denom=n_texts), frag=3.943
- heldout / case_change_high_plus_turkish_lower: unk_count=1, unk_rate=3.843892e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=74.91, trunc_rate=0.0950 (denom=n_texts), frag=1.541

Önceki sıfır-UNK iddiası geri çekilmiştir (R12-F01). Bu ölçümler ilişkilendiricidir; nedensel değildir.
Figures: `figures/berturk_tokenizer_mean_tokens_before_trunc.png`, `figures/berturk_tokenizer_truncation_pct.png`.
"""
    for path in [
        R12 / "R12_EXPLAINABILITY_REPORT.md",
        PUB / "R12_EXPLAINABILITY_REPORT.md",
    ]:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        # Drop obsolete unk_rate≈0.000000 bullet lines
        lines = []
        for ln in text.splitlines():
            if "unk_rate≈0.000000" in ln or "unk_rate≈0.0" in ln:
                continue
            lines.append(ln)
        text = "\n".join(lines)
        if "### Measured population tokenizer stats" in text:
            pre, rest = text.split("### Measured population tokenizer stats", 1)
            if "## Metric consistency" in rest:
                _, post = rest.split("## Metric consistency", 1)
                text = pre.rstrip() + "\n\n" + corrected_block + "\n## Metric consistency" + post
            else:
                # replace first measured section heuristically
                text = pre.rstrip() + "\n\n" + corrected_block
        text = text.replace(
            "Prior zero-UNK claim withdrawn pending this corrected measurement.",
            "Prior zero-UNK claim withdrawn; see corrected UNK counts/rates above.",
        )
        path.write_text(text.rstrip() + "\n", encoding="utf-8")


def privacy_gate_publication(
    x018: dict, ai_summary: dict, mask_info: dict
) -> dict:
    PUB.mkdir(parents=True, exist_ok=True)
    # Remove excerpt / pending worksheet from publication_safe staging
    for name in [
        "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl",
        "R12_HUMAN_REVIEW_SELECTED_PENDING.csv",
        "R12_LOCAL_CONTRIBUTIONS.csv",
    ]:
        p = PUB / name
        if p.exists():
            p.unlink()

    # Remove local contribution / sensitive feature figures uncertainty: keep global coef figs;
    # exclude local_* figures from pub if any
    fig_pub = PUB / "figures"
    if fig_pub.exists():
        for p in fig_pub.glob("local_*"):
            p.unlink()

    # Conservative allowlist
    allow = [
        "R12_TOKENIZER_SUMMARY.csv",
        "R12_ERROR_SUMMARY.csv",
        "R12_PAIRED_TRANSITIONS.csv",
        "R12_EXAMPLE_SELECTION_RULE.json",
        "R12_ANALYSIS_COVERAGE.json",
        "R12_EVIDENCE_INTEGRITY.json",
        "R12_REPORT_READY_FINDINGS_TR.md",
        "R12_EXPLAINABILITY_REPORT.md",
        "R12_ERROR_ANALYSIS_REPORT.md",
        "R12_LIMITATIONS.md",
        "R12_TOKENIZER_FIGURE_CAPTIONS.json",
        "R12_AGGREGATE_ERROR_VIEW.json",
        "R12_CLOSEOUT_STATUS.json",
        "R13_READINESS_INVENTORY.json",
        "FINAL_RESOURCE_SUMMARY_CORRECTED.json",
        "figures/berturk_tokenizer_mean_tokens_before_trunc.png",
        "figures/berturk_tokenizer_mean_tokens_before_trunc.pdf",
        "figures/berturk_tokenizer_truncation_pct.png",
        "figures/berturk_tokenizer_truncation_pct.pdf",
        "figures/normalization_help_vs_harm.png",
        "figures/normalization_help_vs_harm.pdf",
    ]
    # Keep global coef PNGs only if present (feature strings already safe-labeled)
    for p in (PUB / "figures").glob("global_coef_*.png") if (PUB / "figures").exists() else []:
        allow.append(f"figures/{p.name}")

    # Non-sensitive aggregate error view (no excerpts)
    agg = {
        "scope": "purposive_selected_16_not_population_performance",
        "n": ai_summary["n"],
        "by_model": ai_summary["by_model"],
        "by_protocol": ai_summary["by_protocol"],
        "by_true_class": ai_summary["by_true_class"],
        "AI_review_status_counts": ai_summary["AI_review_status_counts"],
        "purposive_correct": ai_summary[
            "purposive_sample_correct_counts_not_general_performance"
        ],
        "x018_disagreement_verified": bool(x018.get("verified")),
        "x018_publishable_claim": x018.get("publishable_claim")
        if x018.get("verified")
        else None,
        "human_review_status": "PENDING",
        "publication_review_status": "PENDING",
        "excerpts_included": False,
    }
    r12c.save_json(R12 / "R12_AGGREGATE_ERROR_VIEW.json", agg)
    r12c.save_json(PUB / "R12_AGGREGATE_ERROR_VIEW.json", agg)

    inv = {
        "publication_safe_root": "results/r12_explainability/publication_safe/",
        "allowlist": allow,
        "excluded": [
            "private/*",
            "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl",
            "R12_HUMAN_REVIEW_*",
            "R12_AI_ASSISTED_CASE_REVIEW*",
            "prediction vectors",
            "local contributions CSV/figures",
            "raw/partial excerpts pending privacy/licensing approval",
            "model weights",
            "pred caches",
            "machine-specific logs",
            "embedded archive sha in status",
        ],
        "publication_review_status": "PENDING",
        "privacy_licensing_approval": "NOT_CLAIMED",
        "automated_masking_complete_audit": False,
        "x035_name_masked_in_derived_copies": mask_info.get("x035_masked_in_derived"),
        "note": "Conservative allowlist. Release review still pending.",
    }
    r12c.save_json(R12 / "R12_PUBLICATION_SAFE_INVENTORY.json", inv)
    r12c.save_json(PUB / "R12_PUBLICATION_SAFE_INVENTORY.json", inv)

    # Ensure generator note file so future packaging doesn't reintroduce
    note = {
        "do_not_copy_into_publication_safe": [
            "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl",
            "R12_HUMAN_REVIEW_SELECTED_PENDING.csv",
            "R12_HUMAN_REVIEW_WORKSHEET_TEMPLATE.csv",
            "R12_LOCAL_CONTRIBUTIONS.csv",
            "private/*",
        ],
        "reason": "excerpts_and_pending_human_review_require_privacy_licensing_approval",
    }
    r12c.save_json(R12 / "R12_PUBLIC_EXPORT_GENERATOR_GUARDS.json", note)
    return inv


def update_reports(x018: dict, ai_summary: dict) -> None:
    # Findings TR
    claim = ""
    if x018.get("verified") and x018.get("publishable_claim"):
        claim = f"\n- Doğrulanmış modeller arası uyuşmazlık (R12X018, kilitli vektörler): {x018['publishable_claim']}\n"
    else:
        claim = (
            "\n- R12X018 modeller arası uyuşmazlık iddiası: **doğrulanamadı / yayımlanmadı** "
            "(ADDITIONAL_EVIDENCE veya vektör uyuşmazlığı yok).\n"
        )

    tr = f"""# R12 Rapor-Hazır Bulgular (Teknik kapanış)

Betimsel post-hoc çözümleme; birincil metrikler değişmez.

## İnceleme durumu
- **İnsan incelemesi:** PENDING (yapay zekâ incelemesi insan incelemesinin yerine geçmez).
- **YZ destekli örnek incelemesi:** tamamlandı (`reviewer_type=AI_ASSISTED`, ChatGPT, 2026-12-16); özel alanda.
- **Yayımlama incelemesi:** PENDING. Onaysız alıntılar kamuya açık dışa aktarımda yoktur.

## Amaçlı 16 örnek (genel performans değildir)
- Model: {ai_summary['by_model']}
- Protokol: {ai_summary['by_protocol']} (heldout tamamı BERTurk: {ai_summary['heldout_all_berturk']})
- Sınıf: {ai_summary['by_true_class']}
- AI_review_status sayımları: {ai_summary['AI_review_status_counts']}
- Doğru tahmin (örneklem içi): {ai_summary['purposive_sample_correct_counts_not_general_performance']}
{claim}
## Olgusal vs doğrulanmamış
- **SUPPORTED_DESCRIPTIVE**: kayıtlı geçiş–betim uyumu (bağımsız etiket doğrulaması değil).
- **TENTATIVE_SEMANTIC**: metin düzeyinde olası yorum; insan doğrulaması yok.
- **ADDITIONAL_EVIDENCE_REQUIRED**: desteklenmeyen iddia panelde olgu gibi sunulmamalı.

## Tokenizer (düzeltilmiş UNK)
UNK sayımı R12-F01 ile düzeltildi; sıfır-UNK iddiası geçersizdir. Ayrıntı: `R12_TOKENIZER_SUMMARY.csv` ve explainability raporu.

## Sınırlılıklar
- Katsayılar / tokenizer istatistikleri nedensel değildir.
- Regex maskeleme tam gizlilik denetimi değildir.
- Alıntılar özel alanda; lisans/gizlilik onayı olmadan yayımlanmaz.
"""
    (R12 / "R12_REPORT_READY_FINDINGS_TR.md").write_text(tr, encoding="utf-8")
    (PUB / "R12_REPORT_READY_FINDINGS_TR.md").write_text(tr, encoding="utf-8")

    lim_path = R12 / "R12_LIMITATIONS.md"
    lim = lim_path.read_text(encoding="utf-8")
    if "AI_ASSISTED_CASE_REVIEW" not in lim:
        lim += (
            "\n## Closeout (2026-12-16)\n"
            "- AI-assisted case review is separate from human review; human_review_status remains PENDING.\n"
            "- Unapproved excerpts excluded from publication_safe staging.\n"
            "- Obsolete zero-UNK report rows removed; use corrected UNK rates with explicit denominators.\n"
            "- Automated name masking is not a complete privacy/licensing audit.\n"
        )
    lim_path.write_text(lim, encoding="utf-8")
    shutil.copy2(lim_path, PUB / "R12_LIMITATIONS.md")


def freeze_check() -> dict:
    val_fp = agr.condition_set_fingerprint(ROOT / ftg.CORRECTED_VALIDATION_CONDITIONS_REL)
    reg = runner.build_condition_registry()["registry_sha256"]
    models = {
        k: agr.sha256_file(ROOT / meta["checkpoint"])
        for k, meta in ftg.LOCK_B_ARTIFACT_PATHS.items()
    }
    winners = runner.load_winners()
    out = {
        "n_final": len(list((FINAL / "conditions").glob("*.json"))),
        "validation_fp": val_fp,
        "validation_ok": val_fp == ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
        "registry_sha256": reg,
        "registry_ok": reg == ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
        "lock_a": agr.sha256_file(ROOT / "results/r6/r6_protocol_lock.json"),
        "lock_b": agr.sha256_file(ftg.final_eval_lock_b_path(ROOT)),
        "models": models,
        "winners": {f"{m}|{p}": w for (m, p), w in winners.items()},
        "historical_fingerprint_invented": False,
    }
    # compare to prior integrity file if present
    prior = R12 / "R12_EVIDENCE_INTEGRITY.json"
    if prior.exists():
        p = r12c.load_json(prior)
        out["prior_privacy_safe_content_fp"] = p.get(
            "current_final_conditions_privacy_safe_content_fingerprint"
        )
    out["ok"] = (
        out["n_final"] == 186
        and out["validation_ok"]
        and out["registry_ok"]
        and out["winners"]
        == {
            "word_tfidf_logreg|normal": "turkish_lower",
            "word_tfidf_logreg|heldout": "identity",
            "char_tfidf_linearsvc|normal": "collapse_whitespace",
            "char_tfidf_linearsvc|heldout": "identity",
            "berturk|normal": "turkish_lower",
            "berturk|heldout": "turkish_lower",
        }
    )
    return out


def run_lightweight_tests() -> dict:
    sys.path.insert(0, str(ROOT / "tests"))
    import test_r12_explainability as t

    names = [n for n in dir(t) if n.startswith("test_")]
    for n in names:
        getattr(t, n)()
    # publication guards
    assert not (PUB / "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl").exists()
    assert not (PUB / "R12_HUMAN_REVIEW_SELECTED_PENDING.csv").exists()
    assert (PRIVATE / "R12_AI_ASSISTED_CASE_REVIEW.jsonl").is_file()
    exp = (R12 / "R12_EXPLAINABILITY_REPORT.md").read_text(encoding="utf-8")
    assert "unk_rate≈0.000000" not in exp
    st = r12c.load_json(R12 / "R12_CLOSEOUT_STATUS.json") if (R12 / "R12_CLOSEOUT_STATUS.json").exists() else {}
    return {"ok": True, "n_tests": len(names), "unk_zero_rows_absent": True}


def r13_readiness_inventory() -> dict:
    import importlib.util
    import shutil as sh

    def has(mod: str) -> bool:
        return importlib.util.find_spec(mod) is not None

    inv = {
        "stage": "R13_PHISHGUARD_TR_RESEARCH_EDITION_PREP",
        "panel_implemented_in_this_step": False,
        "grading_artifacts_in_this_step": False,
        "inference_entrypoints": {
            "classical_load": "src/run_r10_r11_validation.py::load_classic",
            "classical_predict": "src/run_r10_r11_validation.py::predict_classic",
            "berturk_load": "src/run_r10_r11_validation.py::load_berturk",
            "berturk_predict": "src/run_r10_r11_validation.py::predict_berturk",
            "h4_safe": "src/input_policy.py::apply_h4_safe",
            "normalization": "src/test_time_normalization.py::apply_candidate / apply_to_texts",
            "perturb_v2": "src/perturbation_engine_corrected_candidate.py::perturb_record_corrected",
            "r12_local_contrib": "src/r12_explainability_core.py::local_linear_contributions",
        },
        "frozen_evidence_sources": {
            "final_conditions": "results/final_evaluation_corrected_v2/conditions/",
            "final_tables": "results/final_evaluation_corrected_v2/tables/",
            "final_figures": "results/final_evaluation_corrected_v2/figures/",
            "r12_aggregates": [
                "results/r12_explainability/R12_ERROR_SUMMARY.csv",
                "results/r12_explainability/R12_PAIRED_TRANSITIONS.csv",
                "results/r12_explainability/R12_TOKENIZER_SUMMARY.csv",
                "results/r12_explainability/R12_AGGREGATE_ERROR_VIEW.json",
            ],
            "publication_safe": "results/r12_explainability/publication_safe/",
        },
        "runtime_dependencies_installed": {
            "torch": has("torch"),
            "transformers": has("transformers"),
            "sklearn": has("sklearn"),
            "joblib": has("joblib"),
            "streamlit": has("streamlit"),
            "plotly": has("plotly"),
            "matplotlib": has("matplotlib"),
            "pandas": has("pandas"),
        },
        "resources": {
            "disk_free_c_gib": sh.disk_usage("C:/").free / (1024**3),
            "min_free_floor_gib": 8.0,
            "berturk_checkpoint_approx_gib_each": 1.26,
            "constraint_lazy_load_one_berturk_at_a_time": True,
            "constraint_cpu_classical_preferred": True,
            "constraint_no_external_upload": True,
            "constraint_local_first_read_only_frozen_evidence": True,
        },
        "deployment_constraints": [
            "Separate live inference UI state from frozen final-test metrics",
            "Do not store user emails by default",
            "Do not present SVM margins as probabilities",
            "No fake metrics; missing artifacts must fail honestly",
            "Optional Streamlit not installed yet — install only if approved in separate env/requirements-demo",
        ],
    }
    r12c.save_json(R12 / "R13_READINESS_INVENTORY.json", inv)
    r12c.save_json(PUB / "R13_READINESS_INVENTORY.json", inv)
    return inv


def package_closeout_zip() -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    files: list[Path] = []
    for fp in PUB.rglob("*"):
        if not fp.is_file():
            continue
        rel = str(fp.relative_to(ROOT)).replace("\\", "/")
        # hard exclude
        if any(
            x in rel
            for x in (
                "REPRESENTATIVE_EXAMPLES",
                "HUMAN_REVIEW",
                "AI_ASSISTED",
                "LOCAL_CONTRIBUTIONS",
                "/private/",
            )
        ):
            continue
        files.append(fp)
    for rel in [
        "src/run_r12_closeout_r13_handoff.py",
        "results/r12_explainability/R12_CLOSEOUT_STATUS.json",
        "results/r12_explainability/R12_AGGREGATE_ERROR_VIEW.json",
        "results/r12_explainability/R12_PUBLICATION_SAFE_INVENTORY.json",
        "results/r12_explainability/R13_READINESS_INVENTORY.json",
        "results/r12_explainability/R12_REPORT_READY_FINDINGS_TR.md",
        "results/r12_explainability/R12_LIMITATIONS.md",
        "results/r12_explainability/R12_EXPLAINABILITY_REPORT.md",
        "results/r12_explainability/R12_TOKENIZER_SUMMARY.csv",
        "results/r12_explainability/R12_ERROR_SUMMARY.csv",
        "results/r12_explainability/R12_PAIRED_TRANSITIONS.csv",
        "results/r12_explainability/R12_PUBLIC_EXPORT_GENERATOR_GUARDS.json",
    ]:
        p = ROOT / rel
        if p.is_file():
            files.append(p)

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README_R12_CLOSEOUT.txt",
            "R12 technical closeout package (no unapproved excerpts).\n"
            "External manifest authoritative for SHA256.\n"
            "AI/human review artifacts remain private.\n"
            "HUMAN_REVIEW_PENDING; PUBLICATION_REVIEW_PENDING.\n",
        )
        for fp in sorted(set(files), key=lambda x: str(x)):
            zf.write(fp, arcname=str(fp.relative_to(ROOT)).replace("\\", "/"))
    digest = agr.sha256_file(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
        assert not any("REPRESENTATIVE_EXAMPLES" in n for n in names)
        assert not any("HUMAN_REVIEW" in n for n in names)
        assert not any("AI_ASSISTED" in n for n in names)
        assert not any("/private/" in n.replace("\\", "/") for n in names)
    man = {
        "artifact": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sha256": digest,
        "n_entries": len(names),
        "note": "External manifest authoritative; status does not embed archive SHA256.",
        "human_review": "PENDING",
        "publication_review": "PENDING",
        "independent_approval_claimed": False,
        "contains_unapproved_excerpts": False,
    }
    r12c.save_json(MANIFEST_PATH, man)
    return man


def main() -> dict:
    selected = load_selected()
    assert len(selected) == 16

    print("AI_REVIEW", flush=True)
    ai_rows, ai_summary = write_ai_review(selected)
    assert ai_summary["n"] == 16
    assert ai_summary["by_model"] == {
        "berturk": 8,
        "word_tfidf_logreg": 4,
        "char_tfidf_linearsvc": 4,
    }
    assert ai_summary["by_protocol"].get("normal") == 9
    assert ai_summary["by_protocol"].get("heldout") == 7
    assert ai_summary["by_true_class"].get("legitimate") == 11
    assert ai_summary["by_true_class"].get("phishing") == 5
    assert sum(ai_summary["AI_review_status_counts"].values()) == 16

    print("X018", flush=True)
    x018 = verify_x018_disagreement(selected)
    # If verified, amend private AI jsonl status note for disagreement evidence
    if x018.get("verified"):
        amended = []
        for r in ai_rows:
            if r["local_ref"] == "R12X018_model_disagreement":
                r = dict(r)
                r["disagreement_locked_vector_verification"] = "VERIFIED"
                r["AI_review_status_original"] = r["AI_review_status"]
                r["AI_review_status"] = "SUPPORTED_DESCRIPTIVE"
                r["proposed_category"] = "persistent_false_positive_with_verified_model_disagreement"
                r["note_tr"] = (
                    "BERTurk üç koşulda yanlış pozitiftir. Aynı kilitli normal/clean kayıtta "
                    "Word LR farklı (legitimate) tahmin vermiştir; uyuşmazlık kilitli vektörlerle "
                    "doğrulanmıştır. Anlamsal kurumsal-dil yorumu hâlâ TENTATIVE kalır ve insan "
                    "onayı yoktur."
                )
                r["semantic_interpretation_still_tentative"] = True
            amended.append(r)
        with (PRIVATE / "R12_AI_ASSISTED_CASE_REVIEW.jsonl").open(
            "w", encoding="utf-8"
        ) as f:
            for r in amended:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        ai_summary["AI_review_status_counts"] = dict(
            Counter(r["AI_review_status"] for r in amended)
        )
        ai_summary["x018_status_amended_after_vector_verification"] = True
        r12c.save_json(PRIVATE / "R12_AI_ASSISTED_CASE_REVIEW_SUMMARY.json", ai_summary)

    print("MASK", flush=True)
    mask_info = mask_x035_in_derived_copies(selected)
    print("UNK_DOCS", flush=True)
    scrub_unk_zero_claims()
    print("PRIVACY_GATE", flush=True)
    inv = privacy_gate_publication(x018, ai_summary, mask_info)
    print("REPORTS", flush=True)
    update_reports(x018, ai_summary)
    print("FREEZE", flush=True)
    frozen = freeze_check()
    if not frozen["ok"]:
        status = {
            "status": "R12_CLOSEOUT_CONDITIONAL",
            "blocker": "frozen_evidence_mismatch",
            "frozen": frozen,
        }
        r12c.save_json(R12 / "R12_CLOSEOUT_STATUS.json", status)
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return status

    print("R13", flush=True)
    r13 = r13_readiness_inventory()
    print("ZIP", flush=True)
    man = package_closeout_zip()

    status = {
        "status": "R12_TECHNICAL_CLOSEOUT_COMPLETE",
        "AI_ASSISTED_CASE_REVIEW_COMPLETE": True,
        "HUMAN_REVIEW_PENDING": True,
        "PUBLICATION_REVIEW_PENDING": True,
        "human_reviewed": False,
        "public_release_approved": False,
        "full_research_completion": False,
        "technical_completion_distinct_from_human_validation": True,
        "ai_review_counts": ai_summary["AI_review_status_counts"],
        "ai_review_private_path": "results/r12_explainability/private/R12_AI_ASSISTED_CASE_REVIEW.jsonl",
        "ai_review_summary_tr": "results/r12_explainability/private/R12_AI_ASSISTED_CASE_REVIEW_OZET_TR.md",
        "x018_disagreement": {
            "status": x018.get("status"),
            "verified": x018.get("verified"),
            "omitted_from_public": x018.get("omit_disagreement_claim_from_public_reports"),
        },
        "privacy_gate": {
            "excerpts_in_publication_safe": False,
            "pending_worksheets_in_publication_safe": False,
            "publication_review": "PENDING",
            "x035_masked_derived": mask_info.get("x035_masked_in_derived"),
        },
        "preservation_ok": frozen["ok"],
        "archive_reference": {
            "external_manifest": str(MANIFEST_PATH.relative_to(ROOT)).replace("\\", "/"),
            "note": "External manifest authoritative; no embedded zip sha in status.",
        },
        "review_zip_path": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "r13_inventory": "results/r12_explainability/R13_READINESS_INVENTORY.json",
        "grading_prep_started": False,
        "panel_implemented": False,
        "independent_external_approval_claimed": False,
    }
    r12c.save_json(R12 / "R12_CLOSEOUT_STATUS.json", status)
    r12c.save_json(PUB / "R12_CLOSEOUT_STATUS.json", status)

    # strip any stale zip sha from execution status
    est = R12 / "R12_EXECUTION_STATUS.json"
    if est.exists():
        st = r12c.load_json(est)
        st.pop("review_zip_sha256", None)
        st["human_review"] = "HUMAN_REVIEW_PENDING"
        st["closeout"] = "R12_TECHNICAL_CLOSEOUT_COMPLETE"
        st["archive_reference"] = status["archive_reference"]
        r12c.save_json(est, st)

    print("TESTS", flush=True)
    # write status first so test can see closeout file
    tests = run_lightweight_tests()
    status["lightweight_tests"] = tests
    status["external_manifest_sha256_for_operator"] = man["sha256"]
    # Do not embed as self-authoritative field name review_zip_sha256
    r12c.save_json(R12 / "R12_CLOSEOUT_STATUS.json", status)
    r12c.save_json(PUB / "R12_CLOSEOUT_STATUS.json", status)

    print(json.dumps({**status, "manifest": man}, indent=2, ensure_ascii=False))
    return status


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""R12 targeted corrections (F01–F05): UNK fix, balanced examples, privacy, integrity.

Does not mutate Lock A/B, frozen metrics, checkpoints, or original overnight logs.
No GPU inference / training / dependency installs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_gate_remediation as agr  # noqa: E402
import experiment_data as ed  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine as pe  # noqa: E402
import r12_explainability_core as r12c  # noqa: E402
import run_final_evaluation_corrected_v2 as runner  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402
import test_time_normalization as ttn  # noqa: E402
import training_common as tc  # noqa: E402

FINAL = ROOT / "results" / "final_evaluation_corrected_v2"
R12 = ROOT / "results" / "r12_explainability"
PRIVATE = R12 / "private"
PUB = R12 / "publication_safe"
FIGS = R12 / "figures"
ART = ROOT / "artifacts"
ZIP_PATH = ART / "R12_TARGETED_CORRECTIONS_REVIEW.zip"
MANIFEST_PATH = ART / "R12_TARGETED_CORRECTIONS_REVIEW_MANIFEST.json"

SEED = 42
MODELS = ["word_tfidf_logreg", "char_tfidf_linearsvc", "berturk"]
PROTOCOLS = ["normal", "heldout"]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_unk_tests() -> dict:
    sys.path.insert(0, str(ROOT / "tests"))
    import test_r12_explainability as t  # noqa: E402

    names = [
        "test_tokenize_stats_one_unknown",
        "test_tokenize_stats_multiple_unknown",
        "test_tokenize_stats_no_unknown",
        "test_tokenize_stats_empty_input",
        "test_tokenize_stats_padding_and_cls_sep",
        "test_tokenize_stats_sequence_above_128",
    ]
    for name in names:
        getattr(t, name)()
    # also run prior suite quickly
    for name in dir(t):
        if name.startswith("test_") and name not in names:
            getattr(t, name)()
    return {"ok": True, "unk_regression_tests": names, "full_r12_tests_ok": True}


def rerun_tokenizer_analysis() -> list[dict]:
    from transformers import AutoTokenizer
    import r9_berturk as r9

    ftg.assert_final_evaluation_access(["test"], purpose="final_evaluation")
    design = pe.load_design(ROOT)
    tok = AutoTokenizer.from_pretrained(r9.CHECKPOINT, local_files_only=True)
    # Raise model_max_length to silence encode(truncation=False) warnings; we measure length ourselves.
    try:
        tok.model_max_length = 10**9
    except Exception:
        pass

    preds = r12c.load_json(PRIVATE / "prediction_vectors_focus_conditions.json")
    tok_rows: list[dict] = []
    for protocol in PROTOCOLS:
        loaded = ed.load_final_partition_examples(protocol)
        ex = loaded["test"]
        texts, labels = ed.texts_and_labels(ex)
        ids = [int(e.record_id) for e in ex]
        pert, _ = runner.perturb_texts(
            texts,
            ids,
            protocol=protocol,
            method_id="case_change",
            severity="high",
            design=design,
        )
        norm = ttn.apply_to_texts("turkish_lower", pert)
        variants = {
            "clean": texts,
            "case_change_high": pert,
            "case_change_high_plus_turkish_lower": norm,
        }
        clean_p = preds[f"berturk|{protocol}|clean"]
        pert_p = preds[f"berturk|{protocol}|case_change|high"]
        norm_p = preds[f"berturk|{protocol}|case_change|high|norm:turkish_lower"]
        for cls, name in ((0, "legitimate"), (1, "phishing")):
            idx = [i for i, yt in enumerate(labels) if yt == cls]
            flips_to_phish = sum(1 for i in idx if clean_p[i] == 0 and pert_p[i] == 1)
            flips_to_legit = sum(1 for i in idx if clean_p[i] == 1 and pert_p[i] == 0)
            tok_rows.append(
                {
                    "protocol": protocol,
                    "variant": "prediction_change_clean_to_case_change_high",
                    "class": name,
                    "n_class": len(idx),
                    "flips_to_phishing": flips_to_phish,
                    "flips_to_legitimate": flips_to_legit,
                    "flip_to_phishing_rate": flips_to_phish / len(idx) if idx else 0.0,
                    "rate_denominator": "n_class_in_locked_test",
                    "population": "full_locked_test",
                }
            )
            recovered = sum(
                1 for i in idx if clean_p[i] == 0 and pert_p[i] == 1 and norm_p[i] == 0
            )
            tok_rows.append(
                {
                    "protocol": protocol,
                    "variant": "norm_recovery_among_new_fp_like",
                    "class": name,
                    "n_class": len(idx),
                    "new_phish_preds_after_case": flips_to_phish,
                    "recovered_to_legit_after_norm": recovered if name == "legitimate" else None,
                    "normalization": "turkish_lower",
                    "population": "full_locked_test",
                }
            )
        for vname, tlist in variants.items():
            print(f"TOKENIZE {protocol} {vname} n={len(tlist)}", flush=True)
            stats = r12c.tokenize_stats(tok, tlist, max_length=r12c.MAX_SEQ_LEN)
            tok_rows.append(
                {
                    "protocol": protocol,
                    "variant": vname,
                    "class": "all",
                    "population": "full_locked_test",
                    **stats,
                }
            )
            for cls, name in ((0, "legitimate"), (1, "phishing")):
                sub = [tlist[i] for i, yt in enumerate(labels) if yt == cls]
                sub_stats = r12c.tokenize_stats(tok, sub, max_length=r12c.MAX_SEQ_LEN)
                tok_rows.append(
                    {
                        "protocol": protocol,
                        "variant": vname,
                        "class": name,
                        "population": "full_locked_test",
                        **sub_stats,
                    }
                )
    write_csv(R12 / "R12_TOKENIZER_SUMMARY.csv", tok_rows)
    r12c.save_json(R12 / "tables" / "R12_TOKENIZER_SUMMARY.json", tok_rows)
    write_csv(PUB / "R12_TOKENIZER_SUMMARY.csv", tok_rows)
    return tok_rows


def polish_tokenizer_figures(tok_rows: list[dict]) -> None:
    rows = [
        r
        for r in tok_rows
        if r.get("class") == "all"
        and r["variant"]
        in ("clean", "case_change_high", "case_change_high_plus_turkish_lower")
    ]
    variants = ["clean", "case_change_high", "case_change_high_plus_turkish_lower"]
    labels_tr = {
        "clean": "Temiz",
        "case_change_high": "case_change|high",
        "case_change_high_plus_turkish_lower": "+ turkish_lower",
    }
    # Figure A: mean tokens before truncation
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        means = []
        for v in variants:
            hit = next(r for r in rows if r["protocol"] == protocol and r["variant"] == v)
            means.append(hit["mean_tokens_before_truncation"])
        x = np.arange(len(variants))
        ax.bar(x, means, color="#4C78A8")
        ax.set_xticks(x)
        ax.set_xticklabels([labels_tr[v] for v in variants], fontsize=8)
        ax.set_ylabel("Ort. token sayısı (trunc öncesi)")
        ax.set_title(f"BERTurk — {protocol}")
        ax.axhline(128, color="#E45756", ls="--", lw=1, label="max_length=128")
        ax.legend(fontsize=7)
    fig.suptitle(
        "Truncation öncesi ortalama dizi uzunluğu (CLS/SEP dahil, dolgu hariç)"
    )
    fig.tight_layout()
    stem = FIGS / "berturk_tokenizer_mean_tokens_before_trunc"
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)

    # Figure B: truncation percentage
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, protocol in zip(axes, PROTOCOLS):
        rates = []
        for v in variants:
            hit = next(r for r in rows if r["protocol"] == protocol and r["variant"] == v)
            rates.append(100.0 * float(hit["truncation_rate"]))
        x = np.arange(len(variants))
        ax.bar(x, rates, color="#E45756")
        ax.set_xticks(x)
        ax.set_xticklabels([labels_tr[v] for v in variants], fontsize=8)
        ax.set_ylabel("Truncation oranı (%)")
        ax.set_title(f"BERTurk — {protocol}")
        ax.set_ylim(0, 100)
    fig.suptitle(
        "128 token sınırını aşan metin yüzdesi (payda = kilitli test metin sayısı)"
    )
    fig.tight_layout()
    stem = FIGS / "berturk_tokenizer_truncation_pct"
    fig.savefig(stem.with_suffix(".png"), dpi=150)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)

    # Remove misleading dual-axis figure from publication copies if present
    old = FIGS / "berturk_tokenizer_case_change.png"
    # Keep original locally but mark superseded in captions via report text.
    caption = {
        "figures": [
            {
                "file": "figures/berturk_tokenizer_mean_tokens_before_trunc.png",
                "caption_tr": (
                    "Şekil: BERTurk tokenizer — truncation öncesi ortalama token sayısı "
                    "(temiz / case_change|high / turkish_lower). Yatay çizgi max_length=128."
                ),
            },
            {
                "file": "figures/berturk_tokenizer_truncation_pct.png",
                "caption_tr": (
                    "Şekil: 128 token sınırını aşan metinlerin yüzdesi. Payda = n_texts. "
                    "UNK oranı ayrı tabloda; bu şekiller uzunluk/truncation içindir."
                ),
            },
        ],
        "superseded_dual_axis": str(old.name) if old.exists() else None,
        "note": "Dual-axis tokenizer figure superseded by separate mean-token and truncation plots (R12-F polish).",
    }
    r12c.save_json(R12 / "R12_TOKENIZER_FIGURE_CAPTIONS.json", caption)
    r12c.save_json(PUB / "R12_TOKENIZER_FIGURE_CAPTIONS.json", caption)


def select_balanced_examples() -> tuple[list[dict], dict]:
    rows = [
        json.loads(l)
        for l in (PRIVATE / "R12_REPRESENTATIVE_EXAMPLES_EXTENDED.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if l.strip()
    ]
    rule = {
        "seed": SEED,
        "targets": {
            "berturk": 8,
            "word_tfidf_logreg": 4,
            "char_tfidf_linearsvc": 4,
        },
        "prefer_tag_coverage": [
            "false_positive",
            "false_negative",
            "clean_correct_to_perturbed_wrong",
            "perturbed_wrong_to_normalized_correct",
            "perturbed_correct_to_normalized_wrong",
            "persistent_error",
            "heldout_education_error",
            "model_disagreement",
        ],
        "include_both_classes_where_possible": True,
        "include_norm_benefit_and_harm": True,
        "include_heldout_where_supported": True,
        "no_favorable_only_selection": True,
        "source": "private/R12_REPRESENTATIVE_EXAMPLES_EXTENDED.jsonl",
        "note": (
            "Deterministic quota fill: for each model, iterate prefer_tag_coverage, "
            "take up to 1 unused example per tag (stable sort by local_ref), then fill "
            "remaining slots by local_ref order favoring underrepresented y_true and protocol."
        ),
    }

    def pick_for_model(model_id: str, k: int) -> list[dict]:
        pool = [r for r in rows if r["model_id"] == model_id]
        selected: list[dict] = []
        used_refs: set[str] = set()
        # Pass 1: one per preferred tag
        for tag in rule["prefer_tag_coverage"]:
            if len(selected) >= k:
                break
            cands = sorted(
                [r for r in pool if r["error_or_transition"] == tag and r["local_ref"] not in used_refs],
                key=lambda r: r["local_ref"],
            )
            if not cands:
                continue
            # Prefer alternating class if possible: pick first, but if we already have many of that class, prefer other
            class_counts = Counter(r["y_true"] for r in selected)
            cands = sorted(
                cands,
                key=lambda r: (
                    class_counts[r["y_true"]],
                    0 if r["protocol"] == "heldout" and model_id == "berturk" else 1,
                    r["local_ref"],
                ),
            )
            chosen = cands[0]
            selected.append(chosen)
            used_refs.add(chosen["local_ref"])
        # Pass 2: fill remaining — prefer underrepresented class and protocol diversity
        if len(selected) < k:
            remain = sorted(
                [r for r in pool if r["local_ref"] not in used_refs],
                key=lambda r: (
                    Counter(x["y_true"] for x in selected)[r["y_true"]],
                    Counter(x["protocol"] for x in selected)[r["protocol"]],
                    r["local_ref"],
                ),
            )
            for r in remain:
                if len(selected) >= k:
                    break
                selected.append(r)
                used_refs.add(r["local_ref"])
        return selected[:k]

    selected = (
        pick_for_model("berturk", 8)
        + pick_for_model("word_tfidf_logreg", 4)
        + pick_for_model("char_tfidf_linearsvc", 4)
    )
    # Public-safe strip: drop content hashes / any residual index fields
    public_rows = []
    for r in selected:
        pub = {
            "local_ref": r["local_ref"],
            "model_id": r["model_id"],
            "protocol": r["protocol"],
            "condition_id": r["condition_id"],
            "error_or_transition": r["error_or_transition"],
            "y_true": r["y_true"],
            "y_true_name": r["y_true_name"],
            "y_pred": r["y_pred"],
            "y_pred_name": r["y_pred_name"],
            "sector": r.get("sector"),
            "privacy_safe_excerpt": r["privacy_safe_excerpt"],
            "excerpted": r.get("excerpted"),
            "masked": r.get("masked"),
            "original_char_len": r.get("original_char_len"),
            "proposed_category": "uncertain_other",
            "human_review_status": "PENDING",
            "reviewer_notes": "",
            "uncertainty": "semantic_label_requires_human",
            "observed_evidence": r.get("observed_evidence"),
            "invented": False,
            "note": "Verified locked final-test excerpt; identifiers masked. Regex masking is not a complete privacy audit.",
        }
        public_rows.append(pub)

    summary = {
        "selection_rule": rule,
        "n_selected": len(public_rows),
        "by_model": dict(Counter(r["model_id"] for r in public_rows)),
        "by_protocol": dict(Counter(r["protocol"] for r in public_rows)),
        "by_tag": dict(Counter(r["error_or_transition"] for r in public_rows)),
        "by_true_class": dict(Counter(r["y_true_name"] for r in public_rows)),
        "extended_preserved_private_n": len(rows),
    }
    with (R12 / "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for r in public_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (PUB / "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for r in public_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    human_rows = [
        {
            "local_ref": r["local_ref"],
            "model_id": r["model_id"],
            "protocol": r["protocol"],
            "condition_id": r["condition_id"],
            "ground_truth_class": r["y_true_name"],
            "prediction": r["y_pred_name"],
            "error_type": r["error_or_transition"],
            "observed_evidence": json.dumps(r["observed_evidence"], ensure_ascii=False),
            "proposed_category": "uncertain_other",
            "human_review_status": "PENDING",
            "reviewer_notes": "",
            "uncertainty": "semantic_label_requires_human",
            "privacy_safe_excerpt": r["privacy_safe_excerpt"],
        }
        for r in public_rows
    ]
    write_csv(PRIVATE / "R12_HUMAN_REVIEW_SELECTED.csv", human_rows)
    # Concise public worksheet without hashes; still PENDING
    write_csv(R12 / "R12_HUMAN_REVIEW_SELECTED_PENDING.csv", human_rows)
    write_csv(PUB / "R12_HUMAN_REVIEW_SELECTED_PENDING.csv", human_rows)
    r12c.save_json(R12 / "R12_EXAMPLE_SELECTION_RULE.json", summary)
    r12c.save_json(PUB / "R12_EXAMPLE_SELECTION_RULE.json", summary)
    return public_rows, summary


def sanitize_analysis_coverage() -> dict:
    cov = r12c.load_json(R12 / "R12_ANALYSIS_COVERAGE.json")
    pub = {
        "post_hoc_only": cov.get("post_hoc_only"),
        "sampling_seed": cov.get("sampling_seed"),
        "populations_analyzed": cov.get("populations_analyzed"),
        "berturk_cache_coverage_aggregate": cov.get("berturk_cache_coverage"),
        "tokenizer_population": cov.get("tokenizer_population"),
        "classical_local_examples": cov.get("classical_local_examples"),
        "representative_examples": 16,
        "strata_eligible_counts": cov.get("strata_eligible_counts"),
        # Drop sampled index lists from public view
        "sampled_strata_keys_omitted_from_publication": True,
        "human_review_status": "HUMAN_REVIEW_PENDING",
        "gpu_inference": False,
        "shap_ig_full_occlusion": False,
        "privacy_note": (
            "Locked-record position indices retained only in private local coverage; "
            "not published."
        ),
    }
    # Keep full cov privately
    r12c.save_json(PRIVATE / "R12_ANALYSIS_COVERAGE_FULL.json", cov)
    # Replace public coverage without indices
    if "sampled_strata_keys" in cov:
        cov_public = dict(cov)
        cov_public["sampled_strata_keys"] = {
            "omitted": True,
            "reason": "privacy_locked_record_positions",
        }
        cov_public["representative_examples"] = 16
        r12c.save_json(R12 / "R12_ANALYSIS_COVERAGE.json", cov_public)
    r12c.save_json(PUB / "R12_ANALYSIS_COVERAGE.json", pub)
    return pub


def evidence_integrity() -> dict:
    # Reconstruct privacy-safe 186 export and compare to accepted closeout export
    cond_dir = FINAL / "conditions"
    conds = []
    for p in sorted(cond_dir.glob("*.json")):
        conds.append(r12c.load_json(p))
    assert len(conds) == 186

    def privacy_row(c: dict) -> dict:
        m = c["metrics"]
        return {
            "condition_id": c["condition_id"],
            "model_id": c["model_id"],
            "protocol": c["protocol"],
            "method_id": c.get("method_id"),
            "severity": c.get("severity"),
            "normalization": c.get("normalization"),
            "engine_version": c.get("engine_version"),
            "model_artifact_sha256": c.get("model_artifact_sha256"),
            "input_fingerprint": c.get("input_fingerprint"),
            "input_fingerprint_v2": c.get("input_fingerprint_v2"),
            "scope": m.get("scope"),
            "n": m.get("n"),
            "accuracy": m.get("accuracy"),
            "macro_f1": m.get("macro_f1"),
            "per_class": m.get("per_class"),
            "confusion_matrix": m.get("confusion_matrix"),
            "robustness_drop_pp": c.get("robustness_drop_pp"),
            "normalization_gain_pp": c.get("normalization_gain_pp"),
            "reused_from": c.get("reused_from"),
            "perturbation_accounting": c.get("perturbation_accounting"),
        }

    new_lines = [
        json.dumps(privacy_row(c), ensure_ascii=False, separators=(",", ":"))
        for c in sorted(conds, key=lambda x: x["condition_id"])
    ]
    new_path = R12 / "R12_FINAL_CONDITIONS_PRIVACY_SAFE_RECONSTRUCTED.jsonl"
    new_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    old_path = FINAL / "FINAL_CONDITIONS_PRIVACY_SAFE.jsonl"
    old_text = old_path.read_text(encoding="utf-8")
    # Normalize comparison: parse and re-serialize sorted by condition_id
    old_rows = [json.loads(l) for l in old_text.splitlines() if l.strip()]
    old_by = {r["condition_id"]: r for r in old_rows}
    new_by = {json.loads(l)["condition_id"]: json.loads(l) for l in new_lines}
    missing = sorted(set(new_by) - set(old_by))
    extra = sorted(set(old_by) - set(new_by))
    diffs = []
    for cid in sorted(set(new_by) & set(old_by)):
        if old_by[cid] != new_by[cid]:
            # field-level
            oa, nb = old_by[cid], new_by[cid]
            keys = sorted(set(oa) | set(nb))
            changed = [k for k in keys if oa.get(k) != nb.get(k)]
            diffs.append({"condition_id": cid, "changed_fields": changed})
    # Current final-condition content fingerprint (not claimed as historical pre-R12)
    blob = json.dumps(
        [privacy_row(c) for c in sorted(conds, key=lambda x: x["condition_id"])],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    current_fp = hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # Independently derive expected cache bindings
    reg = runner.build_condition_registry()
    # final cfg fingerprint from registry build path used in production
    # Prefer fingerprint embedded in frozen condition (authoritative accepted value)
    sample = r12c.load_json(cond_dir / "berturk__normal__clean.json")
    final_cfg_fp = sample["final_evaluation_config_fingerprint"]
    tok_cfg = ftg.EXPECTED_TOKENIZER_CONFIG_FINGERPRINT
    tok_art = ftg.EXPECTED_TOKENIZER_ARTIFACT_FINGERPRINT
    binding_checks = []
    coverage_checks = []
    preds = r12c.load_json(PRIVATE / "prediction_vectors_focus_conditions.json")
    winners = runner.load_winners()
    # Rebuild transforms for fingerprint + cache coverage (CPU only)
    ftg.assert_final_evaluation_access(["test"], purpose="final_evaluation")
    design = pe.load_design(ROOT)
    for protocol in PROTOCOLS:
        ckpt_sha = tc.sha256_file(base.berturk_paths(protocol))
        expected = runner.make_final_cache_binding(
            checkpoint_sha256=ckpt_sha,
            protocol=protocol,
            tokenizer_config_fingerprint=tok_cfg,
            tokenizer_artifact_fingerprint=tok_art,
            final_evaluation_config_fingerprint=final_cfg_fp,
            device="cuda",
            batch_size=2,
            fp16=False,
        )
        cache_path = FINAL / "cache" / f"berturk_{protocol}_final.json"
        raw = r12c.load_json(cache_path)
        observed = raw["cache_binding"]
        # Validate schema
        base.validate_final_pred_cache_binding(observed)
        match = observed == expected
        binding_checks.append(
            {
                "protocol": protocol,
                "binding_equals_independently_derived": match,
                "expected_checkpoint_sha256": expected["checkpoint_sha256"],
                "observed_checkpoint_sha256": observed["checkpoint_sha256"],
                "mismatched_keys": sorted(
                    k
                    for k in set(expected) | set(observed)
                    if expected.get(k) != observed.get(k)
                ),
            }
        )
        cache = base.PredCache(
            cache_path,
            binding=observed if match else expected,
            require_complete_binding=True,
            forbid_historical_namespace=True,
        )
        # If mismatch, still attempt coverage with observed binding load only when equal
        if not match:
            cache = base.PredCache(
                cache_path,
                binding=observed,
                require_complete_binding=True,
                forbid_historical_namespace=True,
            )
        loaded = ed.load_final_partition_examples(protocol)
        texts, labels = ed.texts_and_labels(loaded["test"])
        ids = [int(e.record_id) for e in loaded["test"]]
        pert, _ = runner.perturb_texts(
            texts,
            ids,
            protocol=protocol,
            method_id="case_change",
            severity="high",
            design=design,
        )
        w = winners[("berturk", protocol)]
        norm = list(pert) if w == "identity" else ttn.apply_to_texts(w, pert)
        for label, tlist in (
            ("clean", texts),
            ("case_change|high", pert),
            (f"case_change|high|norm:{w}", norm),
        ):
            cid = f"berturk|{protocol}|{label}" if label == "clean" else f"berturk|{protocol}|{label}"
            if label == "clean":
                cid = f"berturk|{protocol}|clean"
            elif label.startswith("case_change|high|norm"):
                cid = f"berturk|{protocol}|case_change|high|norm:{w}"
            else:
                cid = f"berturk|{protocol}|case_change|high"
            preds_c, missing = cache.lookup_many(tlist)
            ifp_ok = True
            cond = r12c.load_json(FINAL / "conditions" / r12c.cond_filename(cid))
            if base.text_fp(tlist) != cond["input_fingerprint"]:
                ifp_ok = False
            if base.text_fp_v2(tlist) != cond.get("input_fingerprint_v2"):
                ifp_ok = False
            # compare to private vector if present
            vec_match = None
            if cid in preds and not missing:
                vec_match = list(preds[cid]) == [int(p) for p in preds_c]  # type: ignore[arg-type]
            coverage_checks.append(
                {
                    "condition_id": cid,
                    "n": len(tlist),
                    "cache_hits": len(tlist) - len(missing),
                    "cache_misses": len(missing),
                    "input_fingerprint_match": ifp_ok,
                    "private_vector_match": vec_match,
                    "binding_independently_validated": match,
                }
            )

    out = {
        "privacy_safe_186": {
            "reconstructed_path": str(new_path.relative_to(ROOT)).replace("\\", "/"),
            "accepted_closeout_path": str(old_path.relative_to(ROOT)).replace("\\", "/"),
            "n_reconstructed": len(new_by),
            "n_accepted_export": len(old_by),
            "exact_equality": not diffs and not missing and not extra,
            "n_field_differences": len(diffs),
            "differences_sample": diffs[:10],
            "missing_in_accepted": missing,
            "extra_in_accepted": extra,
        },
        "current_final_conditions_privacy_safe_content_fingerprint": current_fp,
        "historical_pre_r12_fingerprint_invented": False,
        "berturk_cache_binding_independent_checks": binding_checks,
        "berturk_focus_condition_coverage": coverage_checks,
        "all_focus_coverage_complete": all(
            c["cache_misses"] == 0 and c["input_fingerprint_match"] for c in coverage_checks
        ),
        "registry_sha256": reg["registry_sha256"],
        "registry_ok": reg["registry_sha256"] == ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
        "validation_fp": agr.condition_set_fingerprint(
            ROOT / ftg.CORRECTED_VALIDATION_CONDITIONS_REL
        ),
        "validation_ok": agr.condition_set_fingerprint(
            ROOT / ftg.CORRECTED_VALIDATION_CONDITIONS_REL
        )
        == ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
    }
    r12c.save_json(R12 / "R12_EVIDENCE_INTEGRITY.json", out)
    # publication: aggregates only
    pub = {
        "privacy_safe_186_exact_equality": out["privacy_safe_186"]["exact_equality"],
        "n_field_differences": out["privacy_safe_186"]["n_field_differences"],
        "current_final_conditions_privacy_safe_content_fingerprint": current_fp,
        "historical_pre_r12_fingerprint_invented": False,
        "berturk_bindings_match_independent_derivation": all(
            b["binding_equals_independently_derived"] for b in binding_checks
        ),
        "berturk_focus_conditions_cache_complete": out["all_focus_coverage_complete"],
        "focus_coverage_aggregate": [
            {
                "condition_id": c["condition_id"],
                "n": c["n"],
                "cache_misses": c["cache_misses"],
                "input_fingerprint_match": c["input_fingerprint_match"],
            }
            for c in coverage_checks
        ],
        "registry_ok": out["registry_ok"],
        "validation_ok": out["validation_ok"],
    }
    r12c.save_json(PUB / "R12_EVIDENCE_INTEGRITY.json", pub)
    return out


def update_status_and_reports(tok_rows: list[dict], ex_summary: dict, integrity: dict) -> dict:
    # Strip archive hash from status docs
    st_path = R12 / "R12_EXECUTION_STATUS.json"
    st = r12c.load_json(st_path) if st_path.exists() else {}
    st.pop("review_zip_sha256", None)
    st["archive_reference"] = {
        "note": "External manifest authoritative; review_zip_sha256 not embedded in status.",
        "external_manifest": str(MANIFEST_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    st["status"] = "R12_TARGETED_CORRECTIONS_COMPLETE"
    st["human_review"] = "HUMAN_REVIEW_PENDING"
    st["unk_counting_corrected"] = True
    st["representative_example_balance"] = ex_summary["by_model"]
    st["independent_external_approval_claimed"] = False
    r12c.save_json(st_path, st)

    # Final evaluation status already stripped earlier; ensure no stale zip sha
    fest = FINAL / "FINAL_EVALUATION_FINAL_STATUS.json"
    if fest.exists():
        fs = r12c.load_json(fest)
        fs.pop("review_zip_sha256", None)
        fs.pop("archive_sha256", None)
        if "archive" in fs:
            del fs["archive"]
        fs["archive_reference"] = {
            "note": "External manifest authoritative; archive SHA256 not embedded here.",
            "external_manifest": "artifacts/R10-V_R11-V_FINAL_EVALUATION_CLOSEOUT_REVIEW_MANIFEST.json",
        }
        r12c.save_json(fest, fs)

    all_rows = [
        r
        for r in tok_rows
        if r.get("class") == "all"
        and r["variant"]
        in ("clean", "case_change_high", "case_change_high_plus_turkish_lower")
    ]
    unk_lines = []
    for r in all_rows:
        unk_lines.append(
            f"- {r['protocol']} / {r['variant']}: unk_count={r['unk_token_count_total_content_before_trunc']}, "
            f"unk_rate={r['unk_rate_per_content_token']:.6g} "
            f"(denom=content_tokens encode(add_special_tokens=False)), "
            f"mean_tokens_before={r['mean_tokens_before_truncation']:.2f}, "
            f"trunc_rate={r['truncation_rate']:.4f}, "
            f"frag={r['mean_subword_fragmentation_content_tokens_per_whitespace_word']:.3f}"
        )

    lim = (R12 / "R12_LIMITATIONS.md").read_text(encoding="utf-8")
    if "R12-F01" not in lim:
        lim += (
            "\n## Targeted correction notes (R12-F01+)\n"
            "- Prior UNK≈0 claim withdrawn: UNK was incorrectly filtered via all_special_ids.\n"
            "- Corrected UNK/fragmentation use content tokens from encode(add_special_tokens=False).\n"
            "- Regex masking of excerpts is not a complete privacy audit.\n"
            "- Human semantic taxonomy review remains PENDING.\n"
            "- Tokenizer length/truncation associations are not proven causal mechanisms.\n"
        )
        (R12 / "R12_LIMITATIONS.md").write_text(lim, encoding="utf-8")

    exp = (R12 / "R12_EXPLAINABILITY_REPORT.md").read_text(encoding="utf-8")
    # Replace measured tokenizer section if present
    block = (
        "\n### Measured population tokenizer stats (corrected UNK; BERTurk; full locked test)\n"
        + "\n".join(unk_lines)
        + "\n\nPrior zero-UNK claim withdrawn pending this corrected measurement. "
        "Associative only; not causal.\n"
        "Figures: `figures/berturk_tokenizer_mean_tokens_before_trunc.png`, "
        "`figures/berturk_tokenizer_truncation_pct.png`.\n"
    )
    if "### Measured population tokenizer stats" in exp:
        # crude replace from heading to next ## Metric
        pre, rest = exp.split("### Measured population tokenizer stats", 1)
        if "## Metric consistency" in rest:
            _, post = rest.split("## Metric consistency", 1)
            exp = pre.rstrip() + "\n" + block + "\n## Metric consistency" + post
        else:
            exp = pre.rstrip() + "\n" + block
    else:
        exp = exp.rstrip() + "\n" + block
    (R12 / "R12_EXPLAINABILITY_REPORT.md").write_text(exp, encoding="utf-8")

    tr = [
        "# R12 Rapor-Hazır Bulgular (Düzeltilmiş — hedef düzeltmeler sonrası)",
        "",
        "Betimsel post-hoc çözümleme; birincil metrikler değişmez. İnsan incelemesi: **PENDING**.",
        "",
        "## Dengeli örnek seti",
        f"- Seçilen rapor örnekleri: {ex_summary['n_selected']}",
        f"- Modele göre: {ex_summary['by_model']}",
        f"- Protokole göre: {ex_summary['by_protocol']}",
        f"- Hata/geçiş türleri: {ex_summary['by_tag']}",
        "",
        "## Tokenizer (düzeltilmiş UNK sayımı)",
        *unk_lines,
        "",
        "## Kanıt bütünlüğü",
        f"- 186 privacy-safe export eşitliği: {integrity['privacy_safe_186']['exact_equality']}",
        f"- BERTurk focus cache coverage complete: {integrity['all_focus_coverage_complete']}",
        f"- Bağımsız binding doğrulaması: {all(b['binding_equals_independently_derived'] for b in integrity['berturk_cache_binding_independent_checks'])}",
        "",
        "## Sınırlılıklar",
        "- Katsayılar ve tokenizer istatistikleri nedensel açıklama değildir.",
        "- UNK düzeltmesi önceki sıfır-UNK iddiasını geri çeker; yeni ölçüm tabloya bakınız.",
        "- Anlamsal taksonomi insan incelemesi bekliyor.",
        "- Regex maskeleme tek başına tam gizlilik denetimi değildir.",
        "",
    ]
    text = "\n".join(tr) + "\n"
    (R12 / "R12_REPORT_READY_FINDINGS_TR.md").write_text(text, encoding="utf-8")
    (PUB / "R12_REPORT_READY_FINDINGS_TR.md").write_text(text, encoding="utf-8")
    shutil.copy2(R12 / "R12_LIMITATIONS.md", PUB / "R12_LIMITATIONS.md")
    shutil.copy2(R12 / "R12_EXPLAINABILITY_REPORT.md", PUB / "R12_EXPLAINABILITY_REPORT.md")
    return st


def build_publication_inventory() -> dict:
    allow = [
        "R12_TOKENIZER_SUMMARY.csv",
        "R12_GLOBAL_FEATURES.csv",
        "R12_LOCAL_CONTRIBUTIONS.csv",
        "R12_ERROR_SUMMARY.csv",
        "R12_PAIRED_TRANSITIONS.csv",
        "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl",
        "R12_HUMAN_REVIEW_SELECTED_PENDING.csv",
        "R12_EXAMPLE_SELECTION_RULE.json",
        "R12_ANALYSIS_COVERAGE.json",
        "R12_EVIDENCE_INTEGRITY.json",
        "R12_REPORT_READY_FINDINGS_TR.md",
        "R12_EXPLAINABILITY_REPORT.md",
        "R12_ERROR_ANALYSIS_REPORT.md",
        "R12_LIMITATIONS.md",
        "R12_TOKENIZER_FIGURE_CAPTIONS.json",
        "figures/berturk_tokenizer_mean_tokens_before_trunc.png",
        "figures/berturk_tokenizer_mean_tokens_before_trunc.pdf",
        "figures/berturk_tokenizer_truncation_pct.png",
        "figures/berturk_tokenizer_truncation_pct.pdf",
        "figures/normalization_help_vs_harm.png",
        "figures/normalization_help_vs_harm.pdf",
    ]
    # copy key aggregates into PUB
    for name in [
        "R12_GLOBAL_FEATURES.csv",
        "R12_LOCAL_CONTRIBUTIONS.csv",
        "R12_ERROR_SUMMARY.csv",
        "R12_PAIRED_TRANSITIONS.csv",
        "R12_ERROR_ANALYSIS_REPORT.md",
        "FINAL_RESOURCE_SUMMARY_CORRECTED.json",
    ]:
        src = R12 / name
        if not src.exists() and name.startswith("FINAL_"):
            src = FINAL / name
        if src.exists():
            shutil.copy2(src, PUB / src.name)
    # figures subset
    fig_pub = PUB / "figures"
    fig_pub.mkdir(parents=True, exist_ok=True)
    for fname in [
        "berturk_tokenizer_mean_tokens_before_trunc.png",
        "berturk_tokenizer_mean_tokens_before_trunc.pdf",
        "berturk_tokenizer_truncation_pct.png",
        "berturk_tokenizer_truncation_pct.pdf",
        "normalization_help_vs_harm.png",
        "normalization_help_vs_harm.pdf",
    ]:
        src = FIGS / fname
        if src.exists():
            shutil.copy2(src, fig_pub / fname)
    # also copy a few global coef figs
    for p in FIGS.glob("global_coef_*.png"):
        shutil.copy2(p, fig_pub / p.name)
        allow.append(f"figures/{p.name}")
    inv = {
        "publication_safe_root": "results/r12_explainability/publication_safe/",
        "allowlist_examples": allow,
        "excluded": [
            "private/*",
            "sampled locked-record indices",
            "content_sha256 fingerprints",
            "full 59-row worksheet template",
            "prediction vectors",
            "model weights",
            "pred caches",
            "raw emails",
            "machine-specific execution logs with local paths",
            "embedded review_zip_sha256 in status",
        ],
        "privacy_audit_note": (
            "Regex masking + sensitive-feature flags applied; not a complete privacy audit. "
            "Student should review excerpts before public release."
        ),
    }
    r12c.save_json(R12 / "R12_PUBLICATION_SAFE_INVENTORY.json", inv)
    r12c.save_json(PUB / "R12_PUBLICATION_SAFE_INVENTORY.json", inv)
    return inv


def package_zip() -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    files: list[Path] = []
    # publication_safe tree
    for fp in PUB.rglob("*"):
        if fp.is_file():
            files.append(fp)
    # sources + tests for corrections
    for rel in [
        "src/r12_explainability_core.py",
        "src/run_r12_targeted_corrections.py",
        "tests/test_r12_explainability.py",
        "results/r12_explainability/R12_EXAMPLE_SELECTION_RULE.json",
        "results/r12_explainability/R12_EVIDENCE_INTEGRITY.json",
        "results/r12_explainability/R12_PUBLICATION_SAFE_INVENTORY.json",
        "results/r12_explainability/R12_TOKENIZER_SUMMARY.csv",
        "results/r12_explainability/R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl",
        "results/r12_explainability/R12_HUMAN_REVIEW_SELECTED_PENDING.csv",
        "results/r12_explainability/R12_REPORT_READY_FINDINGS_TR.md",
        "results/r12_explainability/R12_LIMITATIONS.md",
        "results/r12_explainability/R12_EXPLAINABILITY_REPORT.md",
        "results/final_evaluation_corrected_v2/FINAL_RESOURCE_SUMMARY_CORRECTED.json",
    ]:
        p = ROOT / rel
        if p.is_file():
            files.append(p)
    # polished figures from main figures dir
    for fname in [
        "berturk_tokenizer_mean_tokens_before_trunc.png",
        "berturk_tokenizer_mean_tokens_before_trunc.pdf",
        "berturk_tokenizer_truncation_pct.png",
        "berturk_tokenizer_truncation_pct.pdf",
    ]:
        p = FIGS / fname
        if p.is_file():
            files.append(p)

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README_R12_TARGETED_CORRECTIONS.txt",
            "R12 targeted corrections review package (privacy-safe).\n"
            "External manifest is authoritative for archive SHA256.\n"
            "Private indices, raw hashes, caches, checkpoints excluded.\n",
        )
        for fp in sorted(set(files), key=lambda x: str(x)):
            # never pack private
            rel = str(fp.relative_to(ROOT)).replace("\\", "/")
            if "/private/" in rel or "\\private\\" in rel:
                continue
            if rel.endswith("r12_execution_stdout.log"):
                continue
            zf.write(fp, arcname=rel)
    digest = agr.sha256_file(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        n = len(zf.namelist())
    manifest = {
        "artifact": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sha256": digest,
        "n_entries": n,
        "note": "External manifest authoritative; status docs do not embed archive SHA256.",
        "corrections": ["R12-F01", "R12-F02", "R12-F03", "R12-F04", "R12-F05", "figure_polish"],
        "independent_approval_claimed": False,
        "human_review": "HUMAN_REVIEW_PENDING",
    }
    r12c.save_json(MANIFEST_PATH, manifest)
    # Update status without embedding sha as authoritative self-hash claim beyond reference
    st = r12c.load_json(R12 / "R12_EXECUTION_STATUS.json")
    st.pop("review_zip_sha256", None)
    st["archive_reference"] = {
        "external_manifest": str(MANIFEST_PATH.relative_to(ROOT)).replace("\\", "/"),
        "note": "Consult external manifest for SHA256; not embedded here.",
    }
    st["review_zip_path"] = str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/")
    r12c.save_json(R12 / "R12_EXECUTION_STATUS.json", st)
    r12c.save_json(PUB / "R12_EXECUTION_STATUS.json", st)
    return manifest


def freeze_check() -> dict:
    pre = {
        "n_final": len(list((FINAL / "conditions").glob("*.json"))),
        "val_fp": agr.condition_set_fingerprint(
            ROOT / ftg.CORRECTED_VALIDATION_CONDITIONS_REL
        ),
        "reg": runner.build_condition_registry()["registry_sha256"],
        "lock_a": agr.sha256_file(ROOT / "results/r6/r6_protocol_lock.json"),
        "lock_b": agr.sha256_file(ftg.final_eval_lock_b_path(ROOT)),
        "models": {
            k: agr.sha256_file(ROOT / meta["checkpoint"])
            for k, meta in ftg.LOCK_B_ARTIFACT_PATHS.items()
        },
    }
    pre["ok"] = (
        pre["n_final"] == 186
        and pre["val_fp"] == ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT
        and pre["reg"] == ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256
    )
    return pre


def main() -> dict:
    PUB.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    print("FREEZE", flush=True)
    frozen = freeze_check()
    if not frozen["ok"]:
        out = {"status": "R12_BLOCKED", "frozen": frozen}
        r12c.save_json(R12 / "R12_TARGETED_CORRECTIONS_STATUS.json", out)
        return out

    print("TESTS", flush=True)
    tests = run_unk_tests()
    print("TOKENIZER", flush=True)
    tok_rows = rerun_tokenizer_analysis()
    print("FIGURES", flush=True)
    polish_tokenizer_figures(tok_rows)
    print("EXAMPLES", flush=True)
    _examples, ex_summary = select_balanced_examples()
    print("COVERAGE_SANITIZE", flush=True)
    sanitize_analysis_coverage()
    print("INTEGRITY", flush=True)
    integrity = evidence_integrity()
    print("REPORTS", flush=True)
    update_status_and_reports(tok_rows, ex_summary, integrity)
    print("INVENTORY", flush=True)
    inv = build_publication_inventory()
    print("ZIP", flush=True)
    manifest = package_zip()
    frozen_after = freeze_check()
    status = {
        "status": "R12_TARGETED_CORRECTIONS_COMPLETE",
        "human_review": "HUMAN_REVIEW_PENDING",
        "tests": tests,
        "example_balance": ex_summary["by_model"],
        "unk_corrected_sample": [
            {
                "protocol": r["protocol"],
                "variant": r["variant"],
                "unk_count": r["unk_token_count_total_content_before_trunc"],
                "unk_rate": r["unk_rate_per_content_token"],
                "trunc_rate": r["truncation_rate"],
                "mean_tokens_before": r["mean_tokens_before_truncation"],
                "frag": r["mean_subword_fragmentation_content_tokens_per_whitespace_word"],
            }
            for r in tok_rows
            if r.get("class") == "all"
            and r["variant"]
            in ("clean", "case_change_high", "case_change_high_plus_turkish_lower")
        ],
        "evidence_integrity_ok": integrity["privacy_safe_186"]["exact_equality"]
        and integrity["all_focus_coverage_complete"]
        and all(
            b["binding_equals_independently_derived"]
            for b in integrity["berturk_cache_binding_independent_checks"]
        ),
        "frozen_before": frozen,
        "frozen_after_ok": frozen_after["ok"]
        and frozen_after["lock_a"] == frozen["lock_a"]
        and frozen_after["lock_b"] == frozen["lock_b"]
        and frozen_after["models"] == frozen["models"],
        "publication_inventory": inv["publication_safe_root"],
        "review_zip": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "external_manifest": str(MANIFEST_PATH.relative_to(ROOT)).replace("\\", "/"),
        "external_manifest_sha256": manifest["sha256"],
        "human_review_worksheet": "results/r12_explainability/R12_HUMAN_REVIEW_SELECTED_PENDING.csv",
        "independent_external_approval_claimed": False,
    }
    r12c.save_json(R12 / "R12_TARGETED_CORRECTIONS_STATUS.json", status)
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return status


if __name__ == "__main__":
    main()

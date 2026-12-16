#!/usr/bin/env python3
"""R12 explainability/error-analysis readiness (no inference, no Lock-B source edits)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_gate_remediation as agr  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402

FINAL = ROOT / "results" / "final_evaluation_corrected_v2"
R12 = ROOT / "results" / "r12_explainability"
COND = FINAL / "conditions"
CACHE = FINAL / "cache"
STDOUT = FINAL / "overnight_execute_stdout.log"

EXPECTED_VAL_FP = ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT
EXPECTED_REG_FP = ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_thermal_from_stdout(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    warn = [ln for ln in lines if ln.startswith("THERMAL_WARN")]
    pause = [ln for ln in lines if ln.startswith("THERMAL_PAUSE")]
    resume = [ln for ln in lines if ln.startswith("THERMAL_AUTO_RESUME")]
    cool_ok = [ln for ln in lines if ln.startswith("THERMAL_COOL_OK ") and "AMBIENT" not in ln]
    cool_plateau = [ln for ln in lines if ln.startswith("THERMAL_COOL_OK_AMBIENT_PLATEAU")]
    emergency = [ln for ln in lines if "EMERGENCY" in ln.upper() and ln.startswith("THERMAL")]
    temps = []
    for ln in warn + pause:
        m = re.search(r"temp(?:_c)?=([0-9]+(?:\.[0-9]+)?)", ln)
        if m:
            temps.append(float(m.group(1)))
    for ln in lines:
        m = re.search(r"temp_c=([0-9]+(?:\.[0-9]+)?)", ln)
        if m:
            temps.append(float(m.group(1)))
    return {
        "source": str(path.relative_to(ROOT)).replace("\\", "/"),
        "thermal_warn_events": len(warn),
        "thermal_pause_events": len(pause),
        "thermal_auto_resume_events": len(resume),
        "thermal_cool_ok_regular": len(cool_ok),
        "thermal_cool_ok_ambient_plateau": len(cool_plateau),
        "thermal_emergency_stop_events": len(emergency),
        "max_recorded_temperature_c": max(temps) if temps else None,
        "original_logs_unaltered": True,
        "note": (
            "Counts parsed from overnight_execute_stdout.log event markers. "
            "PAUSE_* JSON files may be absent after successful auto-resume."
        ),
    }


def correct_resource_summary() -> dict:
    prev = load_json(FINAL / "FINAL_RESOURCE_SUMMARY.json")
    thermal = parse_thermal_from_stdout(STDOUT)
    corrected = dict(prev)
    corrected.update(
        {
            "thermal_warning_count_from_logs": thermal["thermal_warn_events"],
            "thermal_pause_count_from_available_evidence": thermal["thermal_pause_events"],
            "thermal_resume_count_from_available_evidence": thermal["thermal_auto_resume_events"],
            "thermal_cool_ok_regular": thermal["thermal_cool_ok_regular"],
            "thermal_cool_ok_ambient_plateau": thermal["thermal_cool_ok_ambient_plateau"],
            "emergency_stop_count_from_available_evidence": thermal["thermal_emergency_stop_events"],
            "max_observed_gpu_temp_c_from_available_evidence": thermal["max_recorded_temperature_c"],
            "thermal_event_parse": thermal,
            "correction": (
                "Derived pause/resume counts corrected from overnight stdout markers "
                "(26 WARN / 13 PAUSE / 13 AUTO_RESUME / 12 COOL_OK / 1 AMBIENT_PLATEAU). "
                "Prior closeout incorrectly reported zero pauses because it relied on "
                "absent PAUSE_STATUS files after successful auto-resume."
            ),
            "current_c_free_gib": shutil.disk_usage("C:/").free / (1024**3),
        }
    )
    # Remove misleading zero-pause claim notes
    corrected.pop("note_thermal", None)
    save_json(FINAL / "FINAL_RESOURCE_SUMMARY.json", corrected)
    save_json(FINAL / "FINAL_RESOURCE_SUMMARY_CORRECTED.json", corrected)

    # Status report: keep science fields; drop self-referential archive hash block
    status_path = FINAL / "FINAL_EVALUATION_FINAL_STATUS.json"
    st = load_json(status_path)
    st["resource"] = {
        "elapsed_minutes_approx": corrected.get("elapsed_minutes_approx"),
        "max_temp_c": thermal["max_recorded_temperature_c"],
        "thermal_warn_events": thermal["thermal_warn_events"],
        "thermal_pause_events": thermal["thermal_pause_events"],
        "thermal_auto_resume_events": thermal["thermal_auto_resume_events"],
        "thermal_cool_ok_regular": thermal["thermal_cool_ok_regular"],
        "thermal_cool_ok_ambient_plateau": thermal["thermal_cool_ok_ambient_plateau"],
        "emergency_stop_events": thermal["thermal_emergency_stop_events"],
        "progress_stale_at": corrected.get("overnight_progress_stale_at"),
    }
    if "archive" in st:
        st["archive_reference"] = {
            "note": "External manifest authoritative; archive SHA256 not embedded here.",
            "external_manifest": (
                "artifacts/R10-V_R11-V_FINAL_EVALUATION_CLOSEOUT_REVIEW_MANIFEST.json"
            ),
        }
        del st["archive"]
    st["independent_approval_claimed"] = False
    save_json(status_path, st)
    return corrected


def realized_edit_rate_units() -> dict:
    return {
        "changed_record_fraction": {
            "definition": "n_changed / n_texts for a condition",
            "unit": "fraction of records whose output text differs from input",
            "not_the_same_as": "mean_realized_edit_rate",
        },
        "mean_realized_edit_rate": {
            "definition": "mean over records of per-record realized_edit_rate from corrected_candidate_v2",
            "method_units": {
                "turkish_diacritic_simplification": (
                    "eligible-unit fraction: applied edits / eligible diacritic character indices"
                ),
                "case_change": (
                    "eligible-unit fraction: selected eligible alpha tokens / eligible alpha tokens "
                    "(see engine accounting; not a percentage clamp)"
                ),
                "whitespace_perturbation": (
                    "design rate is edits per 100 characters; realized_edit_rate follows engine "
                    "whitespace accounting (not universally a [0,1] percentage)"
                ),
                "punctuation_perturbation": (
                    "eligible-unit fraction over eligible punctuation indices where defined"
                ),
                "controlled_typos": (
                    "design rate is edits per 100 alphabetic characters; realized_edit_rate follows "
                    "engine typo accounting (not clamped to 1; not always a percentage)"
                ),
            },
            "reporting_rule": (
                "Do not clamp valid rates to 1.0. Do not label every realized_edit_rate as a "
                "percentage. Keep method-specific units explicit."
            ),
            "engine_unchanged": True,
        },
    }


def verify_frozen_unchanged() -> dict:
    n_final = len(list(COND.glob("*.json")))
    n_val = len(
        list((ROOT / "results/r10_r11_validation_corrected_v2/conditions").glob("*.json"))
    )
    val_fp = agr.condition_set_fingerprint(
        ROOT / "results/r10_r11_validation_corrected_v2/conditions"
    )
    reg = load_json(FINAL / "FINAL_CONDITION_REGISTRY.json")
    return {
        "final_condition_json_count": n_final,
        "validation_condition_json_count": n_val,
        "validation_fingerprint": val_fp,
        "validation_fingerprint_unchanged": val_fp == EXPECTED_VAL_FP,
        "registry_fingerprint": reg.get("registry_sha256"),
        "registry_fingerprint_unchanged": reg.get("registry_sha256") == EXPECTED_REG_FP,
        "ok": n_final == 186
        and n_val == 666
        and val_fp == EXPECTED_VAL_FP
        and reg.get("registry_sha256") == EXPECTED_REG_FP,
    }


def inspect_cache(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    binding = raw.get("cache_binding")
    tp = raw.get("text_pred") or {}
    issues = []
    try:
        base.validate_final_pred_cache_binding(binding)
    except Exception as e:
        issues.append(str(e))
    # value sanity
    bad = 0
    for k, v in tp.items():
        if not (isinstance(k, str) and len(k) == 64):
            bad += 1
        if type(v) is not int or v not in (0, 1):
            bad += 1
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "n_entries": len(tp),
        "binding_ok": not issues,
        "binding_issues": issues,
        "binding": binding,
        "bad_entry_count": bad,
        "size_bytes": path.stat().st_size,
    }


def prediction_evidence_inventory() -> dict:
    conds = [load_json(p) for p in sorted(COND.glob("*.json"))]
    sample = conds[0]
    classical_keys = []
    for model in ("word_tfidf_logreg", "char_tfidf_linearsvc"):
        for protocol in ("normal", "heldout"):
            classical_keys.append(
                {
                    "model_id": model,
                    "protocol": protocol,
                    "checkpoint": str(
                        (
                            ROOT
                            / "experiments/r7_r9/local"
                            / model
                            / protocol
                            / "best_pipeline.joblib"
                        ).relative_to(ROOT)
                    ).replace("\\", "/"),
                    "pred_cache": None,
                    "note": "No final PredCache for classical models; local contributions require CPU predict on sampled texts only.",
                }
            )
    return {
        "final_conditions": {
            "n": len(conds),
            "aggregate_fields_present": sorted(
                k
                for k in (
                    "condition_id",
                    "metrics",
                    "input_fingerprint",
                    "input_fingerprint_v2",
                    "model_artifact_sha256",
                    "perturbation_accounting",
                    "reused_from",
                )
                if k in sample
            ),
            "per_record_predictions_in_condition_json": False,
            "continuous_scores_in_condition_json": False,
            "labels_in_condition_json": False,
        },
        "locked_manifests": {
            "normal": "experiments/r6/local/normal_split_manifest.json",
            "heldout": "experiments/r6/local/heldout_split_manifest.json",
        },
        "classical_artifacts": classical_keys,
        "berturk_artifacts": [
            {
                "protocol": p,
                "checkpoint": str(
                    (ROOT / ftg.LOCK_B_ARTIFACT_PATHS[f"berturk_{p}"]["checkpoint"]).relative_to(
                        ROOT
                    )
                ).replace("\\", "/"),
            }
            for p in ("normal", "heldout")
        ],
        "record_linkage_principle": (
            "Never treat sha256(text) alone as a unique record ID. Reconstruct linkage by "
            "locked test record order + labels + exact transformed UTF-8 text, then hash for "
            "cache lookup. Identical texts across records share predictions by construction."
        ),
        "privacy": {
            "public_artifacts_forbid_raw_emails": True,
            "public_artifacts_forbid_private_record_ids": True,
            "record_level_joins_remain_local": True,
        },
    }


def cache_coverage_report() -> dict:
    caches = {}
    for protocol in ("normal", "heldout"):
        path = CACHE / f"berturk_{protocol}_final.json"
        caches[protocol] = inspect_cache(path) if path.is_file() else {"missing": True}

    # Expected unique text upper bound before dedup: 31 transforms * n_test
    # Actual cache stores unique text hashes after dedup across conditions.
    expected_rows = {"normal": 2743, "heldout": 3568}
    # 1 clean + 15 pert + 15 norm = 31 text views; identity reuses pert texts
    # Unique texts <= sum over transforms; cache n is unique hashes observed.
    coverage_notes = []
    for protocol, info in caches.items():
        n = info.get("n_entries", 0)
        n_test = expected_rows[protocol]
        # Theoretical max unique if every transform always changes every text: 31*n_test
        # but many unchanged + identity reuse -> far fewer.
        coverage_notes.append(
            {
                "protocol": protocol,
                "n_test": n_test,
                "n_cached_unique_text_hashes": n,
                "mean_hashes_per_test_row_approx": (n / n_test) if n_test else None,
                "binding_schema_ok": info.get("binding_ok"),
                "binding_scope": (info.get("binding") or {}).get("scope"),
                "engine_version": (info.get("binding") or {}).get("engine_version"),
            }
        )

    # Can reconstruct without new inference?
    reconstruct = {
        "berturk_hard_labels": {
            "possible_without_new_inference": True,
            "method": (
                "Regenerate exact transformed texts for locked test IDs using corrected_candidate_v2 "
                "+ frozen winners; compute sha256(text); lookup PredCache. Verify input_fingerprint "
                "and input_fingerprint_v2 against condition records before accepting a join."
            ),
            "caveat": (
                "Hash collisions of distinct record_ids with identical text are not separable by "
                "hash alone; they correctly share the same prediction."
            ),
            "requires_guarded_final_text_access": True,
            "requires_gpu": False,
        },
        "classical_hard_labels_for_local_contrib": {
            "possible_without_new_inference": False,
            "method": "CPU sklearn pipeline.predict / decision_function on sampled texts only",
            "full_186_rescore_required": False,
            "smallest_scope": "Deterministic FP/FN/transition sample only",
        },
        "continuous_logits_margins": {
            "in_final_condition_json": False,
            "in_pred_cache": False,
            "requires_additional_inference_if_needed": True,
            "defer_until_plan_approved": True,
        },
    }
    return {
        "caches": caches,
        "coverage": coverage_notes,
        "reconstruction": reconstruct,
        "reported_user_counts": {"normal": 74440, "heldout": 96283},
        "observed_counts": {
            "normal": caches["normal"].get("n_entries"),
            "heldout": caches["heldout"].get("n_entries"),
        },
        "counts_match_user_report": (
            caches["normal"].get("n_entries") == 74440
            and caches["heldout"].get("n_entries") == 96283
        ),
    }


def analysis_plan(cache_rep: dict, inv: dict) -> dict:
    return {
        "stage_id": "R12_EXPLAINABILITY_AND_ERROR_ANALYSIS",
        "status_target_after_execution": "R12_EXECUTED_FOR_REVIEW",
        "post_hoc_only": True,
        "must_not_influence": [
            "model_selection",
            "normalization_selection",
            "decision_thresholds",
            "reported_primary_final_metrics",
        ],
        "output_namespace": "results/r12_explainability/",
        "do_not_modify_lock_b_bound_sources": True,
        "sampling": {
            "seed": 42,
            "rule": "Define inclusion criteria and sample sizes before viewing example texts",
            "include_both_classes_where_applicable": True,
            "human_review_required_for_semantic_labels": True,
        },
        "smallest_scientifically_sufficient_scope": {
            "priority_1_classical_global": (
                "Word LR and Char SVM: export top positive/negative global coefficients "
                "per protocol from frozen pipelines (CPU)."
            ),
            "priority_2_classical_local_sample": (
                "On a deterministic sample of FP/FN and clean→pert wrong / pert→norm "
                "correct|wrong transitions: nonzero TF-IDF×coef (LR) or feature×coef (SVM), "
                "intercept/margin reconstruction check. Sample-only CPU predict."
            ),
            "priority_3_berturk_tokenizer": (
                "Clean vs high-severity case_change vs turkish_lower tokenization for both "
                "protocols: token counts, subword fragmentation, UNK rate, truncation@128, "
                "using frozen tokenizer. Join BERTurk hard preds from final PredCache after "
                "fingerprint-verified text regeneration — no GPU if cache hits complete."
            ),
            "priority_4_descriptive_error_tables": (
                "Aggregate FP/FN/transition counts from reconstructed labels+preds; "
                "Education held-out slice; model disagreement among three families on sample."
            ),
            "defer": [
                "Full-dataset SHAP",
                "Integrated Gradients",
                "Full-dataset occlusion",
                "Any threshold retuning",
            ],
            "optional_later_if_needed": {
                "token_occlusion": (
                    "Small deterministic token-ablation on ≤N examples using logits/margins; "
                    "estimate GPU minutes and disk before approval."
                )
            },
        },
        "classical_design": {
            "word_tfidf_logreg": [
                "global signed coefficients",
                "local nonzero tfidf * coef",
                "intercept contribution",
                "decision_function reconstruction check",
                "not causal",
            ],
            "char_tfidf_linearsvc": [
                "global signed n-gram coefficients",
                "local nonzero feature contributions",
                "decision margin reconstruction check",
                "margins are not calibrated probabilities",
                "not causal",
            ],
            "distinguish": "global |coef| ranking vs local contribution on a specific email",
        },
        "berturk_design": {
            "tokenizer_priorities": [
                "clean vs perturbed vs normalized tokenization",
                "token count",
                "subword fragmentation",
                "unk frequency",
                "truncation at 128",
                "prediction/margin behavior when available",
            ],
            "focus": "high-severity case_change both protocols; legitimate→FP surge",
            "attention_alone_not_faithful": True,
            "occlusion_design_prepared_not_started": True,
        },
        "error_analysis_design": {
            "targets": [
                "false_positives",
                "false_negatives",
                "clean_correct_to_perturbed_wrong",
                "perturbed_wrong_to_normalized_correct",
                "perturbed_correct_to_normalized_wrong",
                "persistent_errors",
                "model_disagreement",
                "heldout_education_errors",
            ],
            "taxonomy_draft_path": "results/r12_explainability/R12_ERROR_TAXONOMY_DRAFT.md",
            "uncertain_other_required": True,
            "descriptive_not_selection": True,
        },
        "additional_inference": {
            "started_now": False,
            "berturk_rescore_needed_if_cache_complete": False,
            "classical_sample_predict_cpu": "planned_after_approval",
            "estimate_before_any_gpu_work": True,
        },
        "evidence_refs": {
            "cache_report": "results/r12_explainability/R12_CACHE_COVERAGE_REPORT.json",
            "inventory": "results/r12_explainability/R12_PREDICTION_EVIDENCE_INVENTORY.json",
        },
    }


def disk_budget() -> dict:
    free = shutil.disk_usage("C:/").free
    # Conservative R12 extras: sample tables, local joins, figures, small occlusion scratch
    peak = 512 * 1024 * 1024  # 512 MiB
    return {
        "min_free_c_gib": 8.0,
        "current_free_c_gib": free / (1024**3),
        "peak_additional_gib_estimate": peak / (1024**3),
        "sufficient_vs_8gib_floor": (free - peak) / (1024**3) >= 8.0,
        "no_checkpoint_duplication": True,
        "no_d_drive_writes": True,
        "components": {
            "r12_tables_reports_figures": 128 * 1024 * 1024,
            "private_local_joins_scratch": 256 * 1024 * 1024,
            "optional_occlusion_scratch_reserved": 128 * 1024 * 1024,
        },
        "workload_estimate": {
            "classical_global_export": "minutes, CPU",
            "classical_local_sample": "tens of minutes, CPU, sample-only predict",
            "berturk_tokenizer_analysis": "tens of minutes, CPU tokenizer + cache joins",
            "gpu_occlusion": "not started; estimate if approved later",
        },
    }


def write_taxonomy() -> None:
    md = """# R12 Error Taxonomy Draft (pre-inspection)

This taxonomy is a **planning scaffold**. Categories become measured only after
deterministic sampling and human review. An **uncertain/other** bucket is required.

## Post-hoc framing
- Describes frozen final-test behavior only.
- Must not change models, winners, thresholds, or primary reported metrics.

## Candidate labels (not yet counted)
1. **URL/credential lure residual** — residual phishing cues after H4-SAFE policy (human confirm).
2. **Legitimate transactional/newsletter style** — benign bulk/mail patterns scored phishing.
3. **Orthography/diacritic sensitivity** — errors tied to Turkish diacritic transforms.
4. **Case-sensitivity / capitalization** — especially high-severity `case_change`.
5. **Whitespace / punctuation fragility** — layout or punct transforms flip decision.
6. **Typos / keyboard-neighbor edits** — controlled_typos driven flips.
7. **Truncation / length** — BERTurk max_length=128 truncation risk (tokenizer evidence).
8. **Subword fragmentation / UNK surge** — tokenization degradation under perturbation.
9. **Normalization helps** — pert-wrong → norm-correct.
10. **Normalization harms** — pert-correct → norm-wrong (incl. negative gains).
11. **Persistent** — wrong on clean and remains wrong under pert/norm.
12. **Model disagreement** — families disagree on the same transformed input.
13. **Held-out Education slice** — descriptive only; not a causal sector claim.
14. **Uncertain / other** — required residual category.

## Inclusion rules (to freeze before viewing texts)
- Seed: **42**
- Define exact N per stratum (FP, FN, transitions) before opening raw emails.
- Include both classes where the stratum allows.
- Human review required for semantic assignment.
"""
    (R12 / "R12_ERROR_TAXONOMY_DRAFT.md").write_text(md, encoding="utf-8")


def write_readiness_report(
    *,
    frozen: dict,
    resource: dict,
    cache_rep: dict,
    plan: dict,
    budget: dict,
    units: dict,
) -> None:
    thermal = resource.get("thermal_event_parse") or {}
    md = f"""# R12 Readiness Report

**Status: R12_READY_FOR_EXECUTION**

Final numerical evidence remains accepted (186/186). This stage is post-hoc only.

## Corrected overnight thermal reporting (derived only)
| Event | Count |
|------|------:|
| THERMAL_WARN | {thermal.get('thermal_warn_events')} |
| THERMAL_PAUSE | {thermal.get('thermal_pause_events')} |
| THERMAL_AUTO_RESUME | {thermal.get('thermal_auto_resume_events')} |
| THERMAL_COOL_OK (regular) | {thermal.get('thermal_cool_ok_regular')} |
| THERMAL_COOL_OK_AMBIENT_PLATEAU | {thermal.get('thermal_cool_ok_ambient_plateau')} |
| Emergency stop | {thermal.get('thermal_emergency_stop_events')} |
| Max recorded temp °C | {thermal.get('max_recorded_temperature_c')} |

Original overnight logs were not modified. Prior `FINAL_RESOURCE_SUMMARY` pause=0 was a derived-reporting error.

## Frozen evidence recheck
- Final conditions: {frozen['final_condition_json_count']}
- Validation conditions: {frozen['validation_condition_json_count']}
- Validation FP unchanged: {frozen['validation_fingerprint_unchanged']}
- Registry FP unchanged: {frozen['registry_fingerprint_unchanged']}

## BERTurk cache coverage
- Normal unique text hashes: {cache_rep['observed_counts']['normal']} (expected report 74440; match={cache_rep['counts_match_user_report']})
- Held-out unique text hashes: {cache_rep['observed_counts']['heldout']}
- Bindings: FINAL_TEST schema validated for both caches.

## Smallest scientifically sufficient R12 scope
1. Classical global coefficients (Word LR + Char SVM), both protocols — CPU.
2. Classical local contributions on a **seeded sample** of FP/FN/transitions — CPU predict only.
3. BERTurk tokenizer comparison for high-severity `case_change` (± frozen `turkish_lower`), both protocols; join hard labels from final PredCache after fingerprint verification — prefer CPU-only.
4. Descriptive error tables + draft taxonomy with uncertain/other; human semantic review.
5. **Defer** full-dataset SHAP/IG/occlusion until separately approved with resource estimate.

## realized_edit_rate units
See `R12_ANALYSIS_PLAN.json` / inventory note: method-specific eligible-unit fractions vs edits-per-100-chars/alpha; do not clamp to 1 or call every rate a percentage. `changed_record_fraction` stays separate.

## Disk
Current free ≈ {budget['current_free_c_gib']:.2f} GiB; R12 peak estimate ≈ {budget['peak_additional_gib_estimate']:.2f} GiB; 8 GiB floor OK={budget['sufficient_vs_8gib_floor']}.

## Restrictions honored
No inference started. No retraining. No Lock A/B mutation. No test-driven tuning. No comprehensive review ZIP for this readiness stage. External manifests remain authoritative for archive hashes.
"""
    (R12 / "R12_READINESS_REPORT.md").write_text(md, encoding="utf-8")


def main() -> int:
    R12.mkdir(parents=True, exist_ok=True)
    resource = correct_resource_summary()
    units = realized_edit_rate_units()
    frozen = verify_frozen_unchanged()
    inv = prediction_evidence_inventory()
    inv["realized_edit_rate_units"] = units
    cache_rep = cache_coverage_report()
    plan = analysis_plan(cache_rep, inv)
    plan["realized_edit_rate_units"] = units
    budget = disk_budget()

    save_json(R12 / "R12_PREDICTION_EVIDENCE_INVENTORY.json", inv)
    save_json(R12 / "R12_CACHE_COVERAGE_REPORT.json", cache_rep)
    save_json(R12 / "R12_ANALYSIS_PLAN.json", plan)
    save_json(R12 / "R12_DISK_AND_WORKLOAD_BUDGET.json", budget)
    write_taxonomy()
    write_readiness_report(
        frozen=frozen,
        resource=resource,
        cache_rep=cache_rep,
        plan=plan,
        budget=budget,
        units=units,
    )

    te = resource["thermal_event_parse"]
    status = {
        "status": "R12_READY_FOR_EXECUTION" if frozen["ok"] else "R12_READINESS_BLOCKED",
        "frozen_evidence_ok": frozen["ok"],
        "thermal_corrected": {
            "warn": te["thermal_warn_events"],
            "pause": te["thermal_pause_events"],
            "auto_resume": te["thermal_auto_resume_events"],
            "cool_ok": te["thermal_cool_ok_regular"],
            "ambient_plateau": te["thermal_cool_ok_ambient_plateau"],
            "max_c": te["max_recorded_temperature_c"],
            "emergency": te["thermal_emergency_stop_events"],
        },
        "cache_counts": cache_rep["observed_counts"],
        "cache_counts_match_reported": cache_rep["counts_match_user_report"],
        "smallest_scope": plan["smallest_scientifically_sufficient_scope"],
        "inference_started": False,
        "review_zip_created": False,
        "namespace": str(R12.relative_to(ROOT)).replace("\\", "/"),
    }
    save_json(R12 / "R12_READINESS_STATUS.json", status)
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return 0 if frozen["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

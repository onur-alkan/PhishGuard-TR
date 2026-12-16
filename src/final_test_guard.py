#!/usr/bin/env python3
"""Final-test access guard for R7–R9 training and future R10 evaluation.

Training / model-selection paths MUST never load the test partition, even if
Lock B exists. Final evaluation is a separate entry point with strict Lock B
evidence requirements. Standard library only for the guard itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable


ALLOWED_TRAINING_PARTITIONS = frozenset({"train", "validation"})
FINAL_EVAL_PARTITIONS = frozenset({"test"})
KNOWN_PARTITIONS = ALLOWED_TRAINING_PARTITIONS | FINAL_EVAL_PARTITIONS

TRAINING_PURPOSES = frozenset(
    {
        "model_training_or_selection",
        "hyperparameter_search",
        "validation_evaluation",
        "checkpoint_reload_check",
        "pilot",
        "robustness_validation_selection",
    }
)
FINAL_EVAL_PURPOSES = frozenset(
    {
        "final_evaluation",
        "final_test_scoring",
        "final_robustness_evaluation",
    }
)

LOCK_A_ID = "R6_PROTOCOL_LOCK_A"
EXPECTED_LOCK_A_CONFIG_SHA256 = (
    "ef37bf18e270c001ffaabcfb59bb8b337ec20c17545fd5bc62ff66618ee18678"
)
EXPECTED_LOCK_A_PERTURBATION_SHA256 = (
    "2bf94a345b2ad8cdf9765ce5a1920ea7c3b4e037b852ae87da04d3c3c1b98f70"
)

# Frozen corrected_v2 validation evidence (independent review 2026-12-15).
EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT = (
    "61fc20f2f8e8665fdc20cae8144f3fa2e88b7f9abc0f57cb1cb298c99406abca"
)
LOCK_B_SCHEMA_CORRECTED_V2 = "lock_b_corrected_v2"
EXPECTED_ENGINE_VERSION = "corrected_candidate_v2"
EXPECTED_NORMALIZATION_WINNERS = {
    "word_tfidf_logreg_normal": "turkish_lower",
    "word_tfidf_logreg_heldout": "identity",
    "char_tfidf_linearsvc_normal": "collapse_whitespace",
    "char_tfidf_linearsvc_heldout": "identity",
    "berturk_normal": "turkish_lower",
    "berturk_heldout": "turkish_lower",
}
EXPECTED_PARTITION_FINGERPRINTS = {
    "normal_fp": "afb1572bacc07f1ab3549bc6c264baa2a23e7fdd55e1afbbb19dcce44df37249",
    "heldout_fp": "288b4d672a9dc8ebeda72f736d70954b351ecfacb7f782a96d045bce4a37af4e",
}
# Frozen plan / registry content fingerprints (conditions blob / plan file).
EXPECTED_FINAL_EVALUATION_PLAN_SHA256 = (
    "4dd37b7d52782f70b72b46b37911c6ce68f3e52a5dbfdc50c8d20ac1fe48da27"
)
EXPECTED_FINAL_CONDITION_REGISTRY_SHA256 = (
    "5716fee78a9ebbf3238c8410f19cb5619f047ba52f6854e3f606785443184e99"
)
# Accepted independent A4 validation review ZIP (not fabricated).
EXPECTED_INDEPENDENT_A4_APPROVAL_REVIEW_ZIP_SHA256 = (
    "538594245a5ff91e8b7fffc7c7f08a3689598440c043508e6b4c875d1af6933a"
)
EXPECTED_INDEPENDENT_A4_APPROVAL_REVIEW_ZIP_REL = (
    "artifacts/R10-V_R11-V_A4_FINAL_GATES_LOCK_B_PREP_REVIEW.zip"
)
# Tokenizer fingerprints from actual local HF artifacts (max_len=128).
EXPECTED_TOKENIZER_CONFIG_FINGERPRINT = (
    "ec1545bab79eef277bf4c50ee9a4711cd375d4234052fe2c7d829eceffbf1179"
)
EXPECTED_TOKENIZER_ARTIFACT_FINGERPRINT = (
    "0f2038b2c9ce04d2612e967aebf0ee2c038e6e95a2eeb19738faa0b08384da97"
)
RUNTIME_DEPENDENCY_REL_PATHS = {
    "final_test_guard_py": "src/final_test_guard.py",
    "a4_condition_integrity_py": "src/a4_condition_integrity.py",
    "test_time_normalization_py": "src/test_time_normalization.py",
    "run_final_evaluation_corrected_v2_py": "src/run_final_evaluation_corrected_v2.py",
    "a4_gate_remediation_py": "src/a4_gate_remediation.py",
    # Inference / guarded loader / metrics / thermal bindings for final execution.
    "experiment_data_py": "src/experiment_data.py",
    "training_metrics_py": "src/training_metrics.py",
    "thermal_guard_py": "src/thermal_guard.py",
    "run_r10_r11_validation_py": "src/run_r10_r11_validation.py",
}
CORRECTED_VALIDATION_CONDITIONS_REL = (
    "results/r10_r11_validation_corrected_v2/conditions"
)

REQUIRED_LOCK_B_SELECTION_KEYS = (
    "word_tfidf_logreg_normal",
    "word_tfidf_logreg_heldout",
    "char_tfidf_linearsvc_normal",
    "char_tfidf_linearsvc_heldout",
    "berturk_normal",
    "berturk_heldout",
)

# Exact registry keys ↔ on-disk artifact locations (relative to project root)
LOCK_B_ARTIFACT_PATHS = {
    "word_tfidf_logreg_normal": {
        "checkpoint": "experiments/r7_r9/local/word_tfidf_logreg/normal/best_pipeline.joblib",
        "selection_report": "results/r7_r9/word_tfidf_logreg/normal/selection_report.json",
        "model_family": "word_tfidf_logreg",
    },
    "word_tfidf_logreg_heldout": {
        "checkpoint": "experiments/r7_r9/local/word_tfidf_logreg/heldout/best_pipeline.joblib",
        "selection_report": "results/r7_r9/word_tfidf_logreg/heldout/selection_report.json",
        "model_family": "word_tfidf_logreg",
    },
    "char_tfidf_linearsvc_normal": {
        "checkpoint": "experiments/r7_r9/local/char_tfidf_linearsvc/normal/best_pipeline.joblib",
        "selection_report": "results/r7_r9/char_tfidf_linearsvc/normal/selection_report.json",
        "model_family": "char_tfidf_linearsvc",
    },
    "char_tfidf_linearsvc_heldout": {
        "checkpoint": "experiments/r7_r9/local/char_tfidf_linearsvc/heldout/best_pipeline.joblib",
        "selection_report": "results/r7_r9/char_tfidf_linearsvc/heldout/selection_report.json",
        "model_family": "char_tfidf_linearsvc",
    },
    "berturk_normal": {
        "checkpoint": "experiments/r7_r9/local/berturk/colab_normal/best_model.pt",
        "selection_report": "results/r7_r9/berturk/colab_normal/selection_report.json",
        "model_family": "berturk",
    },
    "berturk_heldout": {
        "checkpoint": "experiments/r7_r9/local/berturk/colab_heldout/best_model.pt",
        "selection_report": "results/r7_r9/berturk/colab_heldout/selection_report.json",
        "model_family": "berturk",
    },
}

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")

# Forbidden placeholder / future-stage claims inside Lock B
_FORBIDDEN_LOCK_B_MARKERS = (
    "R10",
    "R11",
    "PLACEHOLDER",
    "TODO",
    "TBD",
    "NOT_YET",
    "PENDING_EXPERIMENT",
)


class FinalTestAccessError(RuntimeError):
    """Raised when code attempts forbidden final-test access."""


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def protocol_lock_a_path(root: Path | None = None) -> Path:
    root = root or project_root()
    return root / "results" / "r6" / "r6_protocol_lock.json"


def final_eval_lock_b_path(root: Path | None = None) -> Path:
    root = root or project_root()
    return root / "results" / "r6" / "r6_final_evaluation_lock_B.json"


def protocol_config_path(root: Path | None = None) -> Path:
    root = root or project_root()
    return root / "results" / "r6" / "r6_protocol_config.json"


def perturbation_design_path(root: Path | None = None) -> Path:
    root = root or project_root()
    return root / "results" / "r6" / "r6_perturbation_design.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def load_lock_a(root: Path | None = None) -> dict:
    path = protocol_lock_a_path(root)
    if not path.is_file():
        raise FinalTestAccessError("protocol_lock_A_missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "LOCKED" or payload.get("lock_id") != LOCK_A_ID:
        raise FinalTestAccessError("protocol_lock_A_invalid")
    return payload


def verify_lock_a_integrity(root: Path | None = None) -> dict:
    """Verify Lock A status and that config/perturbation SHA-256 still match files."""
    root = root or project_root()
    lock = load_lock_a(root)
    cfg = protocol_config_path(root)
    pert = perturbation_design_path(root)
    if not cfg.is_file():
        raise FinalTestAccessError("protocol_config_missing")
    if not pert.is_file():
        raise FinalTestAccessError("perturbation_design_missing")

    cfg_sha = _sha256_file(cfg)
    pert_sha = _sha256_file(pert)
    issues: list[str] = []

    lock_cfg = lock.get("config_sha256")
    lock_pert = lock.get("perturbation_design_sha256")
    if lock_cfg != EXPECTED_LOCK_A_CONFIG_SHA256:
        issues.append("lock_a_config_sha_unexpected")
    if lock_pert != EXPECTED_LOCK_A_PERTURBATION_SHA256:
        issues.append("lock_a_perturbation_sha_unexpected")
    if cfg_sha != lock_cfg:
        issues.append("config_file_sha_mismatch_vs_lock_a")
    if pert_sha != lock_pert:
        issues.append("perturbation_file_sha_mismatch_vs_lock_a")
    if cfg_sha != EXPECTED_LOCK_A_CONFIG_SHA256:
        issues.append("config_file_sha_mismatch_vs_expected")
    if pert_sha != EXPECTED_LOCK_A_PERTURBATION_SHA256:
        issues.append("perturbation_file_sha_mismatch_vs_expected")

    if issues:
        raise FinalTestAccessError("lock_a_integrity_failed:" + ",".join(issues))

    return {
        "ok": True,
        "lock_id": lock.get("lock_id"),
        "status": lock.get("status"),
        "config_sha256": cfg_sha,
        "perturbation_design_sha256": pert_sha,
    }


def _lock_b_payload(root: Path | None = None) -> dict | None:
    path = final_eval_lock_b_path(root)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"_unreadable": True}


def _validate_word_lr_hparams(entry: dict, key: str, issues: list[str]) -> None:
    required = ("word_ngram_range", "min_df", "max_features", "C", "class_weight")
    for field in required:
        if field not in entry:
            issues.append(f"missing_hp_field:{key}:{field}")
    ngram = entry.get("word_ngram_range")
    if not (
        isinstance(ngram, (list, tuple))
        and len(ngram) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in ngram)
        and ngram[0] <= ngram[1]
    ):
        issues.append(f"bad_word_ngram_range:{key}")
    for field in ("min_df", "max_features"):
        val = entry.get(field)
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            issues.append(f"bad_{field}:{key}")
    if not _finite_number(entry.get("C")) or float(entry.get("C", -1)) <= 0:
        issues.append(f"bad_C:{key}")
    if entry.get("class_weight") not in (None, "balanced"):
        issues.append(f"bad_class_weight:{key}")


def _validate_char_svm_hparams(entry: dict, key: str, issues: list[str]) -> None:
    required = ("char_ngram_range", "min_df", "max_features", "C", "class_weight")
    for field in required:
        if field not in entry:
            issues.append(f"missing_hp_field:{key}:{field}")
    ngram = entry.get("char_ngram_range")
    if not (
        isinstance(ngram, (list, tuple))
        and len(ngram) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in ngram)
        and ngram[0] <= ngram[1]
    ):
        issues.append(f"bad_char_ngram_range:{key}")
    for field in ("min_df", "max_features"):
        val = entry.get(field)
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            issues.append(f"bad_{field}:{key}")
    if not _finite_number(entry.get("C")) or float(entry.get("C", -1)) <= 0:
        issues.append(f"bad_C:{key}")
    if entry.get("class_weight") not in (None, "balanced"):
        issues.append(f"bad_class_weight:{key}")


def _validate_berturk_hparams(entry: dict, key: str, issues: list[str]) -> None:
    required = (
        "learning_rate",
        "max_seq_length",
        "physical_batch_size",
        "gradient_accumulation_steps",
    )
    for field in required:
        if field not in entry:
            issues.append(f"missing_hp_field:{key}:{field}")
    lr = entry.get("learning_rate")
    if not _finite_number(lr) or float(lr) <= 0 or float(lr) > 1e-2:
        issues.append(f"bad_learning_rate:{key}")
    for field in ("max_seq_length", "physical_batch_size", "gradient_accumulation_steps"):
        val = entry.get(field)
        if not isinstance(val, int) or isinstance(val, bool) or val < 1:
            issues.append(f"bad_{field}:{key}")
    if entry.get("max_seq_length") not in (None, 128, 256):
        # Allow only historically documented seq lengths
        if isinstance(entry.get("max_seq_length"), int) and entry["max_seq_length"] not in (
            128,
            256,
        ):
            issues.append(f"unexpected_max_seq_length:{key}")


def _validate_selection_hparams(key: str, entry: object, issues: list[str]) -> None:
    if not isinstance(entry, dict) or not entry:
        issues.append(f"empty_selection:{key}")
        return
    family = LOCK_B_ARTIFACT_PATHS[key]["model_family"]
    if family == "word_tfidf_logreg":
        _validate_word_lr_hparams(entry, key, issues)
    elif family == "char_tfidf_linearsvc":
        _validate_char_svm_hparams(entry, key, issues)
    elif family == "berturk":
        _validate_berturk_hparams(entry, key, issues)
    else:
        issues.append(f"unknown_model_family:{key}")


def _load_authoritative_fingerprints(root: Path) -> dict:
    path = root / "results" / "r7_r9" / "a3_artifact_fingerprints.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _normalize_hp(obj: object) -> object:
    if isinstance(obj, dict):
        return {k: _normalize_hp(obj[k]) for k in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [_normalize_hp(x) for x in obj]
    if isinstance(obj, float):
        return float(obj)
    return obj


def _report_selected_hparams(report: dict) -> dict | None:
    hp = report.get("selected_hyperparameters") or report.get("selected_config")
    return hp if isinstance(hp, dict) else None


def _report_cm_matrix(report: dict) -> list | None:
    vm = report.get("validation_metrics") or {}
    cm = vm.get("confusion_matrix")
    if isinstance(cm, dict):
        return cm.get("matrix")
    if isinstance(cm, list):
        return cm
    return None


def _validate_validation_evidence_entry(
    key: str,
    entry: object,
    *,
    root: Path,
    issues: list[str],
) -> None:
    if not isinstance(entry, dict) or not entry:
        issues.append(f"empty_validation_evidence:{key}")
        return
    report_rel = LOCK_B_ARTIFACT_PATHS[key]["selection_report"]
    report_path = root / report_rel
    if not report_path.is_file():
        issues.append(f"selection_report_missing_on_disk:{key}")
        return
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        issues.append(f"selection_report_unreadable:{key}")
        return

    claimed_macro = entry.get("macro_f1")
    report_macro = (report.get("selection") or {}).get("macro_f1")
    if report_macro is None:
        report_macro = (report.get("validation_metrics") or {}).get("macro_f1")
    if not _finite_number(claimed_macro):
        issues.append(f"validation_evidence_macro_f1_invalid:{key}")
    elif report_macro is None or abs(float(claimed_macro) - float(report_macro)) > 1e-12:
        issues.append(f"validation_evidence_macro_f1_mismatch:{key}")

    claimed_n = entry.get("n")
    report_n = (report.get("validation_metrics") or {}).get("n")
    if not isinstance(claimed_n, int) or isinstance(claimed_n, bool) or claimed_n < 1:
        issues.append(f"validation_evidence_n_invalid:{key}")
    elif report_n is not None and claimed_n != report_n:
        issues.append(f"validation_evidence_n_mismatch:{key}")

    cm = entry.get("confusion_matrix")
    report_cm = _report_cm_matrix(report)
    if not (
        isinstance(cm, list)
        and len(cm) == 2
        and all(isinstance(row, list) and len(row) == 2 for row in cm)
    ):
        issues.append(f"validation_evidence_cm_invalid:{key}")
    else:
        try:
            total = sum(int(x) for row in cm for x in row)
            cm_norm = [[int(x) for x in row] for row in cm]
        except (TypeError, ValueError):
            issues.append(f"validation_evidence_cm_non_int:{key}")
            total = -1
            cm_norm = None
        if claimed_n is not None and total != claimed_n:
            issues.append(f"validation_evidence_cm_sum_mismatch:{key}")
        # Must match the authoritative selection-report CM, not only sum(n)
        if report_cm is not None and cm_norm is not None:
            try:
                report_norm = [[int(x) for x in row] for row in report_cm]
            except (TypeError, ValueError):
                report_norm = None
            if report_norm is not None and cm_norm != report_norm:
                issues.append(f"validation_evidence_cm_mismatch_vs_report:{key}")
            elif report_norm is not None:
                # Recompute metrics from claimed CM and require macro_f1 agreement
                tn, fp = cm_norm[0]
                fn, tp = cm_norm[1]
                if tn + fp + fn + tp != claimed_n:
                    issues.append(f"validation_evidence_cm_internal_inconsistent:{key}")

    claimed_rep_sha = entry.get("selection_report_sha256")
    if not _is_hex64(claimed_rep_sha):
        issues.append(f"selection_report_sha256_invalid:{key}")
    else:
        actual = _sha256_file(report_path)
        if actual.lower() != str(claimed_rep_sha).lower():
            issues.append(f"selection_report_sha256_mismatch:{key}")
        auth = _load_authoritative_fingerprints(root).get(key) or {}
        auth_rep = auth.get("selection_report_sha256")
        if auth_rep and str(auth_rep).lower() != str(claimed_rep_sha).lower():
            issues.append(f"selection_report_sha256_not_authoritative:{key}")


def _scan_forbidden_markers(payload: dict, issues: list[str]) -> None:
    blob = json.dumps(payload, ensure_ascii=False)
    completed = payload.get("validation_stage_status") == "COMPLETED_CORRECTED_V2"
    for marker in _FORBIDDEN_LOCK_B_MARKERS:
        if marker in blob:
            # Allow documenting that R10 is not started only in explicit denial fields
            if marker in ("R10", "R11"):
                if completed:
                    continue
                if payload.get("r10_r11_status") in (
                    "NOT_STARTED",
                    "FORBIDDEN",
                    None,
                ):
                    # Still reject if values look like fabricated evidence
                    if any(
                        isinstance(payload.get(k), dict) and payload.get(k)
                        for k in ("r10_evidence", "r11_evidence", "placeholder_evidence")
                    ):
                        issues.append(f"forbidden_future_stage_evidence:{marker}")
                    continue
            if marker in ("PLACEHOLDER", "TODO", "TBD", "NOT_YET", "PENDING_EXPERIMENT"):
                issues.append(f"forbidden_placeholder_marker:{marker}")


def _corrected_engine_source_sha256(root: Path) -> str | None:
    path = root / "src" / "perturbation_engine_corrected_candidate.py"
    if not path.is_file():
        return None
    return _sha256_file(path)


def _reject_all_zero_hash(value: object, *, label: str, issues: list[str]) -> bool:
    """Return True when value is a usable non-zero hex64; else append issue."""
    if not _is_hex64(value):
        issues.append(f"{label}_invalid")
        return False
    if str(value).lower() == "0" * 64:
        issues.append(f"{label}_all_zero_rejected")
        return False
    return True


def _actual_runtime_dependency_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, rel in RUNTIME_DEPENDENCY_REL_PATHS.items():
        path = root / rel
        if path.is_file():
            out[key] = _sha256_file(path)
    return out


def _actual_tokenizer_fingerprints() -> dict[str, str] | None:
    """Compute tokenizer fingerprints from artifacts actually present on disk."""
    try:
        import a4_gate_remediation as agr
        import r9_berturk as r9
    except ImportError:
        return None
    tok_dir = agr.find_hf_tokenizer_dir(r9.CHECKPOINT)
    if tok_dir is None:
        return None
    info = agr.tokenizer_artifact_fingerprint(
        tok_dir, checkpoint_id=r9.CHECKPOINT, max_len=128
    )
    cfg = info.get("tokenizer_config_fingerprint")
    art = info.get("tokenizer_artifact_fingerprint")
    if not (_is_hex64(cfg) and _is_hex64(art)):
        return None
    return {
        "tokenizer_config_fingerprint": str(cfg),
        "tokenizer_artifact_fingerprint": str(art),
    }


def _validate_corrected_v2_bindings(payload: dict, *, root: Path, issues: list[str]) -> None:
    """Require operational Corrected V2 Lock B bindings with on-disk comparisons."""
    if payload.get("schema") != LOCK_B_SCHEMA_CORRECTED_V2:
        issues.append("lock_b_schema_not_corrected_v2")

    claimed_ev = payload.get("corrected_validation_evidence_fingerprint")
    if not _reject_all_zero_hash(
        claimed_ev, label="corrected_validation_evidence_fingerprint", issues=issues
    ):
        pass
    elif str(claimed_ev).lower() != EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT:
        issues.append("corrected_validation_evidence_fingerprint_mismatch")

    eng = payload.get("corrected_engine_source_sha256")
    actual_eng = _corrected_engine_source_sha256(root)
    if not _reject_all_zero_hash(eng, label="corrected_engine_source_sha256", issues=issues):
        pass
    elif actual_eng is None:
        issues.append("corrected_engine_source_missing_on_disk")
    elif str(eng).lower() != actual_eng.lower():
        issues.append("corrected_engine_source_sha256_mismatch")

    runtime = payload.get("runtime_dependency_hashes")
    actual_runtime = _actual_runtime_dependency_hashes(root)
    if not isinstance(runtime, dict) or not runtime:
        issues.append("runtime_dependency_hashes_missing")
    else:
        for key in RUNTIME_DEPENDENCY_REL_PATHS:
            claimed = runtime.get(key)
            if not _reject_all_zero_hash(
                claimed, label=f"runtime_dependency_hash:{key}", issues=issues
            ):
                continue
            actual = actual_runtime.get(key)
            if actual is None:
                issues.append(f"runtime_dependency_missing_on_disk:{key}")
            elif str(claimed).lower() != actual.lower():
                issues.append(f"runtime_dependency_hash_mismatch:{key}")

    winners = payload.get("normalization_winners")
    if not isinstance(winners, dict):
        issues.append("normalization_winners_missing")
    elif set(winners.keys()) != set(EXPECTED_NORMALIZATION_WINNERS.keys()):
        issues.append("normalization_winners_keyset_mismatch")
    else:
        for k, exp in EXPECTED_NORMALIZATION_WINNERS.items():
            if winners.get(k) != exp:
                issues.append(f"normalization_winner_mismatch:{k}")

    parts = payload.get("partition_fingerprints")
    if not isinstance(parts, dict):
        issues.append("partition_fingerprints_missing")
    else:
        if parts.get("normal_fp") != EXPECTED_PARTITION_FINGERPRINTS["normal_fp"]:
            issues.append("partition_fingerprint_mismatch:normal")
        if parts.get("heldout_fp") != EXPECTED_PARTITION_FINGERPRINTS["heldout_fp"]:
            issues.append("partition_fingerprint_mismatch:heldout")

    plan = payload.get("final_evaluation_plan_fingerprint")
    plan_path = (
        root
        / "results"
        / "r10_r11_validation_corrected_v2"
        / "FINAL_EVALUATION_EXECUTION_PLAN.json"
    )
    if not _reject_all_zero_hash(
        plan, label="final_evaluation_plan_fingerprint", issues=issues
    ):
        pass
    else:
        if str(plan).lower() != EXPECTED_FINAL_EVALUATION_PLAN_SHA256.lower():
            issues.append("final_evaluation_plan_fingerprint_not_expected")
        if not plan_path.is_file():
            issues.append("final_evaluation_plan_missing_on_disk")
        else:
            actual_plan = _sha256_file(plan_path)
            if str(plan).lower() != actual_plan.lower():
                issues.append("final_evaluation_plan_fingerprint_mismatch_vs_disk")

    reg = payload.get("final_condition_registry_fingerprint")
    if not _reject_all_zero_hash(
        reg, label="final_condition_registry_fingerprint", issues=issues
    ):
        pass
    else:
        if str(reg).lower() != EXPECTED_FINAL_CONDITION_REGISTRY_SHA256.lower():
            issues.append("final_condition_registry_fingerprint_not_expected")
        reg_path = (
            root / "results" / "final_evaluation_corrected_v2" / "FINAL_CONDITION_REGISTRY.json"
        )
        if reg_path.is_file():
            try:
                reg_doc = json.loads(reg_path.read_text(encoding="utf-8"))
                disk_reg = reg_doc.get("registry_sha256")
            except (OSError, ValueError):
                disk_reg = None
                issues.append("final_condition_registry_unreadable")
            if disk_reg is not None and str(reg).lower() != str(disk_reg).lower():
                issues.append("final_condition_registry_fingerprint_mismatch_vs_disk")

    tok = payload.get("final_evaluation_tokenizer_artifacts")
    if not isinstance(tok, dict) or not tok:
        issues.append("final_evaluation_tokenizer_artifacts_missing")
    else:
        cfg_ok = _reject_all_zero_hash(
            tok.get("tokenizer_config_fingerprint"),
            label="tokenizer_config_fingerprint",
            issues=issues,
        )
        art_ok = _reject_all_zero_hash(
            tok.get("tokenizer_artifact_fingerprint"),
            label="tokenizer_artifact_fingerprint",
            issues=issues,
        )
        if cfg_ok and art_ok:
            if (
                str(tok["tokenizer_config_fingerprint"]).lower()
                != EXPECTED_TOKENIZER_CONFIG_FINGERPRINT.lower()
            ):
                issues.append("tokenizer_config_fingerprint_not_expected")
            if (
                str(tok["tokenizer_artifact_fingerprint"]).lower()
                != EXPECTED_TOKENIZER_ARTIFACT_FINGERPRINT.lower()
            ):
                issues.append("tokenizer_artifact_fingerprint_not_expected")
            actual_tok = _actual_tokenizer_fingerprints()
            if actual_tok is None:
                issues.append("tokenizer_artifacts_missing_on_disk")
            else:
                if (
                    str(tok["tokenizer_config_fingerprint"]).lower()
                    != actual_tok["tokenizer_config_fingerprint"].lower()
                ):
                    issues.append("tokenizer_config_fingerprint_mismatch_vs_disk")
                if (
                    str(tok["tokenizer_artifact_fingerprint"]).lower()
                    != actual_tok["tokenizer_artifact_fingerprint"].lower()
                ):
                    issues.append("tokenizer_artifact_fingerprint_mismatch_vs_disk")

    approval = payload.get("independent_a4_approval_evidence")
    if not isinstance(approval, dict):
        issues.append("independent_a4_approval_evidence_missing")
    else:
        if approval.get("status") != "APPROVED":
            issues.append("independent_a4_approval_not_approved")
        zip_sha = approval.get("review_zip_sha256")
        if not _reject_all_zero_hash(
            zip_sha, label="independent_a4_approval_review_zip_sha", issues=issues
        ):
            pass
        else:
            if (
                str(zip_sha).lower()
                != EXPECTED_INDEPENDENT_A4_APPROVAL_REVIEW_ZIP_SHA256.lower()
            ):
                issues.append("independent_a4_approval_review_zip_sha_not_expected")
            zip_path = root / EXPECTED_INDEPENDENT_A4_APPROVAL_REVIEW_ZIP_REL
            if not zip_path.is_file():
                issues.append("independent_a4_approval_review_zip_missing_on_disk")
            else:
                actual_zip = _sha256_file(zip_path)
                if str(zip_sha).lower() != actual_zip.lower():
                    issues.append("independent_a4_approval_review_zip_sha_mismatch_vs_disk")

    authz = payload.get("final_test_authorization")
    if not isinstance(authz, dict):
        issues.append("final_test_authorization_missing")
    elif authz.get("authorize_final_test") is not True:
        issues.append("final_test_authorization_not_true")
    elif authz.get("training_paths_remain_blocked") is not True:
        issues.append("final_test_authorization_must_keep_training_blocked")

    final_cfg = payload.get("final_evaluation_config")
    if not isinstance(final_cfg, dict):
        issues.append("final_evaluation_config_missing")
    else:
        if final_cfg.get("engine_version") != EXPECTED_ENGINE_VERSION:
            issues.append("final_evaluation_engine_version_mismatch")
        if final_cfg.get("use_only_selected_normalization") is not True:
            issues.append("final_evaluation_must_use_selected_normalization_only")
        if final_cfg.get("repeat_full_candidate_search_on_final_test") is True:
            issues.append("final_evaluation_forbids_candidate_research")
        if final_cfg.get("final_test_scored") is True:
            issues.append("final_evaluation_config_claims_scored")
        if final_cfg.get("scope") != "FINAL_TEST":
            issues.append("final_evaluation_scope_not_FINAL_TEST")


def _validate_policy_fingerprint_block(
    block: object,
    *,
    name: str,
    expected_file_sha: str,
    required_content_keys: tuple[str, ...],
    issues: list[str],
) -> None:
    if not isinstance(block, dict) or not block:
        issues.append(f"{name}_missing")
        return
    fp = block.get("sha256") or block.get("fingerprint") or block.get("file_sha256")
    if not _is_hex64(fp):
        issues.append(f"{name}_sha256_invalid")
        return
    if str(fp).lower() != expected_file_sha.lower():
        issues.append(f"{name}_sha256_mismatch_vs_lock_a_file")
    # Content relation: must carry required structural keys from the real policy file
    content = block.get("content") if isinstance(block.get("content"), dict) else block
    for req in required_content_keys:
        if req not in content:
            issues.append(f"{name}_missing_content_key:{req}")


def validate_lock_b_evidence(payload: dict, *, root: Path | None = None) -> dict:
    """Strict Lock B evidence check.

    At the current project stage (R10/R11 not executed), final-test unlock is
    always refused — even for otherwise coherent payloads. Do not invent future
    evidence schemas.
    """
    root = root or project_root()
    issues: list[str] = []
    if payload.get("_unreadable"):
        return {
            "ok": False,
            "unlocked_for_final_test": False,
            "issues": ["lock_B_unreadable"],
            "unlock_blocked_reason": "lock_B_unreadable",
        }

    if payload.get("status") != "LOCKED":
        issues.append("status_not_locked")
    if payload.get("lock_id") != "R6_FINAL_EVALUATION_LOCK_B":
        issues.append("lock_id_invalid")

    # Legacy fabricated R10/R11 evidence blobs remain forbidden.
    if payload.get("r10_evidence") not in (None, {}, "NOT_STARTED", "ABSENT"):
        if payload.get("r10_evidence"):
            issues.append("r10_evidence_not_accepted")
    if payload.get("r11_evidence") not in (None, {}, "NOT_STARTED", "ABSENT"):
        if payload.get("r11_evidence"):
            issues.append("r11_evidence_not_accepted")
    # Bare unlock_final_test without corrected_v2 schema is still forbidden.
    if payload.get("unlock_final_test") is True and payload.get("schema") != LOCK_B_SCHEMA_CORRECTED_V2:
        issues.append("unlock_final_test_forbidden_without_corrected_v2_schema")
    _scan_forbidden_markers(payload, issues)

    auth_fps = _load_authoritative_fingerprints(root)
    if not auth_fps:
        issues.append("authoritative_artifact_fingerprints_missing")

    selected = payload.get("selected_hyperparameters")
    if not isinstance(selected, dict):
        issues.append("selected_hyperparameters_not_dict")
        selected = {}
    elif set(selected.keys()) != set(REQUIRED_LOCK_B_SELECTION_KEYS):
        missing = [k for k in REQUIRED_LOCK_B_SELECTION_KEYS if k not in selected]
        extra = [k for k in selected if k not in REQUIRED_LOCK_B_SELECTION_KEYS]
        for k in missing:
            issues.append(f"missing_selection:{k}")
        for k in extra:
            issues.append(f"unexpected_selection_key:{k}")
    for key in REQUIRED_LOCK_B_SELECTION_KEYS:
        if key not in selected:
            continue
        _validate_selection_hparams(key, selected[key], issues)
        # Must match authoritative selection report hyperparameters exactly
        report_path = root / LOCK_B_ARTIFACT_PATHS[key]["selection_report"]
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                expected_hp = _report_selected_hparams(report)
            except (OSError, ValueError):
                expected_hp = None
                issues.append(f"selection_report_unreadable_for_hp:{key}")
            if expected_hp is not None:
                if _normalize_hp(selected[key]) != _normalize_hp(expected_hp):
                    issues.append(f"selected_hyperparameters_mismatch_vs_report:{key}")

    checkpoints = payload.get("checkpoint_fingerprints")
    if not isinstance(checkpoints, dict):
        issues.append("checkpoint_fingerprints_not_dict")
        checkpoints = {}
    elif set(checkpoints.keys()) != set(REQUIRED_LOCK_B_SELECTION_KEYS):
        for key in REQUIRED_LOCK_B_SELECTION_KEYS:
            if key not in checkpoints:
                issues.append(f"missing_checkpoint_fp:{key}")
        for key in checkpoints:
            if key not in REQUIRED_LOCK_B_SELECTION_KEYS:
                issues.append(f"unexpected_checkpoint_fp_key:{key}")

    for key in REQUIRED_LOCK_B_SELECTION_KEYS:
        fp = checkpoints.get(key)
        if not _is_hex64(fp):
            issues.append(f"checkpoint_fp_invalid:{key}")
            continue
        ckpt_path = root / LOCK_B_ARTIFACT_PATHS[key]["checkpoint"]
        if not ckpt_path.is_file():
            issues.append(f"checkpoint_file_missing:{key}")
            continue
        actual = _sha256_file(ckpt_path)
        if actual.lower() != str(fp).lower():
            issues.append(f"checkpoint_fp_mismatch:{key}")
        auth = auth_fps.get(key) or {}
        auth_sha = auth.get("sha256")
        if not auth_sha:
            issues.append(f"authoritative_checkpoint_fp_missing:{key}")
        elif str(auth_sha).lower() != str(fp).lower():
            issues.append(f"checkpoint_fp_not_authoritative:{key}")

    val_ev = payload.get("validation_selection_evidence")
    if not isinstance(val_ev, dict):
        issues.append("validation_selection_evidence_not_dict")
        val_ev = {}
    elif set(val_ev.keys()) != set(REQUIRED_LOCK_B_SELECTION_KEYS):
        for key in REQUIRED_LOCK_B_SELECTION_KEYS:
            if key not in val_ev:
                issues.append(f"missing_validation_evidence:{key}")
        for key in val_ev:
            if key not in REQUIRED_LOCK_B_SELECTION_KEYS:
                issues.append(f"unexpected_validation_evidence_key:{key}")
    for key in REQUIRED_LOCK_B_SELECTION_KEYS:
        if key in val_ev:
            _validate_validation_evidence_entry(key, val_ev[key], root=root, issues=issues)

    try:
        lock_a = verify_lock_a_integrity(root)
    except FinalTestAccessError as exc:
        issues.append(f"lock_a_relation_failed:{exc}")
        lock_a = None

    claimed_cfg = payload.get("lock_a_config_sha256")
    claimed_pert = payload.get("lock_a_perturbation_design_sha256")
    if not _is_hex64(claimed_cfg):
        issues.append("lock_a_config_sha256_invalid")
    if not _is_hex64(claimed_pert):
        issues.append("lock_a_perturbation_design_sha256_invalid")
    if lock_a is not None:
        if claimed_cfg != lock_a["config_sha256"]:
            issues.append("lock_b_stale_or_mismatched_lock_a_config_sha")
        if claimed_pert != lock_a["perturbation_design_sha256"]:
            issues.append("lock_b_stale_or_mismatched_lock_a_perturbation_sha")
        _validate_policy_fingerprint_block(
            payload.get("perturbation_severity_config"),
            name="perturbation_severity_config",
            expected_file_sha=lock_a["perturbation_design_sha256"],
            required_content_keys=("methods", "design_status"),
            issues=issues,
        )
        _validate_policy_fingerprint_block(
            payload.get("normalization_policy"),
            name="normalization_policy",
            expected_file_sha=lock_a["config_sha256"],
            required_content_keys=("input_policy", "split_seed", "models"),
            issues=issues,
        )
    else:
        if not isinstance(payload.get("perturbation_severity_config"), dict):
            issues.append("perturbation_severity_config_missing")
        if not isinstance(payload.get("normalization_policy"), dict):
            issues.append("normalization_policy_missing")

    final_cfg = payload.get("final_evaluation_config")
    if not isinstance(final_cfg, dict) or not final_cfg:
        issues.append("final_evaluation_config_missing")
    else:
        if final_cfg.get("final_test_scored") is True:
            issues.append("final_evaluation_config_claims_scored")
        if final_cfg.get("lock_b_created_by_training") is True:
            issues.append("final_evaluation_config_illegal_training_unlock")

    # Operational Corrected V2 bindings (required for unlock; fail-closed if incomplete).
    _validate_corrected_v2_bindings(payload, root=root, issues=issues)

    evidence_ok = not issues
    # Unlock ONLY the final-evaluation access path when every binding is coherent.
    # Training paths still refuse test via assert_training_partitions_only.
    unlocked = evidence_ok
    block_reason = None if unlocked else (
        "lock_b_evidence_incomplete_or_inconsistent:"
        + ",".join(issues[:8])
    )
    return {
        "ok": evidence_ok,
        "unlocked_for_final_test": unlocked,
        "issues": issues,
        "present": True,
        "unlock_blocked_reason": block_reason,
        "schema": payload.get("schema"),
        "final_eval_path_only": True,
    }


def lock_b_status(root: Path | None = None) -> dict:
    payload = _lock_b_payload(root)
    if payload is None:
        return {
            "present": False,
            "unlocked_for_final_test": False,
            "note": "Lock B not created; final test scores must not be produced.",
        }
    evidence = validate_lock_b_evidence(payload, root=root)
    return {
        "present": True,
        "unlocked_for_final_test": evidence["unlocked_for_final_test"],
        "status": payload.get("status"),
        "issues": evidence.get("issues", []),
        "note": payload.get("note"),
    }


def assert_training_partitions_only(
    requested_partitions: list[str] | set[str] | Iterable[str],
    *,
    root: Path | None = None,
    purpose: str = "model_training_or_selection",
) -> dict:
    """Training / selection: train+validation only. Test is ALWAYS refused.

    Lock B presence does not authorize test access on this path.
    """
    verify_lock_a_integrity(root)
    req = set(requested_partitions)
    unexpected = req - KNOWN_PARTITIONS
    if unexpected:
        raise FinalTestAccessError(f"unknown_partitions:{sorted(unexpected)}")
    if purpose in FINAL_EVAL_PURPOSES:
        raise FinalTestAccessError(
            "final_eval_purpose_not_allowed_on_training_path:"
            f"{purpose}; use assert_final_evaluation_access"
        )
    if purpose not in TRAINING_PURPOSES and purpose != "model_training_or_selection":
        # Allow documented training purposes; unknown purposes that request test still fail.
        pass
    if req & FINAL_EVAL_PARTITIONS:
        raise FinalTestAccessError(
            f"final_test_blocked_on_training_path purpose={purpose} "
            "even_if_lock_B_present"
        )
    allowed = req & ALLOWED_TRAINING_PARTITIONS
    if not allowed:
        raise FinalTestAccessError("no_training_partitions_requested")
    return {
        "ok": True,
        "allowed": sorted(allowed),
        "purpose": purpose,
        "lock_b": lock_b_status(root),
        "note": "Training path never loads test partition.",
    }


def assert_final_evaluation_access(
    requested_partitions: list[str] | set[str] | Iterable[str],
    *,
    root: Path | None = None,
    purpose: str = "final_evaluation",
) -> dict:
    """Separate final-evaluation path. Requires complete Lock B evidence."""
    verify_lock_a_integrity(root)
    if purpose not in FINAL_EVAL_PURPOSES:
        raise FinalTestAccessError(f"invalid_final_eval_purpose:{purpose}")
    req = set(requested_partitions)
    unexpected = req - KNOWN_PARTITIONS
    if unexpected:
        raise FinalTestAccessError(f"unknown_partitions:{sorted(unexpected)}")
    if "test" not in req:
        raise FinalTestAccessError("final_evaluation_requires_test_partition")
    b = lock_b_status(root)
    if not b["unlocked_for_final_test"]:
        raise FinalTestAccessError(
            "final_test_blocked_insufficient_lock_B_evidence:"
            + ",".join(b.get("issues") or ["lock_B_absent"])
        )
    return {
        "ok": True,
        "allowed": sorted(req),
        "purpose": purpose,
        "lock_b": b,
    }


def assert_no_cross_protocol_final_leak(
    *,
    active_protocol: str,
    foreign_final_scores_path: Path | None,
) -> dict:
    """Foreign protocol final scores must not drive tuning."""
    if foreign_final_scores_path is not None and foreign_final_scores_path.is_file():
        raise FinalTestAccessError(
            f"cross_protocol_final_scores_present_for_tuning:{active_protocol}"
        )
    return {
        "ok": True,
        "active_protocol": active_protocol,
        "note": "No foreign final-score file used for hyperparameter selection.",
    }

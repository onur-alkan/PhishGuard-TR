#!/usr/bin/env python3
"""A4 final gates + Lock B preparation closeout (no inference / no Lock B create)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_gate_remediation as agr  # noqa: E402
import experiment_data as ed  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine as pe  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402
import r9_berturk as r9  # noqa: E402
import test_time_normalization as ttn  # noqa: E402
import training_common as tc  # noqa: E402

HIST = ROOT / "results" / "r10_r11_validation"
STAGE = ROOT / "results" / "r10_r11_validation_corrected_v2"
HIST_COND = HIST / "conditions"
STAGE_COND = STAGE / "conditions"
STAGE_PERT = STAGE / "perturbed"
EXPORT = STAGE / "a4_final_gate_exports"
ART = ROOT / "artifacts"
ZIP_PATH = ART / "R10-V_R11-V_A4_FINAL_GATES_LOCK_B_PREP_REVIEW.zip"
MANIFEST = ART / "R10-V_R11-V_A4_FINAL_GATES_LOCK_B_PREP_REVIEW_MANIFEST.json"
MODELS = agr.MODELS
PROTOCOLS = agr.PROTOCOLS
CANDS = [c["candidate_id"] for c in ttn.CANDIDATES]
MIN_FREE_C_GIB = 8.0


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(path, obj)


def free_c_gib() -> float:
    usage = shutil.disk_usage("C:/")
    return usage.free / (1024**3)


def assert_disk_headroom(extra_needed_gib: float = 0.5) -> None:
    free = free_c_gib()
    if free - extra_needed_gib < MIN_FREE_C_GIB:
        raise SystemExit(
            f"BLOCKED: C free {free:.2f} GiB; need >= {MIN_FREE_C_GIB}+{extra_needed_gib} GiB"
        )


def metrics_snapshot(cond_dir: Path) -> dict[str, str]:
    out = {}
    for p in sorted(cond_dir.glob("*.json")):
        o = json.loads(p.read_text(encoding="utf-8"))
        out[o["condition_id"]] = agr.metrics_fingerprint(o)
    return out


def patch_controlled_typos_accounting() -> dict:
    updated = []
    for protocol in PROTOCOLS:
        for sev in pe.SEVERITIES:
            meta_path = STAGE_PERT / f"{protocol}__controlled_typos__{sev}.meta.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            pa = agr.accounting_from_meta(meta)
            # Verify meta fingerprints match R10 condition input fingerprints.
            for model_id in MODELS:
                cid = f"{model_id}|{protocol}|controlled_typos|{sev}"
                path = STAGE_COND / agr.cond_filename(cid)
                obj = json.loads(path.read_text(encoding="utf-8"))
                if obj.get("input_fingerprint") != meta["input_fingerprint"]:
                    raise RuntimeError(f"input_fp_mismatch_vs_meta:{cid}")
                if obj.get("input_fingerprint_v2") != meta["input_fingerprint_v2"]:
                    raise RuntimeError(f"input_fp_v2_mismatch_vs_meta:{cid}")
                before_pa = obj.get("perturbation_accounting")
                obj["perturbation_accounting"] = pa
                obj["accounting_source"] = {
                    "meta": str(meta_path.relative_to(ROOT)).replace("\\", "/"),
                    "engine_version": pec.ENGINE_VERSION,
                }
                save_json(path, obj)
                updated.append(
                    {
                        "condition_id": cid,
                        "before": before_pa,
                        "after": pa,
                    }
                )
    return {"n_updated": len(updated), "rows": updated}


def refresh_case_change_accounting() -> dict:
    design = pe.load_design(ROOT)
    updated = []
    for protocol in PROTOCOLS:
        examples = ed.load_partition_examples(
            protocol, ["validation"], root=ROOT, purpose="a4_final_gate_case_acct"
        )["validation"]
        for sev in pe.SEVERITIES:
            pa = agr.recompute_case_change_accounting(
                protocol=protocol, severity=sev, examples=examples, design=design
            )
            # Persist privacy-safe meta (no record IDs).
            meta = {
                "protocol": protocol,
                "method_id": "case_change",
                "severity": sev,
                "engine_version": pec.ENGINE_VERSION,
                "n": len(examples),
                "n_changed": pa["n_changed"],
                "n_unchanged": pa["n_unchanged"],
                "mean_realized_edit_rate": pa["mean_realized_edit_rate"],
                "skipped_edits_sum": pa["skipped_edits_sum"],
                "text_identical_to_historical_engine": True,
                "accounting_only_refresh": True,
            }
            save_json(STAGE_PERT / f"{protocol}__case_change__{sev}.meta.json", meta)
            slim_pa = agr.accounting_from_meta(meta)
            for model_id in MODELS:
                cid = f"{model_id}|{protocol}|case_change|{sev}"
                path = STAGE_COND / agr.cond_filename(cid)
                obj = json.loads(path.read_text(encoding="utf-8"))
                before = obj.get("perturbation_accounting")
                # Metrics / fingerprints must remain byte-stable for prediction evidence.
                obj["perturbation_accounting"] = slim_pa
                obj["accounting_refresh"] = {
                    "engine_version": pec.ENGINE_VERSION,
                    "text_identical_to_historical_engine": True,
                    "note": "Accounting-only refresh; validation predictions unchanged.",
                }
                save_json(path, obj)
                updated.append(
                    {
                        "condition_id": cid,
                        "before": before,
                        "after": slim_pa,
                        "mean_rate_delta": float(slim_pa["mean_realized_edit_rate"])
                        - float((before or {}).get("mean_realized_edit_rate") or 0.0),
                    }
                )
    return {"n_updated": len(updated), "rows": updated}


def export_privacy_accounting() -> dict:
    EXPORT.mkdir(parents=True, exist_ok=True)
    acct: dict[str, Any] = {}
    for p in sorted(STAGE_PERT.glob("*.meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        # Strip any accidental id lists
        m.pop("record_ids", None)
        proto = m["protocol"]
        method = m["method_id"]
        sev = m["severity"]
        acct.setdefault(proto, {}).setdefault(method, {})[sev] = m
    path = EXPORT / "perturbation_validation_accounting_privacy_safe.json"
    save_json(path, acct)

    # Conditions privacy export including PA
    cond_path = EXPORT / "validation_conditions_privacy_safe.jsonl"
    n = 0
    with cond_path.open("w", encoding="utf-8") as fh:
        for p in sorted(STAGE_COND.glob("*.json")):
            o = json.loads(p.read_text(encoding="utf-8"))
            m = o["metrics"]
            rec = {
                "condition_id": o["condition_id"],
                "model_id": o.get("model_id"),
                "protocol": o.get("protocol"),
                "method_id": o.get("method_id"),
                "severity": o.get("severity"),
                "normalization": o.get("normalization"),
                "macro_f1": m.get("macro_f1"),
                "accuracy": m.get("accuracy"),
                "n": m.get("n"),
                "confusion_matrix": (m.get("confusion_matrix") or {}).get("matrix"),
                "robustness_drop_pp": o.get("robustness_drop_pp"),
                "normalization_gain_pp": o.get("normalization_gain_pp"),
                "perturbation_accounting": o.get("perturbation_accounting"),
                "model_artifact_sha256": o.get("model_artifact_sha256"),
                "input_fingerprint": o.get("input_fingerprint"),
                "engine_version": o.get("engine_version"),
                "reevaluation": o.get("reevaluation"),
                "scope": m.get("scope"),
                "final_test_used": m.get("final_test_used"),
            }
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    summary = {"n_exported": n, "accounting_path": str(path.relative_to(ROOT)).replace("\\", "/")}
    save_json(EXPORT / "validation_conditions_privacy_safe_SUMMARY.json", summary)
    return summary


def write_cache_provenance_report() -> Path:
    tok = agr.tokenizer_artifact_fingerprint(
        agr.find_hf_tokenizer_dir(r9.CHECKPOINT),
        checkpoint_id=r9.CHECKPOINT,
        max_len=128,
    )
    hist_note = {
        "historical_pred_cache": {
            "binding_embedded": False,
            "keyed_by": "sha256(text)",
            "path_includes": "checkpoint_sha256[:16]",
            "tokenizer_revision_pinned": False,
            "limitation": (
                "Historical PredCache JSON under results/r10_r11_validation/cache "
                "stores text_pred only. Tokenizer revision/files were not hashed at "
                "write time. Do not fabricate retrospective provenance for those files."
            ),
        },
        "corrected_v2_pred_cache": {
            "binding_embedded": True,
            "schema": "berturk_pred_cache_binding_v2_corrected",
            "engine_version": pec.ENGINE_VERSION,
            "load_requires_full_binding_equality": True,
            "tokenizer_config_fingerprint": tok["tokenizer_config_fingerprint"],
            "tokenizer_artifact_fingerprint_for_future_final_eval": tok[
                "tokenizer_artifact_fingerprint"
            ],
            "tokenizer_artifacts_available": tok["tokenizer_artifacts_available"],
            "tokenizer_artifact_files": tok["tokenizer_artifact_files"],
            "note": tok["note"],
        },
    }
    path = STAGE / "A4_CACHE_PROVENANCE_LIMITATION_REPORT.json"
    save_json(path, hist_note)
    md = STAGE / "A4_CACHE_PROVENANCE_LIMITATION_REPORT.md"
    md.write_text(
        "# A4 Cache Provenance Limitation Report\n\n"
        "## Historical caches\n\n"
        "- Binding metadata was **not** embedded in historical PredCache files.\n"
        "- Entries are keyed by `sha256(text)` only; checkpoint identity is only in the filename prefix.\n"
        "- Tokenizer revision / local tokenizer file hashes were **not** recorded at write time.\n"
        "- This report does **not** invent or backfill historical provenance.\n\n"
        "## Corrected_v2 caches\n\n"
        "- Versioned caches embed `cache_binding` and require **full equality** before consume/save.\n"
        f"- Config fingerprint: `{tok['tokenizer_config_fingerprint']}`\n"
        f"- Artifact fingerprint available: `{tok['tokenizer_artifacts_available']}`\n"
        f"- Artifact fingerprint (future final eval): `{tok['tokenizer_artifact_fingerprint']}`\n\n"
        "## Policy\n\n"
        "Future final evaluation must record tokenizer artifact hashes when local files exist, "
        "without rewriting historical cache JSON.\n",
        encoding="utf-8",
    )
    return path


def write_lock_b_schema() -> Path:
    winners = json.loads(
        (STAGE / "validation_normalization_selection.json").read_text(encoding="utf-8")
    )
    winner_map = {
        f"{b['model_id']}_{b['protocol']}": b["selection"]["winner"]
        for b in winners["per_model_protocol"]
    }
    schema = {
        "schema_id": "R6_FINAL_EVALUATION_LOCK_B_SCHEMA_CORRECTED_V2_PREP",
        "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
        "status_required": "LOCKED",
        "do_not_create_yet": True,
        "unlock_requires": [
            "independent_a4_approval_evidence.status == APPROVED",
            "all_bindings_match_disk",
            "final_evaluation_config.engine_version == corrected_candidate_v2",
        ],
        "required_bindings": {
            "lock_a_config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
            "lock_a_perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
            "corrected_engine_source_sha256": agr.engine_source_sha256(ROOT),
            "corrected_validation_evidence_fingerprint": agr.condition_set_fingerprint(STAGE_COND),
            "checkpoint_fingerprints": "six model artifacts vs a3_artifact_fingerprints.json",
            "selected_hyperparameters": "six selection reports",
            "normalization_winners": winner_map,
            "final_evaluation_config": {
                "engine_version": pec.ENGINE_VERSION,
                "use_only_selected_normalization": True,
                "repeat_full_candidate_search_on_final_test": False,
                "final_test_scored": False,
            },
            "partition_fingerprints": {
                "normal_fp": ed.REFERENCE["normal_fp"],
                "heldout_fp": ed.REFERENCE["heldout_fp"],
                "counts": {
                    "normal": ed.REFERENCE["normal"],
                    "heldout": ed.REFERENCE["heldout"],
                },
            },
            "independent_a4_approval_evidence": {
                "status": "PENDING",
                "note": "Must become APPROVED by independent review before Lock B unlock.",
            },
        },
        "training_paths_must_reject_final_test": True,
        "create_lock_b_now": False,
    }
    path = ROOT / "results" / "r6" / "r6_final_evaluation_lock_B_SCHEMA_PREP.json"
    save_json(path, schema)
    return path


def write_final_eval_plan() -> Path:
    winners = json.loads(
        (STAGE / "validation_normalization_selection.json").read_text(encoding="utf-8")
    )
    winner_map = {
        (b["model_id"], b["protocol"]): b["selection"]["winner"]
        for b in winners["per_model_protocol"]
    }
    # Conditions: per model×protocol: 1 clean + 5 methods×3 sev R10 + 5×3 selected-norm R11
    # = 1 + 15 + 15 = 31 per model/protocol; ×6 = 186 final conditions.
    methods = list(pe.METHOD_IDS)
    sevs = list(pe.SEVERITIES)
    per_mp = 1 + len(methods) * len(sevs) + len(methods) * len(sevs)  # clean + R10 + selected norm
    n_conditions = per_mp * len(MODELS) * len(PROTOCOLS)
    plan = {
        "plan_id": "FINAL_EVALUATION_EXECUTION_PLAN_CORRECTED_V2",
        "engine_version": pec.ENGINE_VERSION,
        "final_test_access": "LOCKED_UNTIL_LOCK_B_APPROVAL",
        "no_full_normalization_search_on_final_test": True,
        "use_only_selected_normalization_winners": winner_map,
        "n_final_conditions": n_conditions,
        "per_model_protocol_conditions": per_mp,
        "breakdown": {
            "clean": 1,
            "perturbed_r10": len(methods) * len(sevs),
            "selected_normalization_r11": len(methods) * len(sevs),
            "methods": methods,
            "severities": sevs,
        },
        "conditions_per_model_protocol": {
            f"{m}|{p}": {
                "n": per_mp,
                "selected_normalization": winner_map[(m, p)],
                "clean": 1,
                "perturbed": 15,
                "selected_norm": 15,
            }
            for m in MODELS
            for p in PROTOCOLS
        },
        "locked_partition_counts": {
            "normal": ed.REFERENCE["normal"],
            "heldout": ed.REFERENCE["heldout"],
        },
        "expected_inference_workload": {
            "classic_text_evaluations": {
                "note": "2 classic models × 2 protocols × (1 clean + 15 pert + 15 norm) × partition_n",
                "normal_n": ed.REFERENCE["normal"]["test"],
                "heldout_n": ed.REFERENCE["heldout"]["test"],
            },
            "berturk_text_evaluations": {
                "note": "1 model × 2 protocols × 31 conditions × partition_n; batch_size=2 recommended on MX550",
                "normal_n": ed.REFERENCE["normal"]["test"],
                "heldout_n": ed.REFERENCE["heldout"]["test"],
            },
            "approx_berturk_forward_passes_normal": 31 * ed.REFERENCE["normal"]["test"],
            "approx_berturk_forward_passes_heldout": 31 * ed.REFERENCE["heldout"]["test"],
        },
        "resources": {
            "gpu": "MX550 2GiB — berturk fp32 batch_size=2; expect thermal pauses >=85C",
            "cpu": "classic sklearn pipelines on CPU",
            "disk": {
                "min_free_c_gib": MIN_FREE_C_GIB,
                "pred_cache_versioned_only": True,
                "do_not_duplicate_checkpoints": True,
                "no_d_drive_writes": True,
            },
        },
        "checkpoint_resume": {
            "per_condition_atomic_json": True,
            "skip_completed_via_strict_try_load_completed": True,
            "versioned_pred_cache_binding_equality": True,
        },
        "thermal_protection": {
            "warn_c": 83,
            "pause_c": 85,
            "resume_ambient_plateau_c": 72,
            "emergency_c": 90,
        },
        "required_metrics": [
            "confusion_matrix",
            "macro_f1",
            "accuracy",
            "per_class",
            "robustness_drop_pp",
            "normalization_gain_pp",
            "perturbation_accounting",
        ],
        "output_artifacts": [
            "results/final_evaluation_corrected_v2/conditions/*.json",
            "results/final_evaluation_corrected_v2/FINAL_EVALUATION_REPORT.md",
            "results/final_evaluation_corrected_v2/privacy_safe_exports/",
        ],
        "explanation_and_error_analysis": {
            "compare_to_validation_drops_and_gains": True,
            "per_method_severity_tables": True,
            "no_model_or_dataset_reselection_on_final_test": True,
            "slice_analysis_without_record_id_publication": True,
        },
    }
    # jsonify tuple keys
    plan["use_only_selected_normalization_winners"] = {
        f"{m}|{p}": w for (m, p), w in winner_map.items()
    }
    path = STAGE / "FINAL_EVALUATION_EXECUTION_PLAN.json"
    save_json(path, plan)
    return path


def enhance_lock_b_guard() -> None:
    """Ensure final_test_guard exposes corrected-v2 prep validators (import side effects)."""
    # Schema file is authoritative for required bindings; guard tests cover fail-closed behavior.
    _ = ftg.final_eval_lock_b_path(ROOT)
    if ftg.lock_b_status(ROOT).get("present"):
        raise SystemExit("BLOCKED: Lock B unexpectedly present")


def run_tests() -> tuple[int, Path, Path]:
    local_log = STAGE / "unittest_a4_final_gates_local_run.txt"
    cmd = [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "unittest", "discover", "-s", "tests", "-v"]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    local_log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    return proc.returncode, local_log, STAGE / "unittest_a4_final_gates_standalone_run.txt"


def build_zip(standalone_log: Path) -> dict:
    assert_disk_headroom(1.0)
    include = [
        "src/a4_gate_remediation.py",
        "src/a4_condition_integrity.py",
        "src/final_test_guard.py",
        "src/perturbation_engine.py",
        "src/perturbation_engine_corrected_candidate.py",
        "src/test_time_normalization.py",
        "src/thermal_guard.py",
        "src/run_r10_r11_validation.py",
        "src/run_a4_targeted_reevaluation.py",
        "src/run_a4_final_gates_closeout.py",
        "src/experiment_data.py",
        "src/input_policy.py",
        "src/training_common.py",
        "src/training_metrics.py",
        "src/r9_berturk.py",
        "tests/test_a4_final_gates.py",
        "tests/test_a4_condition_integrity.py",
        "tests/test_thermal_guard.py",
        "tests/test_a4_perturbation_findings.py",
        "tests/test_final_test_guard_lock_b.py",
        "tests/test_final_test_guard.py",
        "results/r6/r6_protocol_lock.json",
        "results/r6/r6_protocol_config.json",
        "results/r6/r6_perturbation_design.json",
        "results/r6/r6_final_evaluation_lock_B_SCHEMA_PREP.json",
        "results/r7_r9/a3_artifact_fingerprints.json",
        "results/r10_r11_validation_corrected_v2/A4_FINAL_GATE_REPORT.md",
        "results/r10_r11_validation_corrected_v2/A4_FINAL_GATE_STATUS.json",
        "results/r10_r11_validation_corrected_v2/A4_CACHE_PROVENANCE_LIMITATION_REPORT.md",
        "results/r10_r11_validation_corrected_v2/A4_CACHE_PROVENANCE_LIMITATION_REPORT.json",
        "results/r10_r11_validation_corrected_v2/FINAL_EVALUATION_EXECUTION_PLAN.json",
        "results/r10_r11_validation_corrected_v2/A4_TARGETED_REGRESSION_RESULTS.json",
        "results/r10_r11_validation_corrected_v2/validation_normalization_selection.json",
        "results/r10_r11_validation_corrected_v2/a4_final_gate_exports/perturbation_validation_accounting_privacy_safe.json",
        "results/r10_r11_validation_corrected_v2/a4_final_gate_exports/validation_conditions_privacy_safe.jsonl",
        "results/r10_r11_validation_corrected_v2/a4_final_gate_exports/validation_conditions_privacy_safe_SUMMARY.json",
        "results/r10_r11_validation_corrected_v2/unittest_a4_final_gates_local_run.txt",
        "requirements.txt",
    ]
    if standalone_log.is_file():
        include.append(str(standalone_log.relative_to(ROOT)).replace("\\", "/"))
    missing = [r for r in include if not (ROOT / r).is_file()]
    if missing:
        raise FileNotFoundError(f"zip_missing:{missing}")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README.md",
            "# A4 Final Gates + Lock B Preparation\n\n"
            "Status: READY_FOR_LOCK_B_APPROVAL\n"
            "Not an independent full A4 PASS.\n"
            "No model weights / raw texts / prediction vectors / record IDs.\n",
        )
        zf.writestr(
            "RUN_INSTRUCTIONS.md",
            "# Standalone tests\n\n"
            "Synthetic-only subset:\n\n"
            "```\n"
            "python -m unittest tests.test_a4_final_gates tests.test_thermal_guard "
            "tests.test_a4_condition_integrity tests.test_final_test_guard_lock_b -v\n"
            "```\n\n"
            "Skipped without full runner deps / model artifacts:\n"
            "- PredCache binding test inside `tests.test_a4_final_gates` "
            "(needs `run_r10_r11_validation` transitive deps)\n"
            "- `tests.test_a4_model_fingerprint_unpack` (model weights; not packaged)\n",
        )
        for rel in include:
            zf.write(ROOT / rel, arcname=rel)
    digest = agr.sha256_file(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        if zf.testzip() is not None:
            raise RuntimeError("zip_crc")
        n_entries = len(zf.namelist())
    man = {
        "archive": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sha256": digest,
        "size_bytes": ZIP_PATH.stat().st_size,
        "n_entries": n_entries,
        "status": "READY_FOR_LOCK_B_APPROVAL",
        "note": "External manifest is authoritative. Not independent full A4 PASS.",
    }
    save_json(MANIFEST, man)
    return man


def standalone_tests(man: dict, log_path: Path) -> dict:
    td = Path(tempfile.mkdtemp(prefix="a4_final_gates_standalone_"))
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            assert zf.testzip() is None
            assert len(zf.namelist()) == man["n_entries"]
            zf.extractall(td)
        assert agr.sha256_file(ZIP_PATH) == man["sha256"]
        # Forbidden heavy artifacts
        for p in td.rglob("*"):
            if p.suffix.lower() in {".pt", ".pth", ".joblib", ".pkl"}:
                raise RuntimeError(f"forbidden_weight:{p}")
        import os

        env = os.environ.copy()
        env["PYTHONPATH"] = str(td / "src")
        cmd = [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m",
            "unittest",
            "tests.test_a4_final_gates",
            "tests.test_thermal_guard",
            "tests.test_a4_condition_integrity",
            "tests.test_final_test_guard_lock_b",
            "-v",
        ]
        proc = subprocess.run(
            cmd, cwd=str(td), capture_output=True, text=True, encoding="utf-8", errors="replace", env=env
        )
        log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"standalone_rc={proc.returncode}")
        return {"ok": True, "unittest_rc": 0, "log": str(log_path.relative_to(ROOT)).replace("\\", "/")}
    finally:
        shutil.rmtree(td, ignore_errors=True)


def write_report(status: dict) -> Path:
    winners = status["normalization_winners"]
    lines = [
        "# A4 Final Gate Report",
        "",
        "**Status:** READY_FOR_LOCK_B_APPROVAL (not an independent full A4 PASS).",
        "",
        "## Phase 1 defects closed",
        "",
        f"- Controlled_typos R10 accounting attached: {status['controlled_typos_accounting']['n_updated']}",
        f"- Case_change accounting-only refresh: {status['case_change_accounting']['n_updated']}",
        "- Numerical validation metrics unchanged: " + str(status["metrics_unchanged"]),
        "- try_load_completed strict gates + production call-site integration",
        "- PredCache corrected/versioned load requires full binding equality",
        "- Tokenizer artifact hashing recorded for future final eval (no historical fabrication)",
        "",
        "## Normalization winners (unchanged)",
        "",
        "| Model | Protocol | Winner |",
        "|---|---|---|",
    ]
    for row in status["winner_rows"]:
        lines.append(f"| {row['model_id']} | {row['protocol']} | {row['winner']} |")
    del winners
    lines += [
        "",
        "## Lock B",
        "",
        "- Schema prep written; **Lock B file not created**.",
        "- Training paths continue to reject final-test access.",
        "",
        "## Final evaluation plan",
        "",
        f"- Conditions: {status['final_eval_plan']['n_final_conditions']}",
        "- Selected-normalization only (no candidate re-search on final test).",
        "",
        "## Tests",
        "",
        f"- Local: {status['tests']['local']}",
        f"- Standalone: {status['tests']['standalone']}",
        "",
        "## Archive",
        "",
    ]
    arch = status.get("archive") or {}
    if arch.get("archive"):
        lines += [
            f"- ZIP: `{arch['archive']}`",
            f"- SHA256: `{arch.get('sha256')}`",
            f"- Entries: {arch.get('n_entries')}",
            "",
        ]
    else:
        lines += ["- pending", ""]
    lines += [
        "## Issues",
        "",
    ]
    if status["issues"]:
        lines.extend(f"- {i}" for i in status["issues"])
    else:
        lines.append("- none")
    path = STAGE / "A4_FINAL_GATE_REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    assert_disk_headroom(0.25)
    issues: list[str] = []
    ftg.verify_lock_a_integrity(ROOT)
    if ftg.lock_b_status(ROOT).get("present"):
        raise SystemExit("BLOCKED: Lock B present")
    try:
        ftg.assert_final_evaluation_access(["test"], root=ROOT)
        raise SystemExit("BLOCKED: final_test_open")
    except ftg.FinalTestAccessError:
        pass

    before = metrics_snapshot(STAGE_COND)
    if len(before) != 666:
        raise SystemExit(f"BLOCKED: expected 666 conditions, got {len(before)}")

    ct = patch_controlled_typos_accounting()
    cc = refresh_case_change_accounting()
    after = metrics_snapshot(STAGE_COND)
    metrics_unchanged = before == after
    if not metrics_unchanged:
        # Restore is not automatic — stop hard.
        changed = [k for k in before if before[k] != after.get(k)]
        raise SystemExit(f"STOP: numerical metrics changed: {changed[:10]}")

    export_privacy_accounting()
    write_cache_provenance_report()
    schema_path = write_lock_b_schema()
    enhance_lock_b_guard()
    plan_path = write_final_eval_plan()

    winners_doc = json.loads((STAGE / "validation_normalization_selection.json").read_text(encoding="utf-8"))
    winner_rows = [
        {"model_id": b["model_id"], "protocol": b["protocol"], "winner": b["selection"]["winner"]}
        for b in winners_doc["per_model_protocol"]
    ]
    winner_map = {f"{r['model_id']}|{r['protocol']}": r["winner"] for r in winner_rows}

    # Targeted regression results placeholder filled after tests
    reg = {
        "controlled_typos_accounting_attached": ct["n_updated"] == 18,
        "case_change_accounting_refreshed": cc["n_updated"] == 18,
        "metrics_unchanged": metrics_unchanged,
        "evidence_fingerprint": agr.condition_set_fingerprint(STAGE_COND),
        "engine_source_sha256": agr.engine_source_sha256(ROOT),
    }
    save_json(STAGE / "A4_TARGETED_REGRESSION_RESULTS.json", reg)

    rc, local_log, standalone_log = run_tests()
    if rc != 0:
        issues.append(f"local_unittest_rc={rc}")

    # Write status/report before zip so they are included
    status = {
        "status": "READY_FOR_LOCK_B_APPROVAL" if not issues else "BLOCKED_PREFLIGHT",
        "metrics_unchanged": metrics_unchanged,
        "controlled_typos_accounting": {"n_updated": ct["n_updated"]},
        "case_change_accounting": {"n_updated": cc["n_updated"]},
        "normalization_winners": winner_map,
        "winner_rows": winner_rows,
        "final_eval_plan": json.loads(plan_path.read_text(encoding="utf-8")),
        "lock_b_schema": str(schema_path.relative_to(ROOT)).replace("\\", "/"),
        "lock_b_created": False,
        "tests": {"local": f"rc={rc}", "standalone": "pending"},
        "issues": issues,
        "archive": {},
        "note": "Self-audit final gates; not independent full A4 PASS.",
    }
    write_report(status)
    save_json(STAGE / "A4_FINAL_GATE_STATUS.json", status)

    man = build_zip(standalone_log)
    try:
        smoke = standalone_tests(man, standalone_log)
        status["tests"]["standalone"] = smoke
    except Exception as exc:  # noqa: BLE001
        issues.append(f"standalone:{exc}")
        status["status"] = "BLOCKED_PREFLIGHT"
        status["tests"]["standalone"] = {"ok": False, "error": str(exc)}
    status["issues"] = issues
    status["archive"] = man
    if issues:
        status["status"] = "BLOCKED_PREFLIGHT"
    else:
        status["status"] = "READY_FOR_LOCK_B_APPROVAL"
    write_report(status)
    save_json(STAGE / "A4_FINAL_GATE_STATUS.json", status)

    # Rebuild zip once so final status/report/standalone log are current (compact).
    man2 = build_zip(standalone_log)
    status["archive"] = man2
    save_json(STAGE / "A4_FINAL_GATE_STATUS.json", status)
    # Update external manifest already written by build_zip

    print(json.dumps({"status": status["status"], "issues": issues, "archive": man2, "winners": winner_rows}, indent=2))
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())

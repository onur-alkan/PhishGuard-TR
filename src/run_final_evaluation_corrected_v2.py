#!/usr/bin/env python3
"""Executable final-evaluation runner (corrected_candidate_v2).

Production ``--execute`` validates Lock B, then scores the frozen 186-condition
registry on the final-test partition. ``--execute --synthetic`` runs the same
control flow on dummy predictors and synthetic texts (no real final-test access).

Does not create Lock B. Does not retrain. Does not mutate validation evidence.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_gate_remediation as agr  # noqa: E402
import experiment_data as ed  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine as pe  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402
import test_time_normalization as ttn  # noqa: E402
import thermal_guard as thg  # noqa: E402
import training_common as tc  # noqa: E402
import training_metrics as tm  # noqa: E402

OUT = ROOT / "results" / "final_evaluation_corrected_v2"
COND = OUT / "conditions"
CACHE = OUT / "cache"
STAGE_SEL = (
    ROOT
    / "results"
    / "r10_r11_validation_corrected_v2"
    / "validation_normalization_selection.json"
)
PLAN_PATH = (
    ROOT
    / "results"
    / "r10_r11_validation_corrected_v2"
    / "FINAL_EVALUATION_EXECUTION_PLAN.json"
)
MODELS = ("word_tfidf_logreg", "char_tfidf_linearsvc", "berturk")
PROTOCOLS = ("normal", "heldout")
MIN_FREE_C_GIB = 8.0
# 6311 test rows × 31 text-condition transforms (clean + 15 pert + 15 norm) before dedup.
BERTURK_TEXT_CONDITION_EVALS_UPPER = 195_641


PredictFn = Callable[[list[str], list[int]], tuple[list[int], float]]


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(path, obj)


def sha256_file(path: Path) -> str:
    return agr.sha256_file(path)


def load_winners() -> dict[tuple[str, str], str]:
    doc = json.loads(STAGE_SEL.read_text(encoding="utf-8"))
    return {
        (b["model_id"], b["protocol"]): b["selection"]["winner"]
        for b in doc["per_model_protocol"]
    }


def build_condition_registry() -> dict:
    winners = load_winners()
    rows: list[dict] = []
    for model_id in MODELS:
        for protocol in PROTOCOLS:
            winner = winners[(model_id, protocol)]
            rows.append(
                {
                    "condition_id": f"{model_id}|{protocol}|clean",
                    "kind": "clean",
                    "model_id": model_id,
                    "protocol": protocol,
                    "method_id": None,
                    "severity": None,
                    "normalization": None,
                }
            )
            for method in pe.METHOD_IDS:
                for sev in pe.SEVERITIES:
                    cid = f"{model_id}|{protocol}|{method}|{sev}"
                    rows.append(
                        {
                            "condition_id": cid,
                            "kind": "perturbed",
                            "model_id": model_id,
                            "protocol": protocol,
                            "method_id": method,
                            "severity": sev,
                            "normalization": None,
                        }
                    )
                    ncid = f"{cid}|norm:{winner}"
                    rows.append(
                        {
                            "condition_id": ncid,
                            "kind": "selected_normalization",
                            "model_id": model_id,
                            "protocol": protocol,
                            "method_id": method,
                            "severity": sev,
                            "normalization": winner,
                            "reuses_perturbed_predictions": winner == "identity",
                            "reused_from": cid if winner == "identity" else None,
                        }
                    )
    assert len(rows) == 186, len(rows)
    n_clean = sum(1 for r in rows if r["kind"] == "clean")
    n_pert = sum(1 for r in rows if r["kind"] == "perturbed")
    n_norm = sum(1 for r in rows if r["kind"] == "selected_normalization")
    assert (n_clean, n_pert, n_norm) == (6, 90, 90)
    blob = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return {
        "n_conditions": 186,
        "n_clean": 6,
        "n_perturbed": 90,
        "n_selected_normalization": 90,
        "engine_version": pec.ENGINE_VERSION,
        "scope": "FINAL_TEST",
        "winners": {f"{m}|{p}": w for (m, p), w in winners.items()},
        "registry_sha256": hashlib.sha256(blob.encode()).hexdigest(),
        "conditions": rows,
    }


def disk_budget() -> dict:
    """Conservative peak additional disk usage for final evaluation on C:."""
    cond_bytes = 186 * 16 * 1024
    # BERTurk: upper-bound text-condition evaluations before deduplication.
    # ~120 B/entry JSON + index overhead; two protocol cache files.
    cache_bytes = BERTURK_TEXT_CONDITION_EVALS_UPPER * 120 + 2 * 16 * 1024 * 1024
    temps = 128 * 1024 * 1024  # atomic temp copies of large caches/checkpoints
    reports = 48 * 1024 * 1024  # reports, figures, privacy-safe error analysis
    archives = 32 * 1024 * 1024
    peak = cond_bytes + cache_bytes + temps + reports + archives
    free = shutil.disk_usage("C:/").free
    headroom = free - peak
    return {
        "min_free_c_gib": MIN_FREE_C_GIB,
        "current_free_c_bytes": free,
        "current_free_c_gib": free / (1024**3),
        "peak_additional_bytes": peak,
        "peak_additional_gib": peak / (1024**3),
        "components_bytes": {
            "condition_records": cond_bytes,
            "pred_caches": cache_bytes,
            "atomic_temps": temps,
            "reports_figures_error_analysis": reports,
            "temporary_archives": archives,
        },
        "berturk_text_condition_evals_upper": BERTURK_TEXT_CONDITION_EVALS_UPPER,
        "remaining_after_peak_gib": headroom / (1024**3),
        "sufficient_vs_8gib_floor": (free - peak) / (1024**3) >= MIN_FREE_C_GIB,
        "additional_gib_needed_if_short": max(
            0.0, MIN_FREE_C_GIB - (free - peak) / (1024**3)
        ),
        "no_d_drive_writes": True,
        "no_checkpoint_duplication": True,
    }


def make_final_cache_binding(
    *,
    checkpoint_sha256: str,
    protocol: str,
    tokenizer_config_fingerprint: str,
    tokenizer_artifact_fingerprint: str,
    final_evaluation_config_fingerprint: str,
    device: str,
    batch_size: int,
    fp16: bool,
) -> dict:
    return {
        "schema": base.FINAL_PRED_CACHE_BINDING_SCHEMA,
        "scope": "FINAL_TEST",
        "checkpoint_sha256": checkpoint_sha256,
        "protocol": protocol,
        "tokenizer_config_fingerprint": tokenizer_config_fingerprint,
        "tokenizer_artifact_fingerprint": tokenizer_artifact_fingerprint,
        "final_evaluation_config_fingerprint": final_evaluation_config_fingerprint,
        "engine_version": pec.ENGINE_VERSION,
        "max_seq_length": 128,
        "padding": "max_length",
        "truncation": True,
        "fp16": fp16,
        "batch_size": batch_size,
        "device": device,
        "tokenizer_revision_pinned": False,
    }


def final_metrics_bundle(
    y_true: list[int], y_pred: list[int], *, inference_seconds: float
) -> dict:
    m = tm.compute_classification_metrics(y_true, y_pred, scope="FINAL_TEST")
    m["inference_seconds"] = inference_seconds
    m["final_test_used"] = True
    return m


def class_support(labels: list[int]) -> tuple[int, int]:
    legit = sum(1 for y in labels if y == 0)
    phish = sum(1 for y in labels if y == 1)
    return (legit, phish)


def cond_path(out_dir: Path, cid: str) -> Path:
    return out_dir / "conditions" / agr.cond_filename(cid)


def perturb_texts(
    texts: list[str],
    ids: list[int],
    *,
    protocol: str,
    method_id: str,
    severity: str,
    design: dict,
) -> tuple[list[str], dict[str, Any]]:
    out: list[str] = []
    skipped_sum = 0
    n_changed = 0
    rates: list[float] = []
    for text, rid in zip(texts, ids):
        new_text, meta = pec.perturb_record_corrected(
            text=text,
            record_id=int(rid),
            protocol=protocol,
            method_id=method_id,
            severity=severity,
            design=design,
        )
        out.append(new_text)
        skipped_sum += int(meta.get("skipped_edits") or 0)
        rates.append(float(meta.get("realized_edit_rate") or 0.0))
        if new_text != text:
            n_changed += 1
    n_unchanged = len(texts) - n_changed
    accounting = {
        "n_changed": n_changed,
        "n_unchanged": n_unchanged,
        # Mean of per-record realized_edit_rate from corrected_candidate_v2 (not changed/n).
        "mean_realized_edit_rate": (sum(rates) / len(rates)) if rates else 0.0,
        "skipped_edits_sum": skipped_sum,
        "changed_record_fraction": (n_changed / len(texts)) if texts else 0.0,
    }
    return out, accounting


def ordered_model_protocol_keys() -> list[tuple[str, str]]:
    """Classical models first, then BERTurk protocols (one GPU model at a time)."""
    classic = [
        (m, p)
        for m in ("word_tfidf_logreg", "char_tfidf_linearsvc")
        for p in PROTOCOLS
    ]
    berturk = [("berturk", p) for p in PROTOCOLS]
    return classic + berturk


_FINAL_THERMAL: thg.ThermalGuard | None = None


def get_final_thermal() -> thg.ThermalGuard:
    global _FINAL_THERMAL
    if _FINAL_THERMAL is None:
        _FINAL_THERMAL = thg.ThermalGuard(
            log_fn=lambda m: print(m, flush=True) if m else None,
        )
    return _FINAL_THERMAL


def final_thermal_boundary_tick(*, where: str, force: bool = False, out_dir: Path) -> None:
    """Thermal policy with pause/logs under the final-evaluation namespace only."""
    guard = get_final_thermal()
    decision = guard.check_batch_boundary(force=force or where.startswith("condition:"))
    if decision.action in ("continue", "warn"):
        return
    result = guard.auto_handle_boundary(decision)
    if result == "continue":
        save_json(out_dir / "thermal_last_event.json", guard.snapshot())
        return
    if result == "blocked":
        save_json(
            out_dir / "thermal_blocked.json",
            {"status": "BLOCKED", "where": where, "snapshot": guard.snapshot()},
        )
        raise thg.ThermalPolicyError(f"thermal_resume_loop_blocked@{where}")
    save_json(
        out_dir / "PAUSE_STATUS.json",
        {
            "status": "PAUSED_FOR_COOLDOWN",
            "reason": decision.reason,
            "where": where,
            "temp_c": decision.celsius,
            "paused_at_utc": tc.utc_now(),
            "snapshot": guard.snapshot(),
        },
    )
    (out_dir / "PAUSE_REQUESTED.json").write_text(
        json.dumps(
            {"status": "PAUSE_REQUESTED", "reason": decision.reason, "from": "thermal_guard"},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    raise SystemExit(75)


def cuda_release_and_verify(*, label: str) -> dict:
    """Drop references externally, then sync/GC/empty cache and report free VRAM."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()
        free_b, total_b = torch.cuda.mem_get_info()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
    else:
        free_b = total_b = allocated = reserved = 0
    snap = {
        "label": label,
        "cuda_available": bool(__import__("torch").cuda.is_available()),
        "free_bytes": int(free_b),
        "total_bytes": int(total_b),
        "allocated_bytes": int(allocated),
        "reserved_bytes": int(reserved),
        "at_utc": tc.utc_now(),
    }
    return snap


def final_runtime_preflight(*, root: Path | None = None) -> dict:
    """Recompute corrected validation evidence + registry + disk floor checks."""
    root = root or ROOT
    ftg.verify_lock_a_integrity(root)
    cond_dir = root / ftg.CORRECTED_VALIDATION_CONDITIONS_REL
    if not cond_dir.is_dir():
        raise SystemExit("BLOCKED: corrected_validation_conditions_missing")
    paths = sorted(cond_dir.glob("*.json"))
    ids = []
    for p in paths:
        obj = json.loads(p.read_text(encoding="utf-8"))
        ids.append(obj["condition_id"])
    if len(ids) != 666 or len(set(ids)) != 666:
        raise SystemExit(f"BLOCKED: validation_condition_count_invalid n={len(ids)} unique={len(set(ids))}")
    fp = agr.condition_set_fingerprint(cond_dir)
    if fp != ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT:
        raise SystemExit("BLOCKED: validation_evidence_fingerprint_mismatch")

    registry = build_condition_registry()
    if registry["registry_sha256"] != ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256:
        raise SystemExit("BLOCKED: registry_content_fingerprint_mismatch")
    if registry["n_conditions"] != 186:
        raise SystemExit("BLOCKED: registry_n_conditions_mismatch")

    budget = disk_budget()
    if not budget["sufficient_vs_8gib_floor"]:
        raise SystemExit(
            f"BLOCKED: disk_insufficient need_extra_gib={budget['additional_gib_needed_if_short']:.3f}"
        )
    tc.assert_disk_headroom(root=root, upcoming_write_bytes=budget["peak_additional_bytes"])

    runtime = ftg._actual_runtime_dependency_hashes(root)
    missing = [k for k in ftg.RUNTIME_DEPENDENCY_REL_PATHS if k not in runtime]
    if missing:
        raise SystemExit(f"BLOCKED: runtime_dependency_missing:{missing}")

    # Local model fingerprint metadata (existence + authoritative map).
    auth_path = root / "results/r7_r9/a3_artifact_fingerprints.json"
    if not auth_path.is_file():
        raise SystemExit("BLOCKED: a3_artifact_fingerprints_missing")
    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    model_checks = []
    for key, meta in ftg.LOCK_B_ARTIFACT_PATHS.items():
        ckpt = root / meta["checkpoint"]
        expected = (auth.get(key) or {}).get("sha256")
        present = ckpt.is_file()
        actual = agr.sha256_file(ckpt) if present else None
        model_checks.append(
            {
                "key": key,
                "present": present,
                "sha_match": bool(present and expected and actual == expected),
            }
        )

    out = {
        "ok": True,
        "validation_n_conditions": 666,
        "validation_condition_set_fingerprint": fp,
        "registry_sha256": registry["registry_sha256"],
        "disk_budget": budget,
        "runtime_dependency_hashes": runtime,
        "model_fingerprint_preflight": model_checks,
        "thermal_namespace": str(OUT),
        "at_utc": tc.utc_now(),
    }
    save_json(OUT / "FINAL_RUNTIME_PREFLIGHT.json", out)
    return out


AcquirePredictor = Callable[[str, str], tuple[PredictFn, str]]
ReleasePredictor = Callable[[str, str], None]


def run_final_condition_loop(
    *,
    registry: dict,
    out_dir: Path,
    protocol_data: dict[str, dict[str, Any]],
    predictors: dict[tuple[str, str], PredictFn] | None = None,
    model_sha: dict[tuple[str, str], str] | None = None,
    acquire_predictor: AcquirePredictor | None = None,
    release_predictor: ReleasePredictor | None = None,
    final_cfg_fp: str,
    tokenizer_artifact_fp: str | None,
    use_pred_cache: bool,
    cache_bindings: dict[tuple[str, str], dict] | None,
    thermal: bool = False,
    design: dict | None = None,
) -> dict:
    """Core 186-condition execution used by production and synthetic paths.

    Model/protocol groups run in classical-first order. When ``acquire_predictor``
    is provided (production), only one BERTurk GPU checkpoint is live at a time.
    """
    design = design if design is not None else pe.load_design(ROOT)
    cond_dir = out_dir / "conditions"
    cache_dir = out_dir / "cache"
    cond_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    completed = 0
    resumed = 0
    identity_reused = 0
    gpu_lifecycle: list[dict] = []
    caches: dict[tuple[str, str], base.PredCache] = {}

    # Group registry rows; evaluate in classical-first sequential order.
    by_mp: dict[tuple[str, str], list[dict]] = {}
    for row in registry["conditions"]:
        by_mp.setdefault((row["model_id"], row["protocol"]), []).append(row)

    for model_id, protocol in ordered_model_protocol_keys():
        rows = by_mp[(model_id, protocol)]
        data = protocol_data[protocol]
        texts: list[str] = data["texts"]
        labels: list[int] = data["labels"]
        ids: list[int] = data["ids"]
        support = class_support(labels)

        if acquire_predictor is not None:
            predict, msha = acquire_predictor(model_id, protocol)
        else:
            assert predictors is not None and model_sha is not None
            predict = predictors[(model_id, protocol)]
            msha = model_sha[(model_id, protocol)]

        if (
            model_id == "berturk"
            and use_pred_cache
            and cache_bindings
            and (model_id, protocol) in cache_bindings
            and (model_id, protocol) not in caches
        ):
            path = cache_dir / f"berturk_{protocol}_final.json"
            caches[(model_id, protocol)] = base.PredCache(
                path,
                binding=cache_bindings[(model_id, protocol)],
                require_complete_binding=True,
                forbid_historical_namespace=True,
            )

        clean_macro: float | None = None
        pert_macros: dict[str, float] = {}
        pert_inputs: dict[str, list[str]] = {}
        pert_accounting: dict[str, dict[str, Any]] = {}

        def _predict_cached(
            eval_texts: list[str],
            eval_labels: list[int],
            *,
            _predict=predict,
            _model_id=model_id,
            _protocol=protocol,
        ) -> tuple[list[int], float]:
            if _model_id != "berturk" or not use_pred_cache:
                return _predict(eval_texts, eval_labels)
            cache = caches[(_model_id, _protocol)]
            preds, missing = cache.lookup_many(eval_texts)
            t0 = time.perf_counter()
            if missing:
                miss_texts = [eval_texts[i] for i in missing]
                miss_labels = [eval_labels[i] for i in missing]
                miss_preds, _ = _predict(miss_texts, miss_labels)
                cache.store_many(miss_texts, miss_preds)
                cache.save()
                for i, p in zip(missing, miss_preds):
                    preds[i] = p
            secs = time.perf_counter() - t0
            assert all(isinstance(p, int) for p in preds)
            return [int(p) for p in preds], secs  # type: ignore[arg-type]

        try:
          for row in rows:
            if thermal:
                final_thermal_boundary_tick(
                    where=f"condition:{row['condition_id']}", out_dir=out_dir
                )
            cid = row["condition_id"]
            path = cond_path(out_dir, cid)
            kind = row["kind"]

            if kind == "clean":
                ifp = base.text_fp(texts)
                ifp2 = base.text_fp_v2(texts)
                existing = agr.try_load_final_completed(
                    path,
                    cid,
                    expected_model_id=model_id,
                    expected_protocol=protocol,
                    expected_model_sha256=msha,
                    expected_input_fingerprint=ifp,
                    expected_input_fingerprint_v2=ifp2,
                    expected_class_support=support,
                    expected_tokenizer_artifact_fingerprint=tokenizer_artifact_fp
                    if model_id == "berturk"
                    else None,
                    expected_final_eval_config_fingerprint=final_cfg_fp,
                    identity_clean_macro_f1=0.0,  # unused for clean
                )
                if existing is not None:
                    clean_macro = float(existing["metrics"]["macro_f1"])
                    resumed += 1
                    completed += 1
                    continue
                preds, secs = _predict_cached(texts, labels)
                metrics = final_metrics_bundle(labels, preds, inference_seconds=secs)
                clean_macro = float(metrics["macro_f1"])
                payload = {
                    "condition_id": cid,
                    "model_id": model_id,
                    "protocol": protocol,
                    "method_id": None,
                    "severity": None,
                    "normalization": None,
                    "model_artifact_sha256": msha,
                    "input_fingerprint": ifp,
                    "input_fingerprint_v2": ifp2,
                    "engine_version": pec.ENGINE_VERSION,
                    "final_evaluation_config_fingerprint": final_cfg_fp,
                    "metrics": metrics,
                    "completed_at_utc": tc.utc_now(),
                }
                if model_id == "berturk" and tokenizer_artifact_fp:
                    payload["inference_settings"] = {
                        "tokenizer_artifact_fingerprint": tokenizer_artifact_fp
                    }
                save_json(path, payload)
                completed += 1
                continue

            assert clean_macro is not None
            method_id = row["method_id"]
            severity = row["severity"]
            pert_key = f"{method_id}|{severity}"

            if kind == "perturbed":
                if pert_key not in pert_inputs:
                    ptexts, pa = perturb_texts(
                        texts,
                        ids,
                        protocol=protocol,
                        method_id=method_id,
                        severity=severity,
                        design=design,
                    )
                    pert_inputs[pert_key] = ptexts
                    pert_accounting[pert_key] = pa
                ptexts = pert_inputs[pert_key]
                ifp = base.text_fp(ptexts)
                ifp2 = base.text_fp_v2(ptexts)
                existing = agr.try_load_final_completed(
                    path,
                    cid,
                    expected_model_id=model_id,
                    expected_protocol=protocol,
                    expected_model_sha256=msha,
                    expected_input_fingerprint=ifp,
                    expected_input_fingerprint_v2=ifp2,
                    expected_class_support=support,
                    expected_tokenizer_artifact_fingerprint=tokenizer_artifact_fp
                    if model_id == "berturk"
                    else None,
                    expected_final_eval_config_fingerprint=final_cfg_fp,
                    identity_clean_macro_f1=clean_macro,
                )
                if existing is not None:
                    pert_macros[pert_key] = float(existing["metrics"]["macro_f1"])
                    resumed += 1
                    completed += 1
                    continue
                preds, secs = _predict_cached(ptexts, labels)
                metrics = final_metrics_bundle(labels, preds, inference_seconds=secs)
                drop = base.robustness_drop_pp(clean_macro, metrics["macro_f1"])
                pert_macros[pert_key] = float(metrics["macro_f1"])
                payload = {
                    "condition_id": cid,
                    "model_id": model_id,
                    "protocol": protocol,
                    "method_id": method_id,
                    "severity": severity,
                    "normalization": None,
                    "model_artifact_sha256": msha,
                    "input_fingerprint": ifp,
                    "input_fingerprint_v2": ifp2,
                    "engine_version": pec.ENGINE_VERSION,
                    "final_evaluation_config_fingerprint": final_cfg_fp,
                    "robustness_drop_pp": drop,
                    "perturbation_accounting": pert_accounting[pert_key],
                    "metrics": metrics,
                    "completed_at_utc": tc.utc_now(),
                }
                if model_id == "berturk" and tokenizer_artifact_fp:
                    payload["inference_settings"] = {
                        "tokenizer_artifact_fingerprint": tokenizer_artifact_fp
                    }
                save_json(path, payload)
                completed += 1
                continue

            # selected_normalization
            winner = row["normalization"]
            if pert_key not in pert_inputs:
                ptexts, pa = perturb_texts(
                    texts,
                    ids,
                    protocol=protocol,
                    method_id=method_id,
                    severity=severity,
                    design=design,
                )
                pert_inputs[pert_key] = ptexts
                pert_accounting[pert_key] = pa
            ptexts = pert_inputs[pert_key]
            pert_macro = pert_macros.get(pert_key)
            if pert_macro is None:
                # Must have completed perturbed sibling.
                raise RuntimeError(f"missing_perturbed_macro_for_norm:{cid}")

            if row.get("reuses_perturbed_predictions"):
                # Identity reuse: copy perturbed predictions/metrics with explicit ref.
                pert_cid = row["reused_from"]
                pert_path = cond_path(out_dir, pert_cid)
                pert_obj = agr.try_load_final_completed(
                    pert_path,
                    pert_cid,
                    expected_model_id=model_id,
                    expected_protocol=protocol,
                    expected_model_sha256=msha,
                    expected_input_fingerprint=base.text_fp(ptexts),
                    expected_input_fingerprint_v2=base.text_fp_v2(ptexts),
                    expected_class_support=support,
                    expected_tokenizer_artifact_fingerprint=tokenizer_artifact_fp
                    if model_id == "berturk"
                    else None,
                    expected_final_eval_config_fingerprint=final_cfg_fp,
                    identity_clean_macro_f1=clean_macro,
                )
                if pert_obj is None:
                    raise RuntimeError(f"identity_reuse_missing_perturbed:{pert_cid}")
                ifp = pert_obj["input_fingerprint"]
                ifp2 = pert_obj["input_fingerprint_v2"]
                existing = agr.try_load_final_completed(
                    path,
                    cid,
                    expected_model_id=model_id,
                    expected_protocol=protocol,
                    expected_model_sha256=msha,
                    expected_input_fingerprint=ifp,
                    expected_input_fingerprint_v2=ifp2,
                    expected_class_support=support,
                    expected_tokenizer_artifact_fingerprint=tokenizer_artifact_fp
                    if model_id == "berturk"
                    else None,
                    expected_final_eval_config_fingerprint=final_cfg_fp,
                    identity_clean_macro_f1=clean_macro,
                    pert_macro_f1_for_gain=pert_macro,
                )
                if existing is not None:
                    resumed += 1
                    completed += 1
                    continue
                payload = {
                    "condition_id": cid,
                    "model_id": model_id,
                    "protocol": protocol,
                    "method_id": method_id,
                    "severity": severity,
                    "normalization": "identity",
                    "model_artifact_sha256": msha,
                    "input_fingerprint": ifp,
                    "input_fingerprint_v2": ifp2,
                    "engine_version": pec.ENGINE_VERSION,
                    "final_evaluation_config_fingerprint": final_cfg_fp,
                    "normalization_gain_pp": 0.0,
                    "reused_from": pert_cid,
                    "reuses_perturbed_predictions": True,
                    "metrics": pert_obj["metrics"],
                    "completed_at_utc": tc.utc_now(),
                }
                if model_id == "berturk" and tokenizer_artifact_fp:
                    payload["inference_settings"] = {
                        "tokenizer_artifact_fingerprint": tokenizer_artifact_fp
                    }
                save_json(path, payload)
                identity_reused += 1
                completed += 1
                continue

            ntexts = ttn.apply_to_texts(winner, ptexts)
            ifp = base.text_fp(ntexts)
            ifp2 = base.text_fp_v2(ntexts)
            existing = agr.try_load_final_completed(
                path,
                cid,
                expected_model_id=model_id,
                expected_protocol=protocol,
                expected_model_sha256=msha,
                expected_input_fingerprint=ifp,
                expected_input_fingerprint_v2=ifp2,
                expected_class_support=support,
                expected_tokenizer_artifact_fingerprint=tokenizer_artifact_fp
                if model_id == "berturk"
                else None,
                expected_final_eval_config_fingerprint=final_cfg_fp,
                identity_clean_macro_f1=clean_macro,
                pert_macro_f1_for_gain=pert_macro,
            )
            if existing is not None:
                resumed += 1
                completed += 1
                continue
            preds, secs = _predict_cached(ntexts, labels)
            metrics = final_metrics_bundle(labels, preds, inference_seconds=secs)
            gain = base.normalization_gain_pp(metrics["macro_f1"], pert_macro)
            payload = {
                "condition_id": cid,
                "model_id": model_id,
                "protocol": protocol,
                "method_id": method_id,
                "severity": severity,
                "normalization": winner,
                "model_artifact_sha256": msha,
                "input_fingerprint": ifp,
                "input_fingerprint_v2": ifp2,
                "engine_version": pec.ENGINE_VERSION,
                "final_evaluation_config_fingerprint": final_cfg_fp,
                "normalization_gain_pp": gain,
                "reuses_perturbed_predictions": False,
                "metrics": metrics,
                "completed_at_utc": tc.utc_now(),
            }
            if model_id == "berturk" and tokenizer_artifact_fp:
                payload["inference_settings"] = {
                    "tokenizer_artifact_fingerprint": tokenizer_artifact_fp
                }
            save_json(path, payload)
            completed += 1
        finally:
            if release_predictor is not None:
                release_predictor(model_id, protocol)
                if model_id == "berturk":
                    snap = cuda_release_and_verify(label=f"after_berturk_{protocol}")
                    gpu_lifecycle.append(snap)
                    save_json(out_dir / "gpu_lifecycle.json", {"events": gpu_lifecycle})

    evidence = {
        "status": "FINAL_EVALUATION_COMPLETE",
        "engine_version": pec.ENGINE_VERSION,
        "n_conditions": registry["n_conditions"],
        "registry_sha256": registry["registry_sha256"],
        "completed": completed,
        "resumed": resumed,
        "identity_reused": identity_reused,
        "final_evaluation_config_fingerprint": final_cfg_fp,
        "gpu_lifecycle": gpu_lifecycle,
        "thermal_namespace": str(out_dir),
        "completed_at_utc": tc.utc_now(),
    }
    save_json(out_dir / "FINAL_EVALUATION_COMPLETION_EVIDENCE.json", evidence)
    return evidence


def dry_run() -> dict:
    """Prepare dirs/registry/budget; refuse real test text access without Lock B."""
    ftg.verify_lock_a_integrity(ROOT)
    lbs = ftg.lock_b_status(ROOT)
    if lbs.get("unlocked_for_final_test"):
        raise SystemExit("BLOCKED: Lock B unexpectedly unlocked during prep dry-run")
    try:
        ftg.assert_final_evaluation_access(["test"], root=ROOT)
        raise SystemExit("BLOCKED: final_test unexpectedly open")
    except ftg.FinalTestAccessError:
        pass
    try:
        ftg.assert_training_partitions_only(["test"], root=ROOT)
        raise SystemExit("BLOCKED: training path opened test")
    except ftg.FinalTestAccessError:
        pass

    OUT.mkdir(parents=True, exist_ok=True)
    COND.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    registry = build_condition_registry()
    save_json(OUT / "FINAL_CONDITION_REGISTRY.json", registry)
    budget = disk_budget()
    save_json(OUT / "FINAL_DISK_BUDGET.json", budget)
    plan_fp = sha256_file(PLAN_PATH) if PLAN_PATH.is_file() else None

    thermal = {
        "warn_c": 83.0,
        "pause_c": 85.0,
        "emergency_c": 90.0,
        "resume_policy": "existing_thermal_guard_ambient_plateau",
    }
    runner = {
        "status": "PREPARED_DRY_RUN",
        "engine_version": pec.ENGINE_VERSION,
        "n_conditions": 186,
        "registry_sha256": registry["registry_sha256"],
        "final_evaluation_plan_fingerprint": plan_fp,
        "disk_budget": budget,
        "thermal": thermal,
        "classical_inference": "CPU sklearn pipelines",
        "berturk_inference": "GPU MX550 fp32 batch_size=2 with FinalPredCache binding",
        "resume": "try_load_final_completed with mandatory expected refs",
        "identity_reuse": "selected winner identity reuses perturbed predictions with reused_from",
        "lock_b_unlocked": bool(lbs.get("unlocked_for_final_test")),
        "final_test_texts_accessed": False,
        "scored": False,
        "executable": True,
    }
    save_json(OUT / "FINAL_RUNNER_DRY_RUN.json", runner)
    return runner


def _final_cfg_fingerprint(registry: dict) -> str:
    blob = json.dumps(
        {
            "engine_version": pec.ENGINE_VERSION,
            "registry_sha256": registry["registry_sha256"],
            "scope": "FINAL_TEST",
            "use_only_selected_normalization": True,
            "plan_sha256": ftg.EXPECTED_FINAL_EVALUATION_PLAN_SHA256,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def execute_production() -> dict:
    """Real final evaluation. Requires Lock B unlock. Accesses real final-test texts."""
    preflight = final_runtime_preflight(root=ROOT)
    access = ftg.assert_final_evaluation_access(["test"], root=ROOT, purpose="final_evaluation")

    registry = build_condition_registry()
    save_json(OUT / "FINAL_CONDITION_REGISTRY.json", registry)
    save_json(OUT / "FINAL_DISK_BUDGET.json", preflight["disk_budget"])
    final_cfg_fp = _final_cfg_fingerprint(registry)

    tok_info = ftg._actual_tokenizer_fingerprints()
    if tok_info is None:
        raise SystemExit("BLOCKED: tokenizer_artifacts_missing")
    tok_art = tok_info["tokenizer_artifact_fingerprint"]
    tok_cfg = tok_info["tokenizer_config_fingerprint"]

    protocol_data: dict[str, dict[str, Any]] = {}
    for protocol in PROTOCOLS:
        loaded = ed.load_final_partition_examples(protocol, root=ROOT)
        ex = loaded["test"]
        texts, labels = ed.texts_and_labels(ex)
        protocol_data[protocol] = {
            "texts": texts,
            "labels": labels,
            "ids": [int(e.record_id) for e in ex],
        }

    import torch

    live: dict[str, Any] = {"model": None, "tok": None, "pipe": None, "key": None}
    cache_bindings: dict[tuple[str, str], dict] = {}
    # Precompute checkpoint SHAs for BERTurk cache bindings without loading weights to GPU.
    for protocol in PROTOCOLS:
        sha = tc.sha256_file(base.berturk_paths(protocol))
        cache_bindings[("berturk", protocol)] = make_final_cache_binding(
            checkpoint_sha256=sha,
            protocol=protocol,
            tokenizer_config_fingerprint=tok_cfg,
            tokenizer_artifact_fingerprint=tok_art,
            final_evaluation_config_fingerprint=final_cfg_fp,
            device="cuda",
            batch_size=2,
            fp16=False,
        )

    def acquire(model_id: str, protocol: str) -> tuple[PredictFn, str]:
        if model_id != "berturk":
            pipe, _path, sha = base.load_classic(model_id, protocol)
            live["pipe"] = pipe
            live["key"] = (model_id, protocol)

            def _pred(texts: list[str], labels: list[int], _p=pipe) -> tuple[list[int], float]:
                return base.predict_classic(_p, texts)

            return _pred, sha

        # One BERTurk on CUDA at a time — verify free VRAM before load.
        before = cuda_release_and_verify(label=f"before_load_berturk_{protocol}")
        save_json(OUT / "gpu_lifecycle_pre_load.json", before)
        if before["cuda_available"] and before["free_bytes"] < 256 * 1024 * 1024:
            raise SystemExit(
                f"BLOCKED: insufficient_gpu_free_bytes_before_berturk_{protocol}:"
                f"{before['free_bytes']}"
            )
        device = torch.device("cuda")
        model, tok, sha = base.load_berturk(protocol, device, use_fp16=False)
        live["model"] = model
        live["tok"] = tok
        live["key"] = ("berturk", protocol)

        def _pred_b(
            texts: list[str],
            labels: list[int],
            _m=model,
            _t=tok,
            _d=device,
        ) -> tuple[list[int], float]:
            preds, secs, _ = base.predict_berturk(
                _m,
                _t,
                texts,
                labels,
                _d,
                batch_size=2,
                max_len=128,
                use_fp16=False,
                thermal=True,
            )
            return preds, secs

        return _pred_b, sha

    def release(model_id: str, protocol: str) -> None:
        live["model"] = None
        live["tok"] = None
        live["pipe"] = None
        live["key"] = None
        if model_id == "berturk":
            cuda_release_and_verify(label=f"release_berturk_{protocol}")

    # Patch validation thermal ticks inside predict_berturk to final namespace.
    _orig_tick = base.thermal_boundary_tick

    def _final_tick(*, where: str, force: bool = False) -> None:
        final_thermal_boundary_tick(where=where, force=force, out_dir=OUT)

    base.thermal_boundary_tick = _final_tick  # type: ignore[assignment]
    try:
        evidence = run_final_condition_loop(
            registry=registry,
            out_dir=OUT,
            protocol_data=protocol_data,
            acquire_predictor=acquire,
            release_predictor=release,
            final_cfg_fp=final_cfg_fp,
            tokenizer_artifact_fp=tok_art,
            use_pred_cache=True,
            cache_bindings=cache_bindings,
            thermal=True,
        )
    finally:
        base.thermal_boundary_tick = _orig_tick  # type: ignore[assignment]
        live["model"] = live["tok"] = live["pipe"] = None
        cuda_release_and_verify(label="execute_production_exit")

    evidence["lock_b"] = access
    evidence["mode"] = "production"
    evidence["preflight"] = {
        "validation_condition_set_fingerprint": preflight["validation_condition_set_fingerprint"],
        "registry_sha256": preflight["registry_sha256"],
    }
    save_json(OUT / "FINAL_EVALUATION_COMPLETION_EVIDENCE.json", evidence)
    return evidence


def _dummy_predict(texts: list[str], labels: list[int]) -> tuple[list[int], float]:
    # Deterministic dummy: phishing if text length odd.
    preds = [1 if (len(t) % 2) else 0 for t in texts]
    return preds, 0.001 * max(len(texts), 1)


def build_coherent_lock_b_payload_for_validation(
    root: Path, *, tok: dict[str, str]
) -> dict:
    """Build Lock B payload from real on-disk artifacts (never writes Lock B)."""
    auth = json.loads(
        (root / "results/r7_r9/a3_artifact_fingerprints.json").read_text(encoding="utf-8")
    )
    checkpoints = {k: auth[k]["sha256"] for k in ftg.REQUIRED_LOCK_B_SELECTION_KEYS}
    selected: dict[str, Any] = {}
    val_ev: dict[str, Any] = {}
    for key, meta in ftg.LOCK_B_ARTIFACT_PATHS.items():
        report_path = root / meta["selection_report"]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        selected[key] = report.get("selected_hyperparameters") or report.get("selected_config")
        vm = report.get("validation_metrics") or {}
        macro = (report.get("selection") or {}).get("macro_f1")
        if macro is None:
            macro = vm.get("macro_f1")
        cm = vm.get("confusion_matrix")
        matrix = cm.get("matrix") if isinstance(cm, dict) else cm
        val_ev[key] = {
            "macro_f1": macro,
            "n": vm.get("n"),
            "confusion_matrix": matrix,
            "selection_report_sha256": sha256_file(report_path),
        }
    cfg = root / "results/r6/r6_protocol_config.json"
    pert = root / "results/r6/r6_perturbation_design.json"
    cfg_o = json.loads(cfg.read_text(encoding="utf-8"))
    pert_o = json.loads(pert.read_text(encoding="utf-8"))
    return {
        "status": "LOCKED",
        "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
        "schema": ftg.LOCK_B_SCHEMA_CORRECTED_V2,
        "validation_stage_status": "COMPLETED_CORRECTED_V2",
        "selected_hyperparameters": selected,
        "checkpoint_fingerprints": checkpoints,
        "validation_selection_evidence": val_ev,
        "normalization_policy": {
            "sha256": sha256_file(cfg),
            "content": {
                "input_policy": cfg_o.get("input_policy"),
                "split_seed": cfg_o.get("split_seed"),
                "models": cfg_o.get("models"),
            },
        },
        "perturbation_severity_config": {
            "sha256": sha256_file(pert),
            "content": {
                "methods": pert_o.get("methods"),
                "design_status": pert_o.get("design_status"),
            },
        },
        "lock_a_config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
        "lock_a_perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
        "corrected_validation_evidence_fingerprint": (
            ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT
        ),
        "corrected_engine_source_sha256": agr.engine_source_sha256(root),
        "runtime_dependency_hashes": ftg._actual_runtime_dependency_hashes(root),
        "normalization_winners": dict(ftg.EXPECTED_NORMALIZATION_WINNERS),
        "partition_fingerprints": dict(ftg.EXPECTED_PARTITION_FINGERPRINTS),
        "final_evaluation_plan_fingerprint": ftg.EXPECTED_FINAL_EVALUATION_PLAN_SHA256,
        "final_condition_registry_fingerprint": (
            ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256
        ),
        "final_evaluation_tokenizer_artifacts": {
            "tokenizer_config_fingerprint": tok["tokenizer_config_fingerprint"],
            "tokenizer_artifact_fingerprint": tok["tokenizer_artifact_fingerprint"],
        },
        "independent_a4_approval_evidence": {
            "status": "APPROVED",
            "review_zip_sha256": ftg.EXPECTED_INDEPENDENT_A4_APPROVAL_REVIEW_ZIP_SHA256,
        },
        "final_test_authorization": {
            "authorize_final_test": True,
            "training_paths_remain_blocked": True,
        },
        "final_evaluation_config": {
            "engine_version": pec.ENGINE_VERSION,
            "use_only_selected_normalization": True,
            "repeat_full_candidate_search_on_final_test": False,
            "final_test_scored": False,
            "scope": "FINAL_TEST",
        },
    }


def execute_synthetic(*, out_dir: Path | None = None) -> dict:
    """Synthetic end-to-end: same control flow, dummy predictors, no real test texts."""
    OUT.mkdir(parents=True, exist_ok=True)
    preflight = final_runtime_preflight(root=ROOT)
    # Training still blocked.
    try:
        ftg.assert_training_partitions_only(["test"], root=ROOT)
        raise SystemExit("BLOCKED: training path opened test in synthetic")
    except ftg.FinalTestAccessError:
        pass

    budget = preflight["disk_budget"]
    # Refresh project registry artifact so Lock B on-disk registry compare succeeds.
    registry = build_condition_registry()
    assert registry["registry_sha256"] == ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256
    save_json(OUT / "FINAL_CONDITION_REGISTRY.json", registry)
    save_json(OUT / "FINAL_DISK_BUDGET.json", budget)

    # Validate a coherent Lock B payload in-memory (do not write production Lock B).
    tok = ftg._actual_tokenizer_fingerprints()
    if tok is None:
        raise SystemExit("BLOCKED: tokenizer_artifacts_missing_for_synthetic")
    payload = build_coherent_lock_b_payload_for_validation(ROOT, tok=tok)
    evidence_gate = ftg.validate_lock_b_evidence(payload, root=ROOT)
    if not evidence_gate["unlocked_for_final_test"]:
        raise SystemExit(
            "BLOCKED: synthetic_lock_b_payload_invalid:"
            + ",".join(evidence_gate["issues"][:12])
        )

    td = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="final_exec_synth_"))
    td.mkdir(parents=True, exist_ok=True)
    save_json(td / "FINAL_CONDITION_REGISTRY.json", registry)
    save_json(td / "FINAL_DISK_BUDGET.json", budget)
    final_cfg_fp = _final_cfg_fingerprint(registry)

    # Tiny synthetic corpora (not real final-test).
    protocol_data = {
        "normal": {
            "texts": ["Merhaba dünya", "Ödeme linki tıklayın hemen", "Banka bildirimi"],
            "labels": [0, 1, 0],
            "ids": [101, 102, 103],
        },
        "heldout": {
            "texts": ["Kampanya maili", "Hesabınız askıda tıklayın", "Fatura eki"],
            "labels": [0, 1, 0],
            "ids": [201, 202, 203],
        },
    }

    predictors: dict[tuple[str, str], PredictFn] = {}
    model_sha: dict[tuple[str, str], str] = {}
    cache_bindings: dict[tuple[str, str], dict] = {}
    for model_id in MODELS:
        for protocol in PROTOCOLS:
            sha = hashlib.sha256(f"synthetic|{model_id}|{protocol}".encode()).hexdigest()
            model_sha[(model_id, protocol)] = sha
            predictors[(model_id, protocol)] = _dummy_predict
            if model_id == "berturk":
                cache_bindings[(model_id, protocol)] = make_final_cache_binding(
                    checkpoint_sha256=sha,
                    protocol=protocol,
                    tokenizer_config_fingerprint=tok["tokenizer_config_fingerprint"],
                    tokenizer_artifact_fingerprint=tok["tokenizer_artifact_fingerprint"],
                    final_evaluation_config_fingerprint=final_cfg_fp,
                    device="cpu",
                    batch_size=2,
                    fp16=False,
                )

    # Simulate unlocked final access without writing Lock B to production path.
    with mock.patch.object(
        ftg,
        "lock_b_status",
        return_value={
            "present": True,
            "unlocked_for_final_test": True,
            "issues": [],
        },
    ):
        allowed = ftg.assert_final_evaluation_access(["test"], root=ROOT)
        assert allowed["ok"]
        # Training still blocked under the same patch.
        try:
            ftg.assert_training_partitions_only(["test"], root=ROOT)
            raise SystemExit("BLOCKED: training opened under synthetic unlock patch")
        except ftg.FinalTestAccessError:
            pass

    completion = run_final_condition_loop(
        registry=registry,
        out_dir=td,
        protocol_data=protocol_data,
        predictors=predictors,
        model_sha=model_sha,
        final_cfg_fp=final_cfg_fp,
        tokenizer_artifact_fp=tok["tokenizer_artifact_fingerprint"],
        use_pred_cache=True,
        cache_bindings=cache_bindings,
        thermal=False,
    )
    completion["mode"] = "synthetic"
    completion["out_dir"] = str(td)
    completion["lock_b_validated_in_memory"] = True
    completion["lock_b_issues"] = evidence_gate["issues"]
    completion["real_final_test_texts_accessed"] = False
    completion["disk_budget"] = budget
    save_json(td / "FINAL_EVALUATION_COMPLETION_EVIDENCE.json", completion)
    # Also mirror status under project final dir for closeout (synthetic only).
    save_json(OUT / "SYNTHETIC_EXECUTION_EVIDENCE.json", completion)
    save_json(OUT / "FINAL_DISK_BUDGET.json", budget)
    return completion


def future_commands() -> dict:
    return {
        "create_lock_b_after_approval": (
            "Write results/r6/r6_final_evaluation_lock_B.json using schema "
            f"{ftg.LOCK_B_SCHEMA_CORRECTED_V2} with APPROVED independent A4 evidence "
            "and authorize_final_test=true; do not invent hashes."
        ),
        "execute_final_evaluation": (
            "python -u src/run_final_evaluation_corrected_v2.py --execute"
        ),
        "execute_synthetic_demo": (
            "python -u src/run_final_evaluation_corrected_v2.py --execute --synthetic"
        ),
        "note": "Production --execute requires Lock B unlock; --synthetic never touches real test texts.",
    }


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--execute" in argv:
        if "--synthetic" in argv:
            result = execute_synthetic()
            print(
                json.dumps(
                    {
                        "status": "FINAL_EXECUTOR_SYNTHETIC_OK",
                        "completed": result.get("completed"),
                        "n_conditions": result.get("n_conditions"),
                        "identity_reused": result.get("identity_reused"),
                        "real_final_test_texts_accessed": False,
                        "out_dir": result.get("out_dir"),
                    },
                    indent=2,
                )
            )
            return 0
        # Production path: Lock B must unlock; otherwise fail closed with evidence reason.
        lbs = ftg.lock_b_status(ROOT)
        if not lbs.get("unlocked_for_final_test"):
            raise SystemExit(
                "BLOCKED: --execute requires Lock B unlock via assert_final_evaluation_access; "
                "issues="
                + ",".join((lbs.get("issues") or ["lock_B_absent"])[:8])
            )
        result = execute_production()
        print(json.dumps({"status": "FINAL_EVALUATION_COMPLETE", **result}, indent=2))
        return 0

    runner = dry_run()
    cmds = future_commands()
    save_json(OUT / "FUTURE_LOCK_B_AND_EXECUTION_COMMANDS.json", cmds)
    print(
        json.dumps(
            {
                "status": "FINAL_EXECUTOR_IMPLEMENTED_READY_FOR_APPROVAL",
                "n_conditions": runner["n_conditions"],
                "registry_sha256": runner["registry_sha256"],
                "disk_sufficient": runner["disk_budget"]["sufficient_vs_8gib_floor"],
                "commands": cmds,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""R12 approved post-hoc explainability and error analysis execution.

Does not mutate Lock A/B, frozen checkpoints, primary metrics, or overnight logs.
No BERTurk GPU inference; classical CPU predict only on required scope.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import time
import zipfile
from collections import defaultdict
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
import training_metrics as tm  # noqa: E402

FINAL = ROOT / "results" / "final_evaluation_corrected_v2"
R12 = ROOT / "results" / "r12_explainability"
PRIVATE = R12 / "private"
FIGS = R12 / "figures"
TABLES = R12 / "tables"
ART = ROOT / "artifacts"
ZIP_PATH = ART / "R12_EXPLAINABILITY_ERROR_ANALYSIS_REVIEW.zip"
MANIFEST_PATH = ART / "R12_EXPLAINABILITY_ERROR_ANALYSIS_REVIEW_MANIFEST.json"

MODELS = ["word_tfidf_logreg", "char_tfidf_linearsvc", "berturk"]
CLASSICAL = ["word_tfidf_logreg", "char_tfidf_linearsvc"]
PROTOCOLS = ["normal", "heldout"]
LABEL_NAME = {0: "legitimate", 1: "phishing"}

# Sampling rules FROZEN before inspecting example texts (seed=42).
SAMPLE_RULES = {
    "seed": r12c.SAMPLING_SEED,
    "per_stratum_targets": {
        "fp_clean": 2,
        "fn_clean": 2,
        "clean_correct_to_case_change_wrong": 3,
        "case_change_wrong_to_norm_correct": 3,
        "case_change_correct_to_norm_wrong": 2,
        "persistent_wrong_clean_and_case": 2,
        "model_disagreement_clean": 2,
        "heldout_education_fp_or_fn": 2,
    },
    "priority_models_for_examples": [
        ("berturk", "normal"),
        ("berturk", "heldout"),
        ("word_tfidf_logreg", "normal"),
        ("char_tfidf_linearsvc", "normal"),
    ],
    "focus_perturbation": {"method_id": "case_change", "severity": "high"},
    "note": "Indices selected from prediction vectors before privacy-safe excerpting.",
}


def disk_free_gib() -> float:
    return shutil.disk_usage("C:/").free / (1024**3)


def freeze_evidence_check() -> dict:
    val_dir = ROOT / ftg.CORRECTED_VALIDATION_CONDITIONS_REL
    val_fp = agr.condition_set_fingerprint(val_dir)
    reg = runner.build_condition_registry()
    final_cond_n = len(list((FINAL / "conditions").glob("*.json")))
    lock_a = ROOT / "results" / "r6" / "r6_protocol_lock.json"
    lock_b = ftg.final_eval_lock_b_path(ROOT)
    models = {}
    for key, meta in ftg.LOCK_B_ARTIFACT_PATHS.items():
        p = ROOT / meta["checkpoint"]
        models[key] = {
            "path": meta["checkpoint"],
            "sha256": agr.sha256_file(p),
            "exists": p.is_file(),
        }
    runtime = {k: agr.sha256_file(ROOT / rel) for k, rel in ftg.RUNTIME_DEPENDENCY_REL_PATHS.items()}
    out = {
        "final_condition_files": final_cond_n,
        "final_condition_files_expected": 186,
        "validation_condition_set_fingerprint": val_fp,
        "validation_fingerprint_expected": ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
        "validation_fingerprint_ok": val_fp
        == ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
        "registry_sha256": reg["registry_sha256"],
        "registry_sha256_expected": ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
        "registry_ok": reg["registry_sha256"] == ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
        "lock_a_sha256": agr.sha256_file(lock_a),
        "lock_b_sha256": agr.sha256_file(lock_b),
        "model_artifacts": models,
        "runtime_dependency_sha256": runtime,
        "disk_free_gib": disk_free_gib(),
        "disk_floor_ok": disk_free_gib() >= 8.0,
    }
    out["ok"] = (
        out["final_condition_files"] == 186
        and out["validation_fingerprint_ok"]
        and out["registry_ok"]
        and out["disk_floor_ok"]
        and all(v["exists"] for v in models.values())
    )
    return out


def load_partitions() -> dict[str, dict]:
    ftg.assert_final_evaluation_access(["test"], purpose="final_evaluation")
    out = {}
    for protocol in PROTOCOLS:
        loaded = ed.load_final_partition_examples(protocol)
        ex = loaded["test"]
        texts, labels = ed.texts_and_labels(ex)
        ids = [int(e.record_id) for e in ex]
        sectors = [getattr(e, "sector", None) for e in ex]
        exp = r12c.EXPECTED_SUPPORT[protocol]
        n_leg = sum(1 for y in labels if y == 0)
        n_ph = sum(1 for y in labels if y == 1)
        if len(labels) != exp["n"] or n_leg != exp["legitimate"] or n_ph != exp["phishing"]:
            raise RuntimeError(
                f"support_mismatch:{protocol}:{len(labels)},{n_leg},{n_ph}!={exp}"
            )
        out[protocol] = {
            "texts": texts,
            "labels": labels,
            "ids": ids,
            "sectors": sectors,
            "n": len(labels),
        }
    return out


def load_berturk_cache(protocol: str) -> base.PredCache:
    path = FINAL / "cache" / f"berturk_{protocol}_final.json"
    raw = r12c.load_json(path)
    binding = raw["cache_binding"]
    return base.PredCache(
        path,
        binding=binding,
        require_complete_binding=True,
        forbid_historical_namespace=True,
    )


def transform_bundle(
    protocol: str,
    data: dict,
    design: dict,
    winner: str,
) -> dict[str, list[str]]:
    method = SAMPLE_RULES["focus_perturbation"]["method_id"]
    sev = SAMPLE_RULES["focus_perturbation"]["severity"]
    clean = list(data["texts"])
    pert, _acc = runner.perturb_texts(
        clean,
        data["ids"],
        protocol=protocol,
        method_id=method,
        severity=sev,
        design=design,
    )
    if winner == "identity":
        norm = list(pert)
    else:
        norm = ttn.apply_to_texts(winner, pert)
    return {"clean": clean, "perturbed": pert, "normalized": norm}


def verify_input_fps(cid: str, texts: list[str]) -> dict:
    path = FINAL / "conditions" / r12c.cond_filename(cid)
    obj = r12c.load_json(path)
    ifp = base.text_fp(texts)
    ifp2 = base.text_fp_v2(texts)
    return {
        "condition_id": cid,
        "input_fingerprint_match": ifp == obj["input_fingerprint"],
        "input_fingerprint_v2_match": ifp2 == obj.get("input_fingerprint_v2"),
        "expected_ifp": obj["input_fingerprint"],
        "observed_ifp": ifp,
    }


def predict_classical(pipe, texts: list[str]) -> list[int]:
    pred, _ = base.predict_classic(pipe, texts)
    return pred


def predict_berturk_cache(cache: base.PredCache, texts: list[str]) -> tuple[list[int], dict]:
    preds, missing = cache.lookup_many(texts)
    info = {
        "n": len(texts),
        "cache_hits": len(texts) - len(missing),
        "cache_misses": len(missing),
        "coverage": (len(texts) - len(missing)) / len(texts) if texts else 0.0,
    }
    if missing:
        return [], info
    return [int(p) for p in preds], info  # type: ignore[arg-type]


def compare_to_accepted(cid: str, y_true: list[int], y_pred: list[int]) -> dict:
    accepted = r12c.load_json(FINAL / "conditions" / r12c.cond_filename(cid))
    recomputed = tm.compute_classification_metrics(y_true, y_pred, scope="FINAL_TEST")
    issues = r12c.metrics_close(recomputed, accepted["metrics"])
    return {
        "condition_id": cid,
        "ok": not issues,
        "issues": issues,
        "accepted_macro_f1": accepted["metrics"]["macro_f1"],
        "recomputed_macro_f1": recomputed["macro_f1"],
        "accepted_accuracy": accepted["metrics"]["accuracy"],
        "recomputed_accuracy": recomputed["accuracy"],
        "accepted_cm": accepted["metrics"]["confusion_matrix"]["matrix"],
        "recomputed_cm": recomputed["confusion_matrix"]["matrix"],
        "n": recomputed["n"],
    }


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fields: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
    else:
        fields = fieldnames
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def diverging_coef_figure(global_doc: dict, out_stem: Path) -> None:
    pos = global_doc["top_positive"]
    neg = list(reversed(global_doc["top_negative"]))
    labels = [r["feature_safe"] for r in neg] + [r["feature_safe"] for r in pos]
    vals = [r["coefficient"] for r in neg] + [r["coefficient"] for r in pos]
    colors = ["#4C78A8" if v < 0 else "#E45756" for v in vals]
    fig, ax = plt.subplots(figsize=(10, 8))
    y = np.arange(len(vals))
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Katsayı (pozitif → phishing)")
    ax.set_title(
        f"{global_doc['model_id']} / {global_doc['protocol']} — küresel katsayılar (top-{r12c.TOP_K_GLOBAL})"
    )
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def local_contrib_figure(local: r12c.LocalContributionResult, out_stem: Path) -> None:
    items = list(reversed(local.negative_features[-8:])) + local.positive_features[:8]
    labels = [x["feature_safe"] for x in items]
    vals = [x["contribution"] for x in items]
    colors = ["#4C78A8" if v < 0 else "#E45756" for v in vals]
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(vals))
    ax.barh(y, vals, color=colors)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Yerel katkı (TF-IDF × katsayı)")
    ax.set_title(f"{local.local_ref} | {local.error_or_transition}")
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def tokenizer_compare_figure(rows: list[dict], out_stem: Path) -> None:
    # rows: protocol, variant, mean_tokens_before...
    protocols = sorted({r["protocol"] for r in rows})
    variants = ["clean", "case_change_high", "case_change_high_plus_turkish_lower"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, protocol in zip(axes, protocols):
        xs = []
        means = []
        trunc = []
        for v in variants:
            hit = next(r for r in rows if r["protocol"] == protocol and r["variant"] == v)
            xs.append(v.replace("_", "\n"))
            means.append(hit["mean_tokens_before_truncation"])
            trunc.append(hit["truncation_rate"])
        x = np.arange(len(xs))
        ax.bar(x - 0.15, means, width=0.3, label="Ort. token (trunc öncesi)", color="#4C78A8")
        ax2 = ax.twinx()
        ax2.bar(x + 0.15, trunc, width=0.3, label="Trunc oranı", color="#E45756")
        ax.set_xticks(x)
        ax.set_xticklabels(xs, fontsize=7)
        ax.set_title(f"BERTurk tokenizer — {protocol}")
        ax.set_ylabel("Token sayısı")
        ax2.set_ylabel("Truncation oranı (n_texts)")
    fig.suptitle("Temiz / case_change|high / + turkish_lower")
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def transition_matrix_figure(tr: dict, title: str, out_stem: Path) -> None:
    mat = np.array(
        [
            [tr["correct_to_correct"], tr["correct_to_wrong"]],
            [tr["wrong_to_correct"], tr["wrong_to_wrong"]],
        ],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["B doğru", "B yanlış"])
    ax.set_yticklabels(["A doğru", "A yanlış"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(mat[i, j]), ha="center", va="center", color="black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    fig.savefig(out_stem.with_suffix(".pdf"))
    plt.close(fig)


def main() -> dict:
    t_start = time.perf_counter()
    R12.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    pre = freeze_evidence_check()
    r12c.save_json(R12 / "R12_FROZEN_EVIDENCE_CHECK.json", {"phase": "pre_execution", **pre})
    if not pre["ok"]:
        status = {
            "status": "R12_BLOCKED",
            "reason": "frozen_evidence_or_disk_preflight_failed",
            "preflight": pre,
        }
        r12c.save_json(R12 / "R12_EXECUTION_STATUS.json", status)
        return status

    # Freeze sampling rules to disk before example inspection.
    r12c.save_json(R12 / "R12_SAMPLING_RULES.json", SAMPLE_RULES)

    design = pe.load_design(ROOT)
    winners = runner.load_winners()
    partitions = load_partitions()

    # Transform caches per protocol (shared across models).
    transforms: dict[str, dict[str, list[str]]] = {}
    # For fingerprint checks we need model-specific winners for norm texts.
    # Clean/pert shared; norm depends on winner — build per (protocol, winner).
    norm_by_pw: dict[tuple[str, str], list[str]] = {}
    for protocol, data in partitions.items():
        method = SAMPLE_RULES["focus_perturbation"]["method_id"]
        sev = SAMPLE_RULES["focus_perturbation"]["severity"]
        pert, _ = runner.perturb_texts(
            data["texts"],
            data["ids"],
            protocol=protocol,
            method_id=method,
            severity=sev,
            design=design,
        )
        transforms[protocol] = {"clean": list(data["texts"]), "perturbed": pert}
        for w in sorted({winners[(m, protocol)] for m in MODELS}):
            if w == "identity":
                norm_by_pw[(protocol, w)] = list(pert)
            else:
                norm_by_pw[(protocol, w)] = ttn.apply_to_texts(w, pert)

    # Fingerprint verification for focus conditions.
    fp_checks: list[dict] = []
    for model_id in MODELS:
        for protocol in PROTOCOLS:
            w = winners[(model_id, protocol)]
            clean_cid = f"{model_id}|{protocol}|clean"
            pert_cid = f"{model_id}|{protocol}|case_change|high"
            norm_cid = f"{pert_cid}|norm:{w}"
            fp_checks.append(verify_input_fps(clean_cid, transforms[protocol]["clean"]))
            fp_checks.append(verify_input_fps(pert_cid, transforms[protocol]["perturbed"]))
            fp_checks.append(verify_input_fps(norm_cid, norm_by_pw[(protocol, w)]))
    if not all(x["input_fingerprint_match"] and x["input_fingerprint_v2_match"] for x in fp_checks):
        status = {
            "status": "R12_BLOCKED",
            "reason": "input_fingerprint_mismatch",
            "fp_checks": fp_checks,
        }
        r12c.save_json(R12 / "R12_EXECUTION_STATUS.json", status)
        return status

    # ---- R12.1 Classical global ----
    global_rows: list[dict] = []
    global_docs: list[dict] = []
    pipes: dict[tuple[str, str], Any] = {}
    for model_id in CLASSICAL:
        for protocol in PROTOCOLS:
            pipe, path, sha = base.load_classic(model_id, protocol)
            pipes[(model_id, protocol)] = pipe
            doc = r12c.extract_global_coefficients(pipe, model_id=model_id, protocol=protocol)
            doc["model_artifact_sha256"] = sha
            doc["checkpoint"] = str(path.relative_to(ROOT)).replace("\\", "/")
            global_docs.append(doc)
            diverging_coef_figure(doc, FIGS / f"global_coef_{model_id}_{protocol}")
            for side in ("top_positive", "top_negative"):
                for r in doc[side]:
                    global_rows.append(
                        {
                            "model_id": model_id,
                            "protocol": protocol,
                            "side": side,
                            "rank": r["rank"],
                            "feature_safe": r["feature_safe"],
                            "feature_sensitive_flag": r["feature_sensitive_flag"],
                            "coefficient": r["coefficient"],
                            "intercept": doc["intercept"],
                            "n_features": doc["n_features"],
                            "positive_score_direction": doc["positive_score_direction"],
                        }
                    )
    write_csv(R12 / "R12_GLOBAL_FEATURES.csv", global_rows)
    r12c.save_json(TABLES / "R12_GLOBAL_FEATURES.json", global_docs)

    # ---- Predictions for clean / case_change high / norm ----
    pred_store: dict[str, list[int]] = {}  # condition_id -> preds
    metric_checks: list[dict] = []
    coverage: list[dict] = []
    caches = {p: load_berturk_cache(p) for p in PROTOCOLS}
    for p, c in caches.items():
        expected = 74440 if p == "normal" else 96283
        coverage.append(
            {
                "protocol": p,
                "cache_entries": len(c.text_pred),
                "expected_entries": expected,
                "match": len(c.text_pred) == expected,
            }
        )

    for model_id in MODELS:
        for protocol in PROTOCOLS:
            w = winners[(model_id, protocol)]
            y = partitions[protocol]["labels"]
            bundles = {
                f"{model_id}|{protocol}|clean": transforms[protocol]["clean"],
                f"{model_id}|{protocol}|case_change|high": transforms[protocol]["perturbed"],
                f"{model_id}|{protocol}|case_change|high|norm:{w}": norm_by_pw[(protocol, w)],
            }
            for cid, texts in bundles.items():
                if model_id in CLASSICAL:
                    preds = predict_classical(pipes[(model_id, protocol)], texts)
                    cov = {"model_id": model_id, "protocol": protocol, "condition_id": cid, "source": "cpu_predict", "cache_misses": 0, "coverage": 1.0}
                else:
                    preds, info = predict_berturk_cache(caches[protocol], texts)
                    cov = {
                        "model_id": model_id,
                        "protocol": protocol,
                        "condition_id": cid,
                        "source": "final_pred_cache",
                        **info,
                    }
                    if info["cache_misses"]:
                        status = {
                            "status": "R12_BLOCKED",
                            "reason": "berturk_cache_miss_no_gpu_authorized",
                            "coverage": cov,
                        }
                        r12c.save_json(R12 / "R12_EXECUTION_STATUS.json", status)
                        return status
                pred_store[cid] = preds
                chk = compare_to_accepted(cid, y, preds)
                metric_checks.append(chk)
                coverage.append(cov)

    metric_ok = all(c["ok"] for c in metric_checks)
    r12c.save_json(
        R12 / "R12_METRIC_CONSISTENCY.json",
        {"ok": metric_ok, "n_checks": len(metric_checks), "checks": metric_checks},
    )
    if not metric_ok:
        status = {
            "status": "R12_BLOCKED",
            "reason": "metric_consistency_failed",
            "failed": [c for c in metric_checks if not c["ok"]],
        }
        r12c.save_json(R12 / "R12_EXECUTION_STATUS.json", status)
        return status

    # Persist private prediction vectors (local only)
    private_preds = {cid: preds for cid, preds in pred_store.items()}
    r12c.save_json(PRIVATE / "prediction_vectors_focus_conditions.json", private_preds)

    # ---- Error summaries & transitions (population) ----
    error_rows: list[dict] = []
    transition_rows: list[dict] = []
    for model_id in MODELS:
        for protocol in PROTOCOLS:
            w = winners[(model_id, protocol)]
            y = partitions[protocol]["labels"]
            clean_cid = f"{model_id}|{protocol}|clean"
            pert_cid = f"{model_id}|{protocol}|case_change|high"
            norm_cid = f"{pert_cid}|norm:{w}"
            for cid in (clean_cid, pert_cid, norm_cid):
                es = r12c.error_summary_from_preds(y, pred_store[cid])
                accepted = r12c.load_json(FINAL / "conditions" / r12c.cond_filename(cid))
                error_rows.append(
                    {
                        "model_id": model_id,
                        "protocol": protocol,
                        "condition_id": cid,
                        "population": "full_locked_test",
                        "n": es["n"],
                        "fp": es["fp"],
                        "fn": es["fn"],
                        "tp": es["tp"],
                        "tn": es["tn"],
                        "accepted_macro_f1": accepted["metrics"]["macro_f1"],
                        "accepted_accuracy": accepted["metrics"]["accuracy"],
                    }
                )
            tr_cp = r12c.transition_counts(y, pred_store[clean_cid], pred_store[pert_cid])
            tr_pn = r12c.transition_counts(y, pred_store[pert_cid], pred_store[norm_cid])
            transition_rows.append(
                {
                    "model_id": model_id,
                    "protocol": protocol,
                    "pair": "clean→case_change|high",
                    "population": "full_locked_test",
                    "n": tr_cp["n"],
                    "correct_to_correct": tr_cp["correct_to_correct"],
                    "correct_to_wrong": tr_cp["correct_to_wrong"],
                    "wrong_to_correct": tr_cp["wrong_to_correct"],
                    "wrong_to_wrong": tr_cp["wrong_to_wrong"],
                    "conservation_ok": tr_cp["conservation_ok"],
                    "normalization": None,
                }
            )
            transition_rows.append(
                {
                    "model_id": model_id,
                    "protocol": protocol,
                    "pair": f"case_change|high→norm:{w}",
                    "population": "full_locked_test",
                    "n": tr_pn["n"],
                    "correct_to_correct": tr_pn["correct_to_correct"],
                    "correct_to_wrong": tr_pn["correct_to_wrong"],
                    "wrong_to_correct": tr_pn["wrong_to_correct"],
                    "wrong_to_wrong": tr_pn["wrong_to_wrong"],
                    "conservation_ok": tr_pn["conservation_ok"],
                    "normalization": w,
                }
            )
            transition_matrix_figure(
                tr_cp,
                f"{model_id}/{protocol}: clean → case_change|high",
                FIGS / f"transition_{model_id}_{protocol}_clean_to_case",
            )
            if w != "identity":
                transition_matrix_figure(
                    tr_pn,
                    f"{model_id}/{protocol}: case_change|high → {w}",
                    FIGS / f"transition_{model_id}_{protocol}_case_to_norm",
                )

    write_csv(R12 / "R12_ERROR_SUMMARY.csv", error_rows)
    write_csv(R12 / "R12_PAIRED_TRANSITIONS.csv", transition_rows)

    # Norm help vs harm comparison figure (macro populations)
    fig, ax = plt.subplots(figsize=(9, 5))
    labels_x = []
    help_v = []
    harm_v = []
    for row in transition_rows:
        if not str(row["pair"]).startswith("case_change"):
            continue
        if row["normalization"] in (None, "identity"):
            continue
        labels_x.append(f"{row['model_id']}\n{row['protocol']}")
        help_v.append(row["wrong_to_correct"])
        harm_v.append(row["correct_to_wrong"])
    x = np.arange(len(labels_x))
    ax.bar(x - 0.2, help_v, width=0.4, label="Yanlış→Doğru (yardım)", color="#54A24B")
    ax.bar(x + 0.2, harm_v, width=0.4, label="Doğru→Yanlış (zarar)", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_x, fontsize=7)
    ax.set_ylabel("Kayıt sayısı (tam popülasyon)")
    ax.set_title("Seçilmiş normalizasyon: düzeltme vs zarar (case_change|high)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "normalization_help_vs_harm.png", dpi=150)
    fig.savefig(FIGS / "normalization_help_vs_harm.pdf")
    plt.close(fig)

    # ---- R12.3 Tokenizer analysis (BERTurk, CPU, population) ----
    from transformers import AutoTokenizer
    import r9_berturk as r9

    tok = AutoTokenizer.from_pretrained(r9.CHECKPOINT, local_files_only=True)
    tok_rows: list[dict] = []
    for protocol in PROTOCOLS:
        variants = {
            "clean": transforms[protocol]["clean"],
            "case_change_high": transforms[protocol]["perturbed"],
            "case_change_high_plus_turkish_lower": (
                norm_by_pw[(protocol, "turkish_lower")]
                if (protocol, "turkish_lower") in norm_by_pw
                else ttn.apply_to_texts("turkish_lower", transforms[protocol]["perturbed"])
            ),
        }
        # class-specific prediction changes for berturk
        y = partitions[protocol]["labels"]
        clean_p = pred_store[f"berturk|{protocol}|clean"]
        pert_p = pred_store[f"berturk|{protocol}|case_change|high"]
        w = winners[("berturk", protocol)]
        norm_p = pred_store[f"berturk|{protocol}|case_change|high|norm:{w}"]
        for cls, name in ((0, "legitimate"), (1, "phishing")):
            idx = [i for i, yt in enumerate(y) if yt == cls]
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
            # recovery after norm among those that flipped to phishing
            recovered = sum(
                1
                for i in idx
                if clean_p[i] == 0 and pert_p[i] == 1 and norm_p[i] == 0
            )
            tok_rows.append(
                {
                    "protocol": protocol,
                    "variant": "norm_recovery_among_new_fp_like",
                    "class": name,
                    "n_class": len(idx),
                    "new_phish_preds_after_case": flips_to_phish,
                    "recovered_to_legit_after_norm": recovered if name == "legitimate" else None,
                    "normalization": w,
                    "population": "full_locked_test",
                }
            )
        for vname, texts in variants.items():
            stats = r12c.tokenize_stats(tok, texts, max_length=r12c.MAX_SEQ_LEN)
            # also by class
            for cls, name in ((0, "legitimate"), (1, "phishing")):
                sub = [texts[i] for i, yt in enumerate(y) if yt == cls]
                sub_stats = r12c.tokenize_stats(tok, sub, max_length=r12c.MAX_SEQ_LEN)
                tok_rows.append(
                    {
                        "protocol": protocol,
                        "variant": vname,
                        "class": name,
                        "population": "full_locked_test",
                        **{k: v for k, v in sub_stats.items()},
                    }
                )
            tok_rows.append(
                {
                    "protocol": protocol,
                    "variant": vname,
                    "class": "all",
                    "population": "full_locked_test",
                    **stats,
                }
            )
    write_csv(R12 / "R12_TOKENIZER_SUMMARY.csv", tok_rows)
    # figure from all-class rows
    fig_rows = [
        r
        for r in tok_rows
        if r.get("class") == "all" and r["variant"] in (
            "clean",
            "case_change_high",
            "case_change_high_plus_turkish_lower",
        )
    ]
    tokenizer_compare_figure(fig_rows, FIGS / "berturk_tokenizer_case_change")

    # ---- Deterministic sampling for local explainability + examples ----
    # Build strata indices BEFORE packing privacy excerpts.
    strata_indices: dict[str, list[int]] = {}
    local_results: list[r12c.LocalContributionResult] = []
    example_records: list[dict] = []
    human_rows: list[dict] = []
    local_ref_counter = 0

    def next_ref(tag: str) -> str:
        nonlocal local_ref_counter
        local_ref_counter += 1
        return f"R12X{local_ref_counter:03d}_{tag}"

    # Prefer berturk normal for FP collapse examples; classical for local coef.
    focus_pairs = [
        ("berturk", "normal"),
        ("berturk", "heldout"),
        ("word_tfidf_logreg", "normal"),
        ("char_tfidf_linearsvc", "normal"),
        ("word_tfidf_logreg", "heldout"),
        ("char_tfidf_linearsvc", "heldout"),
    ]

    selected_keys: set[tuple[str, str, int, str]] = set()

    def pick(model_id: str, protocol: str, eligible: list[int], stratum: str, k: int) -> list[int]:
        key = f"{model_id}|{protocol}|{stratum}"
        idxs = r12c.deterministic_sample_indices(
            eligible, k=k, seed=SAMPLE_RULES["seed"], salt=key
        )
        strata_indices[key] = idxs
        return idxs

    for model_id, protocol in focus_pairs:
        w = winners[(model_id, protocol)]
        y = partitions[protocol]["labels"]
        clean_cid = f"{model_id}|{protocol}|clean"
        pert_cid = f"{model_id}|{protocol}|case_change|high"
        norm_cid = f"{pert_cid}|norm:{w}"
        pc, pp, pn = pred_store[clean_cid], pred_store[pert_cid], pred_store[norm_cid]
        n = len(y)

        fp_clean = [i for i in range(n) if y[i] == 0 and pc[i] == 1]
        fn_clean = [i for i in range(n) if y[i] == 1 and pc[i] == 0]
        c2w = [i for i in range(n) if pc[i] == y[i] and pp[i] != y[i]]
        w2c = [i for i in range(n) if pp[i] != y[i] and pn[i] == y[i]]
        c2wn = [i for i in range(n) if pp[i] == y[i] and pn[i] != y[i]]
        persist = [i for i in range(n) if pc[i] != y[i] and pp[i] != y[i]]

        targets = SAMPLE_RULES["per_stratum_targets"]
        plan = [
            ("fp_clean", fp_clean, targets["fp_clean"], clean_cid, "false_positive"),
            ("fn_clean", fn_clean, targets["fn_clean"], clean_cid, "false_negative"),
            (
                "clean_correct_to_case_change_wrong",
                c2w,
                targets["clean_correct_to_case_change_wrong"],
                pert_cid,
                "clean_correct_to_perturbed_wrong",
            ),
            (
                "case_change_wrong_to_norm_correct",
                w2c,
                targets["case_change_wrong_to_norm_correct"],
                norm_cid,
                "perturbed_wrong_to_normalized_correct",
            ),
            (
                "case_change_correct_to_norm_wrong",
                c2wn,
                targets["case_change_correct_to_norm_wrong"],
                norm_cid,
                "perturbed_correct_to_normalized_wrong",
            ),
            (
                "persistent_wrong_clean_and_case",
                persist,
                targets["persistent_wrong_clean_and_case"],
                pert_cid,
                "persistent_error",
            ),
        ]
        # Only take small quotas on first protocols to stay near 12-18 examples.
        scale = 1 if (model_id, protocol) in SAMPLE_RULES["priority_models_for_examples"][:3] else 0
        if (model_id, protocol) == ("char_tfidf_linearsvc", "normal"):
            scale = 1
        if protocol == "heldout" and model_id == "berturk":
            # Education errors
            edu_err = [
                i
                for i in range(n)
                if partitions[protocol]["sectors"][i] == "Education" and pc[i] != y[i]
            ]
            for i in pick(model_id, protocol, edu_err, "heldout_education_fp_or_fn", targets["heldout_education_fp_or_fn"]):
                selected_keys.add((model_id, protocol, i, "heldout_education_error"))
        if not scale:
            # still record zero-eligible awareness via strata sizes
            for stratum, elig, _k, _cid, _tag in plan:
                strata_indices[f"{model_id}|{protocol}|{stratum}"] = []
                strata_indices[f"{model_id}|{protocol}|{stratum}__eligible_n"] = [len(elig)]  # type: ignore
            continue
        for stratum, elig, k, _cid, tag in plan:
            for i in pick(model_id, protocol, elig, stratum, k):
                selected_keys.add((model_id, protocol, i, tag))

    # Model disagreement on clean (normal protocol): indices where the three models disagree.
    y_n = partitions["normal"]["labels"]
    preds_clean_n = {
        m: pred_store[f"{m}|normal|clean"] for m in MODELS
    }
    disagree = [
        i
        for i in range(len(y_n))
        if len({preds_clean_n[m][i] for m in MODELS}) > 1
    ]
    for i in r12c.deterministic_sample_indices(
        disagree,
        k=SAMPLE_RULES["per_stratum_targets"]["model_disagreement_clean"],
        seed=SAMPLE_RULES["seed"],
        salt="model_disagreement_clean|normal",
    ):
        selected_keys.add(("berturk", "normal", i, "model_disagreement"))
        selected_keys.add(("word_tfidf_logreg", "normal", i, "model_disagreement"))

    # Materialize examples + classical local contributions
    for model_id, protocol, idx, tag in sorted(selected_keys):
        w = winners[(model_id, protocol)]
        y = partitions[protocol]["labels"][idx]
        clean_cid = f"{model_id}|{protocol}|clean"
        pert_cid = f"{model_id}|{protocol}|case_change|high"
        norm_cid = f"{pert_cid}|norm:{w}"
        # Choose text variant matching the tag
        if tag in ("false_positive", "false_negative", "model_disagreement", "heldout_education_error", "persistent_error"):
            if tag == "persistent_error":
                text = transforms[protocol]["perturbed"][idx]
                cid = pert_cid
                yp = pred_store[pert_cid][idx]
            else:
                text = transforms[protocol]["clean"][idx]
                cid = clean_cid
                yp = pred_store[clean_cid][idx]
        elif tag == "clean_correct_to_perturbed_wrong":
            text = transforms[protocol]["perturbed"][idx]
            cid = pert_cid
            yp = pred_store[pert_cid][idx]
        elif tag in (
            "perturbed_wrong_to_normalized_correct",
            "perturbed_correct_to_normalized_wrong",
        ):
            text = norm_by_pw[(protocol, w)][idx]
            cid = norm_cid
            yp = pred_store[norm_cid][idx]
        else:
            text = transforms[protocol]["clean"][idx]
            cid = clean_cid
            yp = pred_store[clean_cid][idx]

        ref = next_ref(tag)
        masked = r12c.privacy_mask_text(text)
        ex = {
            "local_ref": ref,
            "model_id": model_id,
            "protocol": protocol,
            "condition_id": cid,
            "error_or_transition": tag,
            "y_true": int(y),
            "y_true_name": LABEL_NAME[int(y)],
            "y_pred": int(yp),
            "y_pred_name": LABEL_NAME[int(yp)],
            "sector": partitions[protocol]["sectors"][idx],
            "privacy_safe_excerpt": masked["excerpt"],
            "excerpted": masked["excerpted"],
            "masked": masked["masked"],
            "original_char_len": masked["original_char_len"],
            "content_sha256_12": masked["content_sha256_12"],
            "proposed_category": "uncertain_other",
            "human_review_status": "PENDING",
            "reviewer_notes": "",
            "uncertainty": "semantic_label_requires_human",
            "observed_evidence": {
                "clean_pred": int(pred_store[clean_cid][idx]),
                "case_change_high_pred": int(pred_store[pert_cid][idx]),
                "norm_pred": int(pred_store[norm_cid][idx]),
                "normalization": w,
            },
            "invented": False,
            "note": "Excerpt from verified locked final-test record; identifiers masked.",
        }
        example_records.append(ex)
        human_rows.append(
            {
                "local_ref": ref,
                "model_id": model_id,
                "protocol": protocol,
                "condition_id": cid,
                "ground_truth_class": LABEL_NAME[int(y)],
                "prediction": LABEL_NAME[int(yp)],
                "error_type": tag,
                "observed_evidence": json.dumps(ex["observed_evidence"], ensure_ascii=False),
                "proposed_category": "uncertain_other",
                "human_review_status": "PENDING",
                "reviewer_notes": "",
                "uncertainty": "semantic_label_requires_human",
                "privacy_safe_excerpt": masked["excerpt"],
            }
        )

        if model_id in CLASSICAL:
            loc = r12c.local_linear_contributions(
                pipes[(model_id, protocol)],
                text,
                model_id=model_id,
                protocol=protocol,
                condition_id=cid,
                local_ref=ref,
                y_true=int(y),
                y_pred=int(yp),
                error_or_transition=tag,
            )
            local_results.append(loc)
            local_contrib_figure(loc, FIGS / f"local_{ref}")

    # Deduplicate example_records by local_ref already unique; cap if huge
    # Write local contributions CSV
    local_rows = []
    for loc in local_results:
        local_rows.append(
            {
                "local_ref": loc.local_ref,
                "model_id": loc.model_id,
                "protocol": loc.protocol,
                "condition_id": loc.condition_id,
                "y_true": loc.y_true,
                "y_pred": loc.y_pred,
                "decision_score": loc.decision_score,
                "intercept": loc.intercept,
                "reconstructed_score": loc.reconstructed_score,
                "residual": loc.residual,
                "reconstruction_ok": abs(loc.residual) < 1e-6,
                "n_nonzero_features": loc.n_nonzero_features,
                "error_or_transition": loc.error_or_transition,
                "top_positive_json": json.dumps(loc.positive_features, ensure_ascii=False),
                "top_negative_json": json.dumps(loc.negative_features, ensure_ascii=False),
                "margin_not_probability": loc.model_id == "char_tfidf_linearsvc",
            }
        )
    write_csv(R12 / "R12_LOCAL_CONTRIBUTIONS.csv", local_rows)

    with (R12 / "R12_REPRESENTATIVE_EXAMPLES_PRIVACY_SAFE.jsonl").open(
        "w", encoding="utf-8"
    ) as f:
        for ex in example_records:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    write_csv(PRIVATE / "R12_HUMAN_REVIEW_PRIVATE.csv", human_rows)
    # public pointer without raw private path dump of linkage
    write_csv(
        R12 / "R12_HUMAN_REVIEW_WORKSHEET_TEMPLATE.csv",
        [
            {
                **{k: r[k] for k in r if k != "privacy_safe_excerpt"},
                "privacy_safe_excerpt": r["privacy_safe_excerpt"],
            }
            for r in human_rows
        ],
    )

    # strata eligibility sizes
    strata_report = {}
    for model_id, protocol in focus_pairs:
        w = winners[(model_id, protocol)]
        y = partitions[protocol]["labels"]
        clean_cid = f"{model_id}|{protocol}|clean"
        pert_cid = f"{model_id}|{protocol}|case_change|high"
        norm_cid = f"{pert_cid}|norm:{w}"
        pc, pp, pn = pred_store[clean_cid], pred_store[pert_cid], pred_store[norm_cid]
        n = len(y)
        strata_report[f"{model_id}|{protocol}"] = {
            "fp_clean": sum(1 for i in range(n) if y[i] == 0 and pc[i] == 1),
            "fn_clean": sum(1 for i in range(n) if y[i] == 1 and pc[i] == 0),
            "clean_correct_to_case_change_wrong": sum(
                1 for i in range(n) if pc[i] == y[i] and pp[i] != y[i]
            ),
            "case_change_wrong_to_norm_correct": sum(
                1 for i in range(n) if pp[i] != y[i] and pn[i] == y[i]
            ),
            "case_change_correct_to_norm_wrong": sum(
                1 for i in range(n) if pp[i] == y[i] and pn[i] != y[i]
            ),
            "persistent_wrong_clean_and_case": sum(
                1 for i in range(n) if pc[i] != y[i] and pp[i] != y[i]
            ),
        }

    analysis_coverage = {
        "post_hoc_only": True,
        "sampling_seed": SAMPLE_RULES["seed"],
        "populations_analyzed": {
            "clean_all_six_model_protocol": True,
            "case_change_high_all_six": True,
            "selected_norm_on_case_change_high_all_six": True,
            "n_metric_consistency_checks": len(metric_checks),
            "metric_consistency_ok": metric_ok,
        },
        "berturk_cache_coverage": coverage[:2],
        "tokenizer_population": "full_locked_test_both_protocols",
        "classical_local_examples": len(local_results),
        "representative_examples": len(example_records),
        "strata_eligible_counts": strata_report,
        "sampled_strata_keys": {k: v for k, v in strata_indices.items() if not str(k).endswith("__eligible_n")},
        "human_review_status": "HUMAN_REVIEW_PENDING",
        "gpu_inference": False,
        "shap_ig_full_occlusion": False,
    }
    r12c.save_json(R12 / "R12_ANALYSIS_COVERAGE.json", analysis_coverage)

    # Reports
    write_reports(
        global_docs=global_docs,
        local_results=local_results,
        error_rows=error_rows,
        transition_rows=transition_rows,
        tok_rows=tok_rows,
        example_records=example_records,
        metric_ok=metric_ok,
        strata_report=strata_report,
        winners=winners,
    )

    post = freeze_evidence_check()
    post_cmp = {
        "phase": "post_execution",
        **post,
        "unchanged_vs_pre": {
            "validation_fp": post["validation_condition_set_fingerprint"]
            == pre["validation_condition_set_fingerprint"],
            "registry": post["registry_sha256"] == pre["registry_sha256"],
            "lock_a": post["lock_a_sha256"] == pre["lock_a_sha256"],
            "lock_b": post["lock_b_sha256"] == pre["lock_b_sha256"],
            "models": {
                k: post["model_artifacts"][k]["sha256"] == pre["model_artifacts"][k]["sha256"]
                for k in pre["model_artifacts"]
            },
            "runtime": {
                k: post["runtime_dependency_sha256"][k] == pre["runtime_dependency_sha256"][k]
                for k in pre["runtime_dependency_sha256"]
            },
        },
    }
    r12c.save_json(R12 / "R12_FROZEN_EVIDENCE_CHECK.json", {"pre": pre, "post": post_cmp})

    # Package ZIP (privacy-safe)
    package_review_zip()

    elapsed = time.perf_counter() - t_start
    disk_after = disk_free_gib()
    status = {
        "status": "R12_ANALYSIS_COMPLETE_READY_FOR_REVIEW",
        "human_review": "HUMAN_REVIEW_PENDING",
        "post_hoc_only": True,
        "elapsed_seconds": elapsed,
        "disk_free_gib_before": pre["disk_free_gib"],
        "disk_free_gib_after": disk_after,
        "representative_example_count": len(example_records),
        "classical_local_contribution_count": len(local_results),
        "metric_consistency_ok": metric_ok,
        "n_population_conditions_reconstructed": len(metric_checks),
        "berturk_gpu_inference": False,
        "review_zip": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "review_zip_sha256": agr.sha256_file(ZIP_PATH) if ZIP_PATH.is_file() else None,
        "external_manifest": str(MANIFEST_PATH.relative_to(ROOT)).replace("\\", "/"),
        "frozen_evidence_preserved": all(post_cmp["unchanged_vs_pre"]["models"].values())
        and post_cmp["unchanged_vs_pre"]["validation_fp"]
        and post_cmp["unchanged_vs_pre"]["registry"]
        and post_cmp["unchanged_vs_pre"]["lock_a"]
        and post_cmp["unchanged_vs_pre"]["lock_b"],
        "independent_external_approval_claimed": False,
    }
    r12c.save_json(R12 / "R12_EXECUTION_STATUS.json", status)
    print(json.dumps(status, indent=2, ensure_ascii=False))
    return status


def write_reports(**kw: Any) -> None:
    gdocs = kw["global_docs"]
    locals_ = kw["local_results"]
    errors = kw["error_rows"]
    transitions = kw["transition_rows"]
    tok_rows = kw["tok_rows"]
    examples = kw["example_records"]
    strata = kw["strata_report"]
    winners = kw["winners"]

    # Explainability report
    lines = [
        "# R12 Explainability Report",
        "",
        "Post-hoc descriptive analysis of frozen final-test behavior. "
        "Does not alter model selection, normalization winners, thresholds, or primary metrics.",
        "",
        "## R12.1 Classical global coefficients",
        "",
        "Word TF-IDF + Logistic Regression and Character TF-IDF + LinearSVM, both protocols. "
        "Positive coefficients associate with the phishing class (label=1). "
        "Coefficients are associative, not causal. LinearSVM margins are not calibrated probabilities.",
        "",
    ]
    for d in gdocs:
        lines.append(
            f"- **{d['model_id']} / {d['protocol']}**: n_features={d['n_features']}, "
            f"intercept={d['intercept']:.4f}. Top features in `R12_GLOBAL_FEATURES.csv` "
            f"and `figures/global_coef_{d['model_id']}_{d['protocol']}.png`."
        )
    lines += [
        "",
        "## R12.2 Classical local contributions",
        "",
        f"Computed on {len(locals_)} deterministically sampled examples (seed={r12c.SAMPLING_SEED}). "
        "Local contribution = TF-IDF × coefficient; decision score reconstructed as "
        "intercept + Σ contributions; residual checked against `decision_function`.",
        "",
        "## R12.3 BERTurk tokenizer / case_change|high",
        "",
        "Population-level tokenizer statistics on locked final-test texts (CPU tokenizer only; "
        "no GPU inference). Settings mirror production: max_length=128, truncation=True, "
        "padding=max_length. Predictions joined from FINAL_TEST PredCache after input fingerprint verification.",
        "",
        "Tokenizer fragmentation is **input-level behavioral evidence**, not model attribution. "
        "Attention weights were not used as explanations. No SHAP / IG / full occlusion.",
        "",
    ]
    for r in tok_rows:
        if r.get("class") == "all" and r["variant"] in (
            "clean",
            "case_change_high",
            "case_change_high_plus_turkish_lower",
        ):
            lines.append(
                f"- {r['protocol']} / {r['variant']}: mean_tokens_before={r['mean_tokens_before_truncation']:.2f}, "
                f"trunc_rate={r['truncation_rate']:.4f} (denom=n_texts), "
                f"unk_rate≈{r['unk_rate_per_content_token_approx']:.6f} "
                f"(denom={r['unk_rate_denominator']}), "
                f"frag={r['mean_subword_fragmentation_content_tokens_per_whitespace_word']:.3f}"
            )
    lines += [
        "",
        "## Metric consistency",
        "",
        f"All reconstructed focus conditions matched accepted confusion matrices / Macro-F1 / Accuracy: "
        f"{kw['metric_ok']}.",
        "",
    ]
    (R12 / "R12_EXPLAINABILITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Error analysis report
    elines = [
        "# R12 Error Analysis Report",
        "",
        "Descriptive post-hoc error and transition analysis on **full locked test populations** "
        "for clean, `case_change|high`, and selected-normalization conditions (all six model/protocol pairs).",
        "",
        "## Clean / case_change error counts (population)",
        "",
    ]
    for row in errors:
        if row["condition_id"].endswith("|clean") or row["condition_id"].endswith("|case_change|high"):
            elines.append(
                f"- `{row['condition_id']}`: FP={row['fp']} FN={row['fn']} "
                f"(accepted macro-F1={row['accepted_macro_f1']:.4f})"
            )
    elines += ["", "## Paired transitions (population)", ""]
    for row in transitions:
        elines.append(
            f"- `{row['model_id']}|{row['protocol']}` {row['pair']}: "
            f"C→C={row['correct_to_correct']}, C→W={row['correct_to_wrong']}, "
            f"W→C={row['wrong_to_correct']}, W→W={row['wrong_to_wrong']} "
            f"(conservation_ok={row['conservation_ok']})"
        )
    elines += [
        "",
        "## Stratum eligibility (before sampling)",
        "",
        json.dumps(strata, indent=2, ensure_ascii=False),
        "",
        f"## Representative examples: {len(examples)} privacy-safe records",
        "",
        "Semantic taxonomy labels remain **uncertain_other** until human review "
        "(`HUMAN_REVIEW_PENDING`). AI agent did not perform human verification.",
        "",
        f"Winners used for norm conditions: { {f'{m}|{p}': winners[(m,p)] for m in MODELS for p in PROTOCOLS} }",
        "",
    ]
    (R12 / "R12_ERROR_ANALYSIS_REPORT.md").write_text("\n".join(elines) + "\n", encoding="utf-8")

    lim = """# R12 Limitations

- Post-hoc analysis only; no causal claims from coefficients or tokenizer stats alone.
- LinearSVM decision margins are not probabilities.
- BERTurk explanations here are tokenizer/input-behavior + cached hard predictions; not attribution (no SHAP/IG/occlusion/GPU rescoring).
- Representative examples are a deterministic sample, not the full error population.
- Privacy-safe excerpts may omit context; full raw emails are not published.
- Semantic error taxonomy categories require human review (`HUMAN_REVIEW_PENDING`).
- Duplicate text hashes can map multiple records to one cached prediction by construction; linkage uses locked order + labels + transformed text.
- Thermal reporting corrections are derived from overnight stdout; original logs unchanged.
- Method-specific `realized_edit_rate` units differ (eligible-unit fractions vs edits/100 chars); see readiness inventory.
"""
    (R12 / "R12_LIMITATIONS.md").write_text(lim, encoding="utf-8")

    # Turkish report-ready findings
    tr = [
        "# R12 Rapor-Hazır Bulgular (Taslak)",
        "",
        "Bu bölüm nihai test sonuçlarını değiştirmez; dondurulmuş modellerin betimsel çözümlemesidir.",
        "",
        "## Yöntem özeti",
        "- Klasik modeller: küresel TF-IDF katsayıları ve örnek düzeyinde TF-IDF×katsayı katkıları.",
        "- BERTurk: dondurulmuş tokenizer ile `case_change|high` ve `turkish_lower` sonrası tokenleşme; tahminler FINAL_TEST önbelleğinden.",
        "- Hata geçişleri: kilitli test popülasyonunda temiz → bozma → seçilmiş normalizasyon.",
        "",
        "## Öne çıkan gözlemler (ölçülen)",
        "",
    ]
    # Highlight berturk FP surge if present in error rows
    for row in errors:
        if row["model_id"] == "berturk" and row["condition_id"].endswith("case_change|high"):
            tr.append(
                f"- BERTurk `{row['protocol']}` `case_change|high`: FP={row['fp']}, FN={row['fn']} "
                f"(kabul edilmiş macro-F1={row['accepted_macro_f1']:.4f})."
            )
    for row in transitions:
        if row["model_id"] == "berturk" and str(row["pair"]).startswith("clean"):
            tr.append(
                f"- BERTurk `{row['protocol']}` temiz→case_change|high: "
                f"doğru→yanlış={row['correct_to_wrong']}, yanlış→doğru={row['wrong_to_correct']}."
            )
    tr += [
        "",
        "## Sınırlılıklar",
        "- Katsayılar nedensel açıklama değildir.",
        "- Tokenizer bulguları girdi-düzeyi davranış kanıtıdır; model içi atıf değildir.",
        "- Anlamsal hata sınıfları insan incelemesi bekliyor (`HUMAN_REVIEW_PENDING`).",
        "",
        f"Örnek sayısı (gizlilik-güvenli): {len(examples)}",
        "",
    ]
    (R12 / "R12_REPORT_READY_FINDINGS_TR.md").write_text("\n".join(tr) + "\n", encoding="utf-8")


def package_review_zip() -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    include_prefixes = [
        "results/r12_explainability/",
        "src/r12_explainability_core.py",
        "src/run_r12_execution.py",
        "src/run_r12_readiness.py",
        "tests/test_r12_explainability.py",
        "results/final_evaluation_corrected_v2/FINAL_RESOURCE_SUMMARY_CORRECTED.json",
        "results/final_evaluation_corrected_v2/FINAL_RESOURCE_SUMMARY.json",
    ]
    exclude_parts = {
        "/private/",
        "\\private\\",
        "prediction_vectors_focus_conditions.json",
        "R12_HUMAN_REVIEW_PRIVATE.csv",
    }
    files: list[Path] = []
    for pref in include_prefixes:
        p = ROOT / pref
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for fp in p.rglob("*"):
                if fp.is_file():
                    rel = str(fp.relative_to(ROOT)).replace("\\", "/")
                    if any(x in rel or x in str(fp) for x in exclude_parts):
                        continue
                    # never pack caches/checkpoints
                    if "cache/berturk" in rel or rel.endswith(".pt") or rel.endswith(".joblib"):
                        continue
                    files.append(fp)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README_R12_REVIEW.txt",
            "R12 privacy-safe explainability/error-analysis review package.\n"
            "External manifest is authoritative for archive SHA256.\n"
            "Private linkage, raw emails, PredCaches, and checkpoints excluded.\n",
        )
        for fp in sorted(set(files), key=lambda x: str(x)):
            zf.write(fp, arcname=str(fp.relative_to(ROOT)).replace("\\", "/"))
    digest = agr.sha256_file(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        names = zf.namelist()
    manifest = {
        "artifact": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sha256": digest,
        "n_entries": len(names),
        "created_utc_note": "local packaging after R12 execution",
        "excludes": [
            "private record linkage",
            "raw emails",
            "prediction caches",
            "model checkpoints",
            "circular archive hash inside zip",
        ],
        "note": "External manifest authoritative; archive does not embed its own SHA256.",
        "thermal_corrected_preserved": True,
        "independent_approval_claimed": False,
    }
    r12c.save_json(MANIFEST_PATH, manifest)
    return manifest


if __name__ == "__main__":
    main()

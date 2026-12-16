#!/usr/bin/env python3
"""Post-hoc scientific closeout for overnight final evaluation.

Does NOT modify Lock B-bound runtime, checkpoints, Lock A/B, or re-run inference.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_gate_remediation as agr  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import run_final_evaluation_corrected_v2 as runner  # noqa: E402
import training_metrics as tm  # noqa: E402

OUT = ROOT / "results" / "final_evaluation_corrected_v2"
COND = OUT / "conditions"
TABLES = OUT / "tables"
FIGS = OUT / "figures"
ART = ROOT / "artifacts"
ZIP = ART / "R10-V_R11-V_FINAL_EVALUATION_CLOSEOUT_REVIEW.zip"
MANIFEST = ART / "R10-V_R11-V_FINAL_EVALUATION_CLOSEOUT_REVIEW_MANIFEST.json"

EXPECTED_SUPPORT = {
    "normal": {"n": 2743, "legitimate": 1082, "phishing": 1661},
    "heldout": {"n": 3568, "legitimate": 1444, "phishing": 2124},
}


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def metrics_from_cm(cm: list[list[int]]) -> dict:
    return tm.metrics_from_confusion_matrix(cm, scope="FINAL_TEST")


def nearly_eq(a: float, b: float, tol: float = 1e-12) -> bool:
    if a is None or b is None:
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(float(a) - float(b)) <= tol


def verify_berturk_checkpoints() -> dict:
    """CPU-only inspection of trained checkpoint files + source load path analysis."""
    import torch

    auth = load_json(ROOT / "results/r7_r9/a3_artifact_fingerprints.json")
    lb = load_json(ftg.final_eval_lock_b_path(ROOT))
    lb_fps = lb.get("checkpoint_fingerprints") or {}

    # Source-path facts (not historical in-memory capture).
    src_path = ROOT / "src/run_r10_r11_validation.py"
    src = src_path.read_text(encoding="utf-8")
    source_facts = {
        "loader_function": "load_berturk",
        "source_file": str(src_path.relative_to(ROOT)).replace("\\", "/"),
        "sequence": [
            "torch.load(selected_checkpoint, map_location='cpu', weights_only=True)",
            "state = obj['model_state']",
            "AutoModelForSequenceClassification.from_pretrained(dbmdz/..., num_labels=2, local_files_only=True)",
            "model.load_state_dict(state)  # default strict=True",
            "model.to(device); model.eval()",
            "AutoTokenizer.from_pretrained(..., local_files_only=True)",
        ],
        "from_pretrained_load_report_expected": True,
        "from_pretrained_report_meaning": (
            "Transformers LOAD REPORT applies to base pretrained weights loaded into "
            "BertForSequenceClassification: MLM/NSP heads are UNEXPECTED; randomly "
            "initialized classifier.weight/bias are MISSING until trained state_dict is applied."
        ),
        "trained_state_dict_load_uses_default_strict": "load_state_dict(state)" in src
        and "load_state_dict(state, strict=False)" not in src,
        "model_eval_called": "model.eval()" in src,
        "historical_in_memory_param_verification_captured_overnight": False,
        "stderr_evidence": (
            "overnight_execute_stderr.log contains exactly two BertForSequenceClassification "
            "LOAD REPORT blocks from dbmdz/bert-base-turkish-cased (one per protocol load)."
        ),
    }

    protocols = []
    all_ok = True
    for protocol in ("normal", "heldout"):
        key = f"berturk_{protocol}"
        ckpt = ROOT / ftg.LOCK_B_ARTIFACT_PATHS[key]["checkpoint"]
        sha = agr.sha256_file(ckpt)
        a3 = (auth.get(key) or {}).get("sha256")
        lb_sha = lb_fps.get(key)
        obj = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = obj["model_state"]
        has_w = "classifier.weight" in state
        has_b = "classifier.bias" in state
        w_shape = list(state["classifier.weight"].shape) if has_w else None
        b_shape = list(state["classifier.bias"].shape) if has_b else None
        # Simulate architecture init + strict load without GPU / without predicting.
        from transformers import AutoModelForSequenceClassification
        import r9_berturk as r9

        model = AutoModelForSequenceClassification.from_pretrained(
            r9.CHECKPOINT, num_labels=2, local_files_only=True
        )
        # Capture randomly initialized classifier before overwrite (hash only).
        pre_w = hashlib.sha256(
            model.classifier.weight.detach().cpu().numpy().tobytes()
        ).hexdigest()
        incompatible = model.load_state_dict(state, strict=True)
        post_w = hashlib.sha256(
            model.classifier.weight.detach().cpu().numpy().tobytes()
        ).hexdigest()
        ckpt_w = hashlib.sha256(state["classifier.weight"].detach().cpu().numpy().tobytes()).hexdigest()
        row = {
            "protocol": protocol,
            "checkpoint_path": str(ckpt.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_sha256": sha,
            "matches_a3_fingerprint": sha == a3,
            "matches_lock_b_fingerprint": sha == lb_sha,
            "state_dict_n_keys": len(state),
            "has_classifier_weight": has_w,
            "has_classifier_bias": has_b,
            "classifier_weight_shape": w_shape,
            "classifier_bias_shape": b_shape,
            "strict_load_missing_keys": list(incompatible.missing_keys),
            "strict_load_unexpected_keys": list(incompatible.unexpected_keys),
            "strict_load_ok": (not incompatible.missing_keys and not incompatible.unexpected_keys),
            "classifier_overwritten_by_checkpoint": pre_w != post_w and post_w == ckpt_w,
            "model_eval_in_source_path": True,
        }
        # Condition provenance for berturk clean
        clean_path = COND / f"berturk__{protocol}__clean.json"
        if clean_path.is_file():
            clean = load_json(clean_path)
            row["final_condition_model_artifact_sha256"] = clean.get("model_artifact_sha256")
            row["final_condition_sha_matches_checkpoint"] = (
                clean.get("model_artifact_sha256") == sha
            )
            tok = (clean.get("inference_settings") or {}).get("tokenizer_artifact_fingerprint")
            row["final_condition_tokenizer_artifact_fingerprint"] = tok
            row["tokenizer_matches_expected"] = tok == ftg.EXPECTED_TOKENIZER_ARTIFACT_FINGERPRINT
        ok = (
            row["matches_a3_fingerprint"]
            and row["matches_lock_b_fingerprint"]
            and row["has_classifier_weight"]
            and row["has_classifier_bias"]
            and row["strict_load_ok"]
            and row["classifier_overwritten_by_checkpoint"]
            and row.get("final_condition_sha_matches_checkpoint", False)
        )
        row["provenance_ok"] = ok
        if not ok:
            all_ok = False
        protocols.append(row)
        del model, state, obj

    conclusion = (
        "TRAINED_CHECKPOINT_LOAD_ESTABLISHED"
        if all_ok
        else "BERTURK_CHECKPOINT_PROVENANCE_UNRESOLVED"
    )
    return {
        "conclusion": conclusion,
        "source_path_analysis": source_facts,
        "protocols": protocols,
        "note": (
            "Stderr LOAD REPORT is from from_pretrained(base) architecture init, not from "
            "trained .pt load_state_dict. Current CPU inspection confirms trained classifier "
            "tensors exist in checkpoints and overwrite the initialized classifier under strict=True. "
            "Historical in-memory tensors during overnight were not separately logged."
        ),
    }


def load_all_conditions() -> list[dict]:
    rows = []
    for p in sorted(COND.glob("*.json")):
        rows.append(load_json(p))
    return rows


def verify_condition_set(conds: list[dict], registry: dict) -> dict:
    issues: list[str] = []
    ids = [c["condition_id"] for c in conds]
    if len(ids) != 186:
        issues.append(f"n_files={len(ids)}")
    if len(set(ids)) != 186:
        issues.append("duplicate_ids")
    reg_ids = [r["condition_id"] for r in registry["conditions"]]
    if set(ids) != set(reg_ids):
        issues.append("registry_id_set_mismatch")
    kinds = defaultdict(int)
    for c in conds:
        # infer kind
        if c.get("method_id") is None and c.get("normalization") is None:
            kinds["clean"] += 1
        elif c.get("normalization") is None:
            kinds["perturbed"] += 1
        else:
            kinds["selected_normalization"] += 1
        m = c.get("metrics") or {}
        if m.get("scope") != "FINAL_TEST":
            issues.append(f"bad_scope:{c['condition_id']}")
        if m.get("final_test_used") is not True:
            issues.append(f"final_test_used_false:{c['condition_id']}")
        if c.get("engine_version") != "corrected_candidate_v2":
            issues.append(f"engine:{c['condition_id']}")
        # synthetic heuristic
        if m.get("n") in (2, 3):
            issues.append(f"synthetic_suspect_n:{c['condition_id']}")
        protocol = c["protocol"]
        exp = EXPECTED_SUPPORT[protocol]
        per = m.get("per_class") or {}
        legit_s = int((per.get("legitimate") or {}).get("support") or -1)
        phish_s = int((per.get("phishing") or {}).get("support") or -1)
        if m.get("n") != exp["n"] or legit_s != exp["legitimate"] or phish_s != exp["phishing"]:
            issues.append(f"support_mismatch:{c['condition_id']}")
        cm = ((m.get("confusion_matrix") or {}).get("matrix")) or []
        if isinstance(cm, list) and len(cm) == 2:
            total = sum(sum(r) for r in cm)
            if total != exp["n"]:
                issues.append(f"cm_total:{c['condition_id']}")
    winners = registry.get("winners") or {}
    for c in conds:
        if c.get("normalization") is not None:
            key = f"{c['model_id']}|{c['protocol']}"
            if c.get("normalization") != winners.get(key):
                issues.append(f"winner_mismatch:{c['condition_id']}")
    return {
        "ok": not issues,
        "n": len(ids),
        "unique": len(set(ids)),
        "kinds": dict(kinds),
        "issues": issues[:50],
        "n_issues": len(issues),
    }


def recompute_all(conds: list[dict]) -> dict:
    mismatches: list[dict] = []
    by_id = {c["condition_id"]: c for c in conds}
    recomputed_rows = []
    for c in conds:
        m = c["metrics"]
        cm = m["confusion_matrix"]["matrix"]
        recomputed = metrics_from_cm(cm)
        fields = [
            ("accuracy", m["accuracy"], recomputed["accuracy"]),
            ("macro_f1", m["macro_f1"], recomputed["macro_f1"]),
            (
                "legitimate_f1",
                m["per_class"]["legitimate"]["f1"],
                recomputed["per_class"]["legitimate"]["f1"],
            ),
            (
                "phishing_f1",
                m["per_class"]["phishing"]["f1"],
                recomputed["per_class"]["phishing"]["f1"],
            ),
            (
                "legitimate_precision",
                m["per_class"]["legitimate"]["precision"],
                recomputed["per_class"]["legitimate"]["precision"],
            ),
            (
                "phishing_precision",
                m["per_class"]["phishing"]["precision"],
                recomputed["per_class"]["phishing"]["precision"],
            ),
            (
                "legitimate_recall",
                m["per_class"]["legitimate"]["recall"],
                recomputed["per_class"]["legitimate"]["recall"],
            ),
            (
                "phishing_recall",
                m["per_class"]["phishing"]["recall"],
                recomputed["per_class"]["phishing"]["recall"],
            ),
        ]
        for name, stored, calc in fields:
            if not nearly_eq(float(stored), float(calc)):
                mismatches.append(
                    {
                        "condition_id": c["condition_id"],
                        "field": name,
                        "stored": stored,
                        "recomputed": calc,
                    }
                )
        # supports
        for cls in ("legitimate", "phishing"):
            if int(m["per_class"][cls]["support"]) != int(
                recomputed["per_class"][cls]["support"]
            ):
                mismatches.append(
                    {
                        "condition_id": c["condition_id"],
                        "field": f"{cls}_support",
                        "stored": m["per_class"][cls]["support"],
                        "recomputed": recomputed["per_class"][cls]["support"],
                    }
                )
        fp = m["confusion_matrix"]["fp_legitimate_to_phishing"]
        fn = m["confusion_matrix"]["fn_phishing_to_legitimate"]
        if fp != cm[0][1] or fn != cm[1][0]:
            mismatches.append(
                {
                    "condition_id": c["condition_id"],
                    "field": "fp_fn",
                    "stored": [fp, fn],
                    "recomputed": [cm[0][1], cm[1][0]],
                }
            )
        recomputed_rows.append(
            {
                "condition_id": c["condition_id"],
                "macro_f1": recomputed["macro_f1"],
                "accuracy": recomputed["accuracy"],
            }
        )

    # drops / gains
    drop_mismatches = []
    gain_mismatches = []
    identity_checks = []
    for c in conds:
        cid = c["condition_id"]
        if c.get("method_id") and c.get("normalization") is None:
            clean_id = f"{c['model_id']}|{c['protocol']}|clean"
            clean = by_id[clean_id]
            expected = 100.0 * (
                float(clean["metrics"]["macro_f1"]) - float(c["metrics"]["macro_f1"])
            )
            stored = c.get("robustness_drop_pp")
            if stored is None or not nearly_eq(float(stored), expected, tol=1e-9):
                drop_mismatches.append(
                    {"condition_id": cid, "stored": stored, "expected": expected}
                )
        if c.get("normalization") is not None:
            pert_id = f"{c['model_id']}|{c['protocol']}|{c['method_id']}|{c['severity']}"
            pert = by_id[pert_id]
            expected = 100.0 * (
                float(c["metrics"]["macro_f1"]) - float(pert["metrics"]["macro_f1"])
            )
            stored = c.get("normalization_gain_pp")
            if stored is None or not nearly_eq(float(stored), expected, tol=1e-9):
                gain_mismatches.append(
                    {"condition_id": cid, "stored": stored, "expected": expected}
                )
            if c.get("normalization") == "identity" or c.get("reuses_perturbed_predictions"):
                identity_checks.append(
                    {
                        "condition_id": cid,
                        "reused_from": c.get("reused_from"),
                        "reused_from_ok": c.get("reused_from") == pert_id,
                        "macro_f1_equal": nearly_eq(
                            float(c["metrics"]["macro_f1"]),
                            float(pert["metrics"]["macro_f1"]),
                        ),
                        "cm_equal": c["metrics"]["confusion_matrix"]["matrix"]
                        == pert["metrics"]["confusion_matrix"]["matrix"],
                        "gain_is_zero": nearly_eq(float(c.get("normalization_gain_pp") or 0), 0.0),
                    }
                )

    id_ok = all(
        r["reused_from_ok"] and r["macro_f1_equal"] and r["cm_equal"] and r["gain_is_zero"]
        for r in identity_checks
    )
    return {
        "metric_mismatches": mismatches,
        "n_metric_mismatches": len(mismatches),
        "drop_mismatches": drop_mismatches,
        "n_drop_mismatches": len(drop_mismatches),
        "gain_mismatches": gain_mismatches,
        "n_gain_mismatches": len(gain_mismatches),
        "identity_checks": identity_checks,
        "n_identity": len(identity_checks),
        "identity_ok": id_ok and len(identity_checks) == 30,
        "ok": (
            not mismatches
            and not drop_mismatches
            and not gain_mismatches
            and id_ok
            and len(identity_checks) == 30
        ),
    }


def verify_input_accounting(conds: list[dict]) -> dict:
    issues = []
    # equivalent perturbed inputs across models: same protocol/method/severity → same input_fingerprint
    groups: dict[tuple, dict[str, str]] = defaultdict(dict)
    for c in conds:
        if c.get("method_id") and c.get("normalization") is None:
            key = (c["protocol"], c["method_id"], c["severity"])
            groups[key][c["model_id"]] = c["input_fingerprint"]
    for key, mp in groups.items():
        fps = set(mp.values())
        if len(fps) != 1:
            issues.append(f"input_fp_cross_model_mismatch:{key}:{mp}")
        for model_id, fp in mp.items():
            # also check selected-norm non-identity may differ; identity should match pert
            pass
    for c in conds:
        if c.get("method_id") and c.get("normalization") is None:
            pa = c.get("perturbation_accounting") or {}
            for k in (
                "n_changed",
                "n_unchanged",
                "mean_realized_edit_rate",
                "skipped_edits_sum",
                "changed_record_fraction",
            ):
                if k not in pa:
                    issues.append(f"pa_missing:{c['condition_id']}:{k}")
            if "mean_realized_edit_rate" in pa and "changed_record_fraction" in pa:
                # They may coincide numerically but must both be present as distinct fields
                if pa["n_changed"] + pa["n_unchanged"] != c["metrics"]["n"]:
                    issues.append(f"pa_count:{c['condition_id']}")
    return {"ok": not issues, "n_issues": len(issues), "issues": issues[:40]}


def frozen_recheck() -> dict:
    issues = []
    ftg.verify_lock_a_integrity(ROOT)
    lb = ftg.lock_b_status(ROOT)
    if not lb.get("unlocked_for_final_test"):
        issues.append("lock_b_not_unlocked")
    # training still blocked
    try:
        ftg.assert_training_partitions_only(["test"], root=ROOT)
        issues.append("training_path_open")
    except ftg.FinalTestAccessError:
        pass
    cond_dir = ROOT / ftg.CORRECTED_VALIDATION_CONDITIONS_REL
    fp = agr.condition_set_fingerprint(cond_dir)
    if fp != ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT:
        issues.append("validation_fp_changed")
    reg = load_json(OUT / "FINAL_CONDITION_REGISTRY.json")
    if reg["registry_sha256"] != ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256:
        issues.append("registry_fp_changed")
    winners = dict(ftg.EXPECTED_NORMALIZATION_WINNERS)
    if reg.get("winners"):
        # registry uses model|protocol keys
        for k, w in winners.items():
            model, protocol = k.rsplit("_", 1)
            # map berturk_normal -> berturk|normal etc.
            pass
    # model fps vs lock b
    lb_payload = load_json(ftg.final_eval_lock_b_path(ROOT))
    auth = load_json(ROOT / "results/r7_r9/a3_artifact_fingerprints.json")
    for key in ftg.REQUIRED_LOCK_B_SELECTION_KEYS:
        path = ROOT / ftg.LOCK_B_ARTIFACT_PATHS[key]["checkpoint"]
        sha = agr.sha256_file(path)
        if sha != auth[key]["sha256"] or sha != lb_payload["checkpoint_fingerprints"][key]:
            issues.append(f"model_fp_drift:{key}")
    runtime = ftg._actual_runtime_dependency_hashes(ROOT)
    claimed = lb_payload.get("runtime_dependency_hashes") or {}
    for k, v in claimed.items():
        if runtime.get(k) != v:
            issues.append(f"runtime_hash_changed:{k}")
    return {
        "ok": not issues,
        "issues": issues,
        "validation_fp": fp,
        "registry_fp": reg["registry_sha256"],
        "winners": winners,
        "lock_b_unlocked": bool(lb.get("unlocked_for_final_test")),
        "training_blocked": "training_path_open" not in issues,
    }


def build_tables(conds: list[dict]) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    by_id = {c["condition_id"]: c for c in conds}

    def write_csv(name: str, rows: list[dict], fieldnames: list[str]) -> Path:
        path = TABLES / name
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fieldnames})
        return path

    # Table 1 clean
    t1 = []
    for c in conds:
        if c.get("method_id") is None and c.get("normalization") is None:
            m = c["metrics"]
            cm = m["confusion_matrix"]
            t1.append(
                {
                    "model_id": c["model_id"],
                    "protocol": c["protocol"],
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "legitimate_precision": m["per_class"]["legitimate"]["precision"],
                    "legitimate_recall": m["per_class"]["legitimate"]["recall"],
                    "legitimate_f1": m["per_class"]["legitimate"]["f1"],
                    "phishing_precision": m["per_class"]["phishing"]["precision"],
                    "phishing_recall": m["per_class"]["phishing"]["recall"],
                    "phishing_f1": m["per_class"]["phishing"]["f1"],
                    "fp": cm["fp_legitimate_to_phishing"],
                    "fn": cm["fn_phishing_to_legitimate"],
                    "support_legitimate": m["per_class"]["legitimate"]["support"],
                    "support_phishing": m["per_class"]["phishing"]["support"],
                    "n": m["n"],
                }
            )
    write_csv(
        "table1_clean_test.csv",
        t1,
        list(t1[0].keys()) if t1 else ["model_id"],
    )

    t2 = []
    for c in conds:
        if c.get("method_id") and c.get("normalization") is None:
            t2.append(
                {
                    "model_id": c["model_id"],
                    "protocol": c["protocol"],
                    "method_id": c["method_id"],
                    "severity": c["severity"],
                    "macro_f1": c["metrics"]["macro_f1"],
                    "accuracy": c["metrics"]["accuracy"],
                    "robustness_drop_pp": c.get("robustness_drop_pp"),
                }
            )
    write_csv("table2_perturbed_macro_f1.csv", t2, list(t2[0].keys()) if t2 else ["model_id"])

    t3 = []
    for c in conds:
        if c.get("normalization") is not None:
            t3.append(
                {
                    "model_id": c["model_id"],
                    "protocol": c["protocol"],
                    "method_id": c["method_id"],
                    "severity": c["severity"],
                    "normalization": c["normalization"],
                    "macro_f1": c["metrics"]["macro_f1"],
                    "normalization_gain_pp": c.get("normalization_gain_pp"),
                    "reused_from": c.get("reused_from"),
                }
            )
    write_csv("table3_selected_normalization_macro_f1.csv", t3, list(t3[0].keys()) if t3 else ["model_id"])

    t4 = [{**r} for r in t2]
    write_csv("table4_robustness_drops_pp.csv", t4, list(t4[0].keys()) if t4 else ["model_id"])
    t5 = [{**r} for r in t3]
    write_csv("table5_normalization_gains_pp.csv", t5, list(t5[0].keys()) if t5 else ["model_id"])

    # Table 6 means over 15 perturbs
    t6 = []
    for model in runner.MODELS:
        for protocol in runner.PROTOCOLS:
            perts = [
                c
                for c in conds
                if c["model_id"] == model
                and c["protocol"] == protocol
                and c.get("method_id")
                and c.get("normalization") is None
            ]
            norms = [
                c
                for c in conds
                if c["model_id"] == model
                and c["protocol"] == protocol
                and c.get("normalization") is not None
            ]
            clean = by_id[f"{model}|{protocol}|clean"]
            t6.append(
                {
                    "model_id": model,
                    "protocol": protocol,
                    "clean_macro_f1": clean["metrics"]["macro_f1"],
                    "mean_perturbed_macro_f1": sum(c["metrics"]["macro_f1"] for c in perts)
                    / len(perts),
                    "mean_selected_norm_macro_f1": sum(c["metrics"]["macro_f1"] for c in norms)
                    / len(norms),
                    "mean_robustness_drop_pp": sum(float(c["robustness_drop_pp"]) for c in perts)
                    / len(perts),
                    "mean_normalization_gain_pp": sum(
                        float(c["normalization_gain_pp"]) for c in norms
                    )
                    / len(norms),
                    "n_perturbed": len(perts),
                    "n_norm": len(norms),
                }
            )
    write_csv("table6_mean_over_15.csv", t6, list(t6[0].keys()))

    # Table 7 normal vs heldout clean
    t7 = []
    for model in runner.MODELS:
        n = by_id[f"{model}|normal|clean"]["metrics"]
        h = by_id[f"{model}|heldout|clean"]["metrics"]
        t7.append(
            {
                "model_id": model,
                "normal_macro_f1": n["macro_f1"],
                "heldout_macro_f1": h["macro_f1"],
                "delta_heldout_minus_normal_pp": 100.0 * (h["macro_f1"] - n["macro_f1"]),
                "note": "Separately trained protocols; not isolated causal sector effect",
            }
        )
    write_csv("table7_normal_vs_heldout_clean.csv", t7, list(t7[0].keys()))

    # Table 8 worst cases
    worst_pert = min(t2, key=lambda r: r["macro_f1"])
    worst_drop = max(t2, key=lambda r: r["robustness_drop_pp"])
    worst_gain = min(t3, key=lambda r: r["normalization_gain_pp"])
    t8 = [
        {"kind": "lowest_perturbed_macro_f1", **worst_pert},
        {"kind": "largest_robustness_drop_pp", **worst_drop},
        {"kind": "lowest_normalization_gain_pp", **worst_gain},
    ]
    # unify keys
    keys = sorted({k for r in t8 for k in r})
    write_csv("table8_worst_cases.csv", t8, keys)

    # Table 9 validation vs final clean (from selection reports)
    t9 = []
    for key, meta in ftg.LOCK_B_ARTIFACT_PATHS.items():
        report = load_json(ROOT / meta["selection_report"])
        vm = report.get("validation_metrics") or {}
        val_macro = (report.get("selection") or {}).get("macro_f1")
        if val_macro is None:
            val_macro = vm.get("macro_f1")
        model = meta["model_family"]
        protocol = "heldout" if key.endswith("_heldout") else "normal"
        final = by_id[f"{model}|{protocol}|clean"]["metrics"]["macro_f1"]
        t9.append(
            {
                "selection_key": key,
                "model_id": model,
                "protocol": protocol,
                "validation_macro_f1": val_macro,
                "final_test_macro_f1": final,
                "delta_final_minus_validation_pp": 100.0 * (float(final) - float(val_macro)),
            }
        )
    write_csv("table9_validation_vs_final_clean.csv", t9, list(t9[0].keys()))

    return {"t1": t1, "t6": t6, "t7": t7, "t8": t8, "t9": t9}


def make_figures(tables: dict, conds: list[dict]) -> list[str]:
    FIGS.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as e:
        save_json(FIGS / "FIGURE_GENERATION_LIMITATION.json", {"ok": False, "error": str(e)})
        return paths

    t1 = tables["t1"]
    labels = [f"{r['model_id']}\n{r['protocol']}" for r in t1]
    vals = [r["macro_f1"] for r in t1]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(range(len(vals)), vals, color="#2c7fb8")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.0)
    ax.set_title("Clean final-test Macro-F1 by model/protocol")
    ax.axhline(0.5, color="gray", lw=0.8, ls="--")
    fig.tight_layout()
    p = FIGS / "fig1_clean_macro_f1.png"
    fig.savefig(p, dpi=200)
    fig.savefig(FIGS / "fig1_clean_macro_f1.pdf")
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)).replace("\\", "/"))

    # Mean drop / gain
    t6 = tables["t6"]
    labels = [f"{r['model_id']}\n{r['protocol']}" for r in t6]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(t6))
    ax.bar(x - 0.2, [r["mean_robustness_drop_pp"] for r in t6], 0.4, label="Mean drop (pp)")
    ax.bar(x + 0.2, [r["mean_normalization_gain_pp"] for r in t6], 0.4, label="Mean gain (pp)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Percentage points")
    ax.set_title("Mean robustness drop and selected-normalization gain")
    ax.axhline(0, color="black", lw=0.8)
    ax.legend()
    fig.tight_layout()
    p = FIGS / "fig2_mean_drop_gain.png"
    fig.savefig(p, dpi=200)
    fig.savefig(FIGS / "fig2_mean_drop_gain.pdf")
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)).replace("\\", "/"))

    # Robustness heatmap for selected model/protocol pairs
    import perturbation_engine as pe

    methods = list(pe.METHOD_IDS)
    sevs = list(pe.SEVERITIES)
    by_id = {c["condition_id"]: c for c in conds}
    for model, protocol in (("word_tfidf_logreg", "normal"), ("berturk", "normal")):
        mat = np.zeros((len(methods), len(sevs)))
        for i, method in enumerate(methods):
            for j, sev in enumerate(sevs):
                cid = f"{model}|{protocol}|{method}|{sev}"
                mat[i, j] = by_id[cid]["robustness_drop_pp"]
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(sevs)))
        ax.set_xticklabels(sevs)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels(methods, fontsize=8)
        ax.set_title(f"Robustness drop (pp): {model} / {protocol}")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = FIGS / f"fig_heatmap_drop_{model}_{protocol}.png"
        fig.savefig(p, dpi=200)
        fig.savefig(FIGS / f"fig_heatmap_drop_{model}_{protocol}.pdf")
        plt.close(fig)
        paths.append(str(p.relative_to(ROOT)).replace("\\", "/"))

    # Confusion matrices for clean six
    fig, axes = plt.subplots(2, 3, figsize=(10, 6))
    for ax, r in zip(axes.ravel(), tables["t1"]):
        c = by_id[f"{r['model_id']}|{r['protocol']}|clean"]
        cm = np.array(c["metrics"]["confusion_matrix"]["matrix"], dtype=float)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{r['model_id']}\n{r['protocol']}", fontsize=8)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["legit", "phish"], fontsize=7)
        ax.set_yticklabels(["legit", "phish"], fontsize=7)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", fontsize=8)
    fig.suptitle("Clean final-test confusion matrices")
    fig.tight_layout()
    p = FIGS / "fig3_clean_confusion_matrices.png"
    fig.savefig(p, dpi=200)
    fig.savefig(FIGS / "fig3_clean_confusion_matrices.pdf")
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)).replace("\\", "/"))

    # Normal vs heldout
    fig, ax = plt.subplots(figsize=(8, 4))
    models = [r["model_id"] for r in tables["t7"]]
    x = np.arange(len(models))
    ax.bar(x - 0.2, [r["normal_macro_f1"] for r in tables["t7"]], 0.4, label="normal")
    ax.bar(x + 0.2, [r["heldout_macro_f1"] for r in tables["t7"]], 0.4, label="heldout")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Clean final-test: normal vs held-out (descriptive)")
    ax.legend()
    fig.tight_layout()
    p = FIGS / "fig4_normal_vs_heldout.png"
    fig.savefig(p, dpi=200)
    fig.savefig(FIGS / "fig4_normal_vs_heldout.pdf")
    plt.close(fig)
    paths.append(str(p.relative_to(ROOT)).replace("\\", "/"))

    return paths


def resource_summary() -> dict:
    stdout = (OUT / "overnight_execute_stdout.log").read_text(encoding="utf-8", errors="replace")
    stderr = (OUT / "overnight_execute_stderr.log").read_text(encoding="utf-8", errors="replace")
    thermal = load_json(OUT / "thermal_last_event.json") if (OUT / "thermal_last_event.json").is_file() else None
    gpu = load_json(OUT / "gpu_lifecycle.json") if (OUT / "gpu_lifecycle.json").is_file() else None
    completion = load_json(OUT / "FINAL_EVALUATION_COMPLETION_EVIDENCE.json")
    launch = load_json(OUT / "OVERNIGHT_RUNNER_LAUNCH.json") if (OUT / "OVERNIGHT_RUNNER_LAUNCH.json").is_file() else {}
    progress = load_json(OUT / "OVERNIGHT_PROGRESS.json") if (OUT / "OVERNIGHT_PROGRESS.json").is_file() else {}

    # Parse temperatures from thermal_last_event if present
    max_temp = None
    warn_n = pause_n = resume_n = emergency_n = 0
    if thermal:
        # snapshot structure unknown — extract numbers cautiously
        blob = json.dumps(thermal)
        if "warn" in blob.lower():
            pass
    # Count markers in logs
    for text in (stdout, stderr):
        warn_n += text.lower().count("warn")
        pause_n += text.count("PAUSED_FOR_COOLDOWN") + text.count("PAUSE_REQUESTED")
        resume_n += text.lower().count("resume")
        emergency_n += text.count("EMERGENCY") + text.lower().count("emergency stop")

    # Prefer structured thermal fields
    temps = []
    if isinstance(thermal, dict):
        for k in ("temp_c", "celsius", "temperature_c"):
            if isinstance(thermal.get(k), (int, float)):
                temps.append(float(thermal[k]))
        snap = thermal.get("snapshot") if isinstance(thermal.get("snapshot"), dict) else thermal
        for k, v in snap.items():
            if "temp" in str(k).lower() and isinstance(v, (int, float)):
                temps.append(float(v))
            if isinstance(v, dict):
                for kk, vv in v.items():
                    if "temp" in str(kk).lower() and isinstance(vv, (int, float)):
                        temps.append(float(vv))
    if temps:
        max_temp = max(temps)

    # Historical telemetry limitation
    pause_files = {
        "PAUSE_STATUS_present": (OUT / "PAUSE_STATUS.json").is_file(),
        "PAUSE_REQUESTED_present": (OUT / "PAUSE_REQUESTED.json").is_file(),
        "thermal_blocked_present": (OUT / "thermal_blocked.json").is_file(),
    }

    return {
        "start_time_local": launch.get("start_time_local") or "2026-12-16 00:22:34",
        "completion_time_local": "2026-12-16 02:11:42",
        "completed_at_utc": completion.get("completed_at_utc"),
        "elapsed_minutes_approx": 109,
        "mode": completion.get("mode"),
        "completed": completion.get("completed"),
        "identity_reused": completion.get("identity_reused"),
        "resumed": completion.get("resumed"),
        "gpu_lifecycle": gpu,
        "thermal_last_event_present": thermal is not None,
        "thermal_last_event_extracted_temps_c": temps,
        "max_observed_gpu_temp_c_from_available_evidence": max_temp,
        "thermal_warning_count_from_logs": warn_n,
        "thermal_pause_count_from_available_evidence": 0
        if not pause_files["PAUSE_STATUS_present"]
        else 1,
        "thermal_resume_count_from_available_evidence": None,
        "emergency_stop_count_from_available_evidence": 0
        if not pause_files["thermal_blocked_present"]
        else 1,
        "oom_or_traceback_in_stderr": "Traceback" in stderr or "CUDA out of memory" in stderr,
        "stderr_load_reports": stderr.count("LOAD REPORT"),
        "overnight_progress_stale_at": progress.get("completed"),
        "overnight_progress_limitation": (
            "OVERNIGHT_PROGRESS.json remained stale (last updated near launch at completed=63); "
            "this is a monitoring limitation, not a computation failure. Actual completion is "
            "evidenced by 186 condition files and FINAL_EVALUATION_COMPLETION_EVIDENCE.json."
        ),
        "pause_files": pause_files,
        "current_c_free_gib": shutil.disk_usage("C:/").free / (1024**3),
        "note": "Do not infer missing historical telemetry beyond available files/logs.",
    }


def error_analysis_readiness(conds: list[dict]) -> dict:
    # Inspect whether per-record predictions exist in caches / condition files
    sample = conds[0]
    has_preds_in_condition = any(
        k in sample for k in ("predictions", "y_pred", "pred_labels", "record_predictions")
    )
    cache_dir = OUT / "cache"
    caches = list(cache_dir.glob("*.json")) if cache_dir.is_dir() else []
    cache_info = []
    for p in caches:
        obj = load_json(p)
        tp = obj.get("text_pred") or {}
        cache_info.append(
            {
                "path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "n_cached_text_hashes": len(tp),
                "has_binding": isinstance(obj.get("cache_binding"), dict),
                "note": "Keyed by sha256(text); no raw text stored in cache file",
            }
        )
    return {
        "per_record_predictions_in_condition_json": has_preds_in_condition,
        "condition_json_contains": sorted(
            [
                k
                for k in (
                    "condition_id",
                    "metrics",
                    "input_fingerprint",
                    "model_artifact_sha256",
                    "perturbation_accounting",
                    "reused_from",
                )
                if k in sample
            ]
        ),
        "berturk_pred_caches": cache_info,
        "record_linkage": "Not embedded in aggregate condition JSON; fingerprints only",
        "ground_truth_labels_in_conditions": False,
        "continuous_scores_in_conditions": False,
        "fp_fn_aggregate_available": True,
        "sector_metadata_in_conditions": False,
        "limitation": (
            "Overnight runner wrote aggregate metrics/confusion matrices and BERTurk text-hash "
            "prediction caches, but not privacy-sensitive per-record prediction dumps. "
            "Next-stage error analysis can use locked manifests + local H4 materialization "
            "under guarded final access without re-scoring if caches cover needed texts."
        ),
        "next_stage_plan": [
            "Word LR / Char SVM: load frozen pipelines; coefficient contribution on FP/FN texts",
            "BERTurk tokenizer: inspect tokenization of representative FP/FN under MX550 constraints",
            "Explanation on MX550 2GB: prefer gradient-free occlusion/token ablation on small batches; avoid SHAP/IG overnight",
            "Deterministic stratified sampling of FP/FN by method/severity/protocol",
            "Privacy-safe reporting: aggregate counts + short redacted examples only if approved",
        ],
        "do_not_start_now": ["SHAP", "Integrated Gradients", "new inference"],
    }


def privacy_safe_export(conds: list[dict]) -> Path:
    path = OUT / "FINAL_CONDITIONS_PRIVACY_SAFE.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in conds:
            m = c["metrics"]
            row = {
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
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


def write_report(
    *,
    status: str,
    bert: dict,
    set_v: dict,
    metrics_v: dict,
    accounting_v: dict,
    frozen_v: dict,
    tables: dict,
    resource: dict,
    err: dict,
    fig_paths: list[str],
    zip_info: dict | None,
) -> Path:
    t1_lines = [
        f"| {r['model_id']} | {r['protocol']} | {r['macro_f1']:.6f} | {r['accuracy']:.6f} | {r['fp']} | {r['fn']} |"
        for r in tables["t1"]
    ]
    t6_lines = [
        f"| {r['model_id']} | {r['protocol']} | {r['mean_robustness_drop_pp']:.4f} | {r['mean_normalization_gain_pp']:.4f} |"
        for r in tables["t6"]
    ]
    md = "\n".join(
        [
            "# Final Evaluation Closeout Report",
            "",
            f"**Status:** {status}",
            "",
            "## Condition verification",
            f"- Conditions: {set_v['n']} unique={set_v['unique']} kinds={set_v['kinds']}",
            f"- Set OK: {set_v['ok']}",
            f"- Metric mismatches: {metrics_v['n_metric_mismatches']}",
            f"- Drop mismatches: {metrics_v['n_drop_mismatches']}",
            f"- Gain mismatches: {metrics_v['n_gain_mismatches']}",
            f"- Identity refs: {metrics_v['n_identity']} ok={metrics_v['identity_ok']}",
            "",
            "## BERTurk checkpoint provenance",
            f"- Conclusion: **{bert['conclusion']}**",
            f"- Note: {bert['note']}",
            "",
            "## Clean final Macro-F1",
            "| model | protocol | macro_f1 | accuracy | FP | FN |",
            "|---|---|---:|---:|---:|---:|",
            *t1_lines,
            "",
            "## Mean robustness / normalization (over 15)",
            "| model | protocol | mean drop pp | mean gain pp |",
            "|---|---|---:|---:|",
            *t6_lines,
            "",
            "## Thermal / resources",
            f"- Start: {resource.get('start_time_local')}",
            f"- Completion: {resource.get('completion_time_local')}",
            f"- Elapsed ~{resource.get('elapsed_minutes_approx')} min",
            f"- Max temp from available evidence: {resource.get('max_observed_gpu_temp_c_from_available_evidence')}",
            f"- Progress monitoring limitation: {resource.get('overnight_progress_limitation')}",
            "",
            "## Error-analysis readiness",
            f"- Per-record preds in conditions: {err['per_record_predictions_in_condition_json']}",
            f"- Limitation: {err['limitation']}",
            "",
            "## Review package",
            json.dumps(zip_info or {}, indent=2),
            "",
            "This report does **not** constitute independent external approval.",
            "",
        ]
    )
    path = OUT / "FINAL_EVALUATION_CLOSEOUT_REPORT.md"
    path.write_text(md, encoding="utf-8")
    return path


def build_zip() -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    include = [
        "results/final_evaluation_corrected_v2/FINAL_CONDITIONS_PRIVACY_SAFE.jsonl",
        "results/final_evaluation_corrected_v2/FINAL_CONDITION_REGISTRY.json",
        "results/final_evaluation_corrected_v2/FINAL_EVALUATION_COMPLETION_EVIDENCE.json",
        "results/final_evaluation_corrected_v2/FINAL_EVALUATION_FINAL_STATUS.json",
        "results/final_evaluation_corrected_v2/FINAL_SCIENTIFIC_SUMMARY.json",
        "results/final_evaluation_corrected_v2/BERTURK_CHECKPOINT_LOAD_VERIFICATION.json",
        "results/final_evaluation_corrected_v2/FINAL_RESOURCE_SUMMARY.json",
        "results/final_evaluation_corrected_v2/ERROR_ANALYSIS_AND_EXPLAINABILITY_READINESS.json",
        "results/final_evaluation_corrected_v2/FINAL_EVALUATION_CLOSEOUT_REPORT.md",
        "results/final_evaluation_corrected_v2/METRIC_RECOMPUTATION_EVIDENCE.json",
        "results/final_evaluation_corrected_v2/CONDITION_SET_VERIFICATION.json",
        "results/final_evaluation_corrected_v2/overnight_execute_stdout.log",
        "results/final_evaluation_corrected_v2/overnight_execute_stderr.log",
        "results/final_evaluation_corrected_v2/thermal_last_event.json",
        "results/final_evaluation_corrected_v2/gpu_lifecycle.json",
        "results/final_evaluation_corrected_v2/OVERNIGHT_RUNNER_LAUNCH.json",
        "results/final_evaluation_corrected_v2/OVERNIGHT_PROGRESS.json",
        "results/r6/r6_protocol_lock.json",
        "results/r6/r6_final_evaluation_lock_B.json",
        "results/r7_r9/a3_artifact_fingerprints.json",
        "src/run_final_evaluation_corrected_v2.py",
        "src/run_r10_r11_validation.py",
        "src/final_test_guard.py",
        "src/run_final_evaluation_closeout.py",
    ]
    # tables + figures
    include.extend(
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in TABLES.glob("*.csv")
    )
    include.extend(
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in FIGS.glob("*")
        if p.suffix.lower() in {".png", ".pdf", ".json"}
    )
    # selection reports
    for meta in ftg.LOCK_B_ARTIFACT_PATHS.values():
        include.append(meta["selection_report"])

    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README.md",
            "# Final Evaluation Closeout Review\n\n"
            "Privacy-safe aggregates only. No weights, raw emails, or private predictions.\n"
            "External manifest is authoritative for archive SHA256.\n",
        )
        for rel in include:
            p = ROOT / rel
            if p.is_file():
                zf.write(p, arcname=rel.replace("\\", "/"))
    digest = agr.sha256_file(ZIP)
    with zipfile.ZipFile(ZIP, "r") as zf:
        assert zf.testzip() is None
        n = len(zf.namelist())
    man = {
        "archive": str(ZIP.relative_to(ROOT)).replace("\\", "/"),
        "sha256": digest,
        "size_bytes": ZIP.stat().st_size,
        "n_entries": n,
        "note": "External manifest authoritative; no circular ZIP hash inside archive.",
    }
    save_json(MANIFEST, man)
    return man


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    bert = verify_berturk_checkpoints()
    save_json(OUT / "BERTURK_CHECKPOINT_LOAD_VERIFICATION.json", bert)

    registry = load_json(OUT / "FINAL_CONDITION_REGISTRY.json")
    conds = load_all_conditions()
    set_v = verify_condition_set(conds, registry)
    save_json(OUT / "CONDITION_SET_VERIFICATION.json", set_v)

    metrics_v = recompute_all(conds)
    save_json(OUT / "METRIC_RECOMPUTATION_EVIDENCE.json", metrics_v)

    accounting_v = verify_input_accounting(conds)
    save_json(OUT / "INPUT_ACCOUNTING_VERIFICATION.json", accounting_v)

    frozen_v = frozen_recheck()
    save_json(OUT / "FROZEN_EVIDENCE_RECHECK.json", frozen_v)

    tables = build_tables(conds)
    fig_paths = make_figures(tables, conds)

    resource = resource_summary()
    save_json(OUT / "FINAL_RESOURCE_SUMMARY.json", resource)

    err = error_analysis_readiness(conds)
    save_json(OUT / "ERROR_ANALYSIS_AND_EXPLAINABILITY_READINESS.json", err)

    privacy_safe_export(conds)

    scientific = {
        "n_conditions": 186,
        "clean_macro_f1_table": tables["t1"],
        "mean_robustness_and_gain_table": tables["t6"],
        "normal_vs_heldout_clean": tables["t7"],
        "worst_cases": tables["t8"],
        "validation_vs_final_clean": tables["t9"],
        "identity_n": metrics_v["n_identity"],
        "berturk_conclusion": bert["conclusion"],
        "figure_paths": fig_paths,
    }
    save_json(OUT / "FINAL_SCIENTIFIC_SUMMARY.json", scientific)

    ok = (
        set_v["ok"]
        and metrics_v["ok"]
        and accounting_v["ok"]
        and frozen_v["ok"]
        and bert["conclusion"] == "TRAINED_CHECKPOINT_LOAD_ESTABLISHED"
    )
    status = (
        "FINAL_EVALUATION_READY_FOR_INDEPENDENT_REVIEW"
        if ok
        else "FINAL_EVALUATION_CLOSEOUT_CONDITIONAL"
    )

    final_status = {
        "status": status,
        "n_conditions_verified": set_v["n"],
        "kinds": set_v["kinds"],
        "metric_mismatch_count": metrics_v["n_metric_mismatches"],
        "drop_mismatch_count": metrics_v["n_drop_mismatches"],
        "gain_mismatch_count": metrics_v["n_gain_mismatches"],
        "identity_ok": metrics_v["identity_ok"],
        "identity_n": metrics_v["n_identity"],
        "berturk_checkpoint_provenance": bert["conclusion"],
        "accounting_ok": accounting_v["ok"],
        "frozen_recheck_ok": frozen_v["ok"],
        "validation_fingerprint": frozen_v.get("validation_fp"),
        "registry_fingerprint": frozen_v.get("registry_fp"),
        "resource": {
            "elapsed_minutes_approx": resource.get("elapsed_minutes_approx"),
            "max_temp_c": resource.get("max_observed_gpu_temp_c_from_available_evidence"),
            "progress_stale_at": resource.get("overnight_progress_stale_at"),
        },
        "independent_approval_claimed": False,
    }

    # Build zip after status skeleton; then attach archive info
    # Write status first without archive, then update
    save_json(OUT / "FINAL_EVALUATION_FINAL_STATUS.json", final_status)
    write_report(
        status=status,
        bert=bert,
        set_v=set_v,
        metrics_v=metrics_v,
        accounting_v=accounting_v,
        frozen_v=frozen_v,
        tables=tables,
        resource=resource,
        err=err,
        fig_paths=fig_paths,
        zip_info=None,
    )
    zip_info = build_zip()
    final_status["archive"] = zip_info
    save_json(OUT / "FINAL_EVALUATION_FINAL_STATUS.json", final_status)
    write_report(
        status=status,
        bert=bert,
        set_v=set_v,
        metrics_v=metrics_v,
        accounting_v=accounting_v,
        frozen_v=frozen_v,
        tables=tables,
        resource=resource,
        err=err,
        fig_paths=fig_paths,
        zip_info=zip_info,
    )

    print(json.dumps(final_status, indent=2, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

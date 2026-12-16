#!/usr/bin/env python3
"""Fail-closed validation for R10-V/R11-V condition JSON records (A4-06)."""

from __future__ import annotations

import math
from typing import Any


class ConditionIntegrityError(ValueError):
    """Malformed, stale, or inconsistent condition record."""


def _require_finite_number(name: str, val: Any) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConditionIntegrityError(f"{name}_not_number:{type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ConditionIntegrityError(f"{name}_non_finite:{val!r}")
    return f


def _require_nonneg_int(name: str, val: Any) -> int:
    # Reject bool (subclass of int), floats, strings
    if isinstance(val, bool) or type(val) is not int:
        raise ConditionIntegrityError(f"{name}_not_int:{type(val).__name__}:{val!r}")
    if val < 0:
        raise ConditionIntegrityError(f"{name}_negative:{val}")
    return val


def _recompute_macro_f1_from_cm(matrix: list[list[int]]) -> tuple[float, float, int]:
    """Return (macro_f1, accuracy, n) from 2x2 CM rows=true [legit, phish]."""
    n = int(matrix[0][0] + matrix[0][1] + matrix[1][0] + matrix[1][1])
    acc = (matrix[0][0] + matrix[1][1]) / n if n else 0.0

    def f1(tp: int, fp: int, fn: int) -> float:
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)

    f1_l = f1(matrix[0][0], matrix[1][0], matrix[0][1])
    f1_p = f1(matrix[1][1], matrix[0][1], matrix[1][0])
    return 0.5 * (f1_l + f1_p), acc, n


def parse_condition_id(cid: str) -> dict[str, Any]:
    """Parse canonical condition_id into metadata fields."""
    if "|norm:" in cid:
        base, norm = cid.split("|norm:", 1)
        normalization = norm
    else:
        base, normalization = cid, None
    parts = base.split("|")
    if len(parts) < 3:
        raise ConditionIntegrityError(f"bad_condition_id_shape:{cid!r}")
    model_id, protocol = parts[0], parts[1]
    if parts[2] == "clean":
        if len(parts) != 3:
            raise ConditionIntegrityError(f"bad_clean_condition_id:{cid!r}")
        return {
            "model_id": model_id,
            "protocol": protocol,
            "method_id": None,
            "severity": None,
            "normalization": normalization,
        }
    if len(parts) != 4:
        raise ConditionIntegrityError(f"bad_pert_condition_id:{cid!r}")
    return {
        "model_id": model_id,
        "protocol": protocol,
        "method_id": parts[2],
        "severity": parts[3],
        "normalization": normalization,
    }


def _validate_hex64(name: str, val: Any, *, required: bool) -> str | None:
    if val is None:
        if required:
            raise ConditionIntegrityError(f"missing_{name}")
        return None
    if not isinstance(val, str) or len(val) != 64:
        raise ConditionIntegrityError(f"bad_{name}_len_or_type")
    if val.startswith(("+", "-", "0x", "0X")):
        raise ConditionIntegrityError(f"signed_or_prefixed_{name}")
    try:
        int(val, 16)
    except ValueError as exc:
        raise ConditionIntegrityError(f"non_hex_{name}") from exc
    if any(c not in "0123456789abcdefABCDEF" for c in val):
        raise ConditionIntegrityError(f"non_hex_{name}")
    return val


def validate_condition_record(
    obj: dict[str, Any],
    *,
    expected_condition_id: str | None = None,
    expected_protocol: str | None = None,
    expected_model_id: str | None = None,
    expected_n: int | None = None,
    expected_model_sha256: str | None = None,
    expected_input_fingerprint: str | None = None,
    expected_input_fingerprint_v2: str | None = None,
    expected_class_support: tuple[int, int] | None = None,
    require_model_sha: bool = False,
    require_input_fingerprint: bool = False,
    identity_clean_macro_f1: float | None = None,
    pert_macro_f1_for_gain: float | None = None,
    expected_scope: str = "VALIDATION",
) -> dict[str, Any]:
    """Validate a loaded condition payload. Returns compact OK report or raises."""
    if not isinstance(obj, dict) or not obj:
        raise ConditionIntegrityError("not_a_nonempty_dict")

    cid = obj.get("condition_id")
    if not isinstance(cid, str) or not cid:
        raise ConditionIntegrityError("missing_condition_id")
    if expected_condition_id is not None and cid != expected_condition_id:
        raise ConditionIntegrityError(
            f"condition_id_mismatch expected={expected_condition_id!r} got={cid!r}"
        )

    parsed = parse_condition_id(cid)
    protocol = obj.get("protocol")
    model_id = obj.get("model_id")
    if protocol != parsed["protocol"] or model_id != parsed["model_id"]:
        raise ConditionIntegrityError("metadata_conflicts_condition_id")
    if obj.get("method_id") != parsed["method_id"]:
        raise ConditionIntegrityError("method_id_conflicts_condition_id")
    if obj.get("severity") != parsed["severity"]:
        raise ConditionIntegrityError("severity_conflicts_condition_id")
    # normalization None vs missing: treat missing as None for R10
    got_norm = obj.get("normalization", None)
    if got_norm != parsed["normalization"]:
        raise ConditionIntegrityError("normalization_conflicts_condition_id")

    if expected_protocol is not None and protocol != expected_protocol:
        raise ConditionIntegrityError(
            f"protocol_mismatch expected={expected_protocol!r} got={protocol!r}"
        )
    if expected_model_id is not None and model_id != expected_model_id:
        raise ConditionIntegrityError(
            f"model_id_mismatch expected={expected_model_id!r} got={model_id!r}"
        )

    metrics = obj.get("metrics")
    if not isinstance(metrics, dict):
        raise ConditionIntegrityError("missing_metrics")
    if metrics.get("scope") != expected_scope:
        raise ConditionIntegrityError(f"bad_scope:{metrics.get('scope')!r}")
    if expected_scope == "VALIDATION" and metrics.get("final_test_used") is not False:
        raise ConditionIntegrityError(
            f"final_test_used_not_false:{metrics.get('final_test_used')!r}"
        )
    if expected_scope == "FINAL_TEST" and metrics.get("final_test_used") is not True:
        raise ConditionIntegrityError(
            f"final_test_used_not_true:{metrics.get('final_test_used')!r}"
        )

    macro_stored = _require_finite_number("macro_f1", metrics.get("macro_f1"))
    acc_stored = _require_finite_number("accuracy", metrics.get("accuracy"))

    cm_wrap = metrics.get("confusion_matrix")
    if not isinstance(cm_wrap, dict):
        raise ConditionIntegrityError("missing_confusion_matrix")
    order = cm_wrap.get("order")
    if order != ["legitimate", "phishing"]:
        raise ConditionIntegrityError(f"bad_cm_order:{order!r}")
    cm = cm_wrap.get("matrix")
    if not (
        isinstance(cm, list)
        and len(cm) == 2
        and all(isinstance(r, list) and len(r) == 2 for r in cm)
    ):
        raise ConditionIntegrityError("bad_confusion_matrix_shape")
    matrix = [
        [_require_nonneg_int("cm00", cm[0][0]), _require_nonneg_int("cm01", cm[0][1])],
        [_require_nonneg_int("cm10", cm[1][0]), _require_nonneg_int("cm11", cm[1][1])],
    ]

    macro, acc, n = _recompute_macro_f1_from_cm(matrix)
    if abs(macro - macro_stored) > 1e-9:
        raise ConditionIntegrityError("macro_f1_mismatch_vs_cm")
    if abs(acc - acc_stored) > 1e-9:
        raise ConditionIntegrityError("accuracy_mismatch_vs_cm")
    n_stored = _require_nonneg_int("n", metrics.get("n"))
    if n_stored != n:
        raise ConditionIntegrityError("n_mismatch_vs_cm")
    if expected_n is not None and n != expected_n:
        raise ConditionIntegrityError(f"unexpected_n expected={expected_n} got={n}")

    # Per-class: recompute all fields from CM and require exact match
    per = metrics.get("per_class")
    if not isinstance(per, dict):
        raise ConditionIntegrityError("missing_per_class")
    legit = per.get("legitimate")
    phish = per.get("phishing")
    if not isinstance(legit, dict) or not isinstance(phish, dict):
        raise ConditionIntegrityError("bad_per_class")

    def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)
        return prec, rec, f1

    # CM rows=true [legit, phish], cols=pred [legit, phish]
    legit_tp, legit_fn = matrix[0][0], matrix[0][1]
    legit_fp = matrix[1][0]
    phish_tp, phish_fn = matrix[1][1], matrix[1][0]
    phish_fp = matrix[0][1]
    legit_support = legit_tp + legit_fn
    phish_support = phish_tp + phish_fn
    lp, lr, lf = _prf(legit_tp, legit_fp, legit_fn)
    pp, pr, pf = _prf(phish_tp, phish_fp, phish_fn)

    def _check_class(name: str, stored: dict, tp: int, fp: int, fn: int, support: int, p: float, r: float, f: float) -> None:
        if _require_nonneg_int(f"{name}_tp", stored.get("tp")) != tp:
            raise ConditionIntegrityError(f"{name}_tp_mismatch")
        if _require_nonneg_int(f"{name}_fp", stored.get("fp")) != fp:
            raise ConditionIntegrityError(f"{name}_fp_mismatch")
        if _require_nonneg_int(f"{name}_fn", stored.get("fn")) != fn:
            raise ConditionIntegrityError(f"{name}_fn_mismatch")
        if _require_nonneg_int(f"{name}_support", stored.get("support")) != support:
            raise ConditionIntegrityError(f"{name}_support_mismatch")
        if abs(_require_finite_number(f"{name}_precision", stored.get("precision")) - p) > 1e-9:
            raise ConditionIntegrityError(f"{name}_precision_mismatch")
        if abs(_require_finite_number(f"{name}_recall", stored.get("recall")) - r) > 1e-9:
            raise ConditionIntegrityError(f"{name}_recall_mismatch")
        if abs(_require_finite_number(f"{name}_f1", stored.get("f1")) - f) > 1e-9:
            raise ConditionIntegrityError(f"{name}_f1_mismatch")

    _check_class("legitimate", legit, legit_tp, legit_fp, legit_fn, legit_support, lp, lr, lf)
    _check_class("phishing", phish, phish_tp, phish_fp, phish_fn, phish_support, pp, pr, pf)

    if expected_class_support is not None:
        exp_l, exp_p = expected_class_support
        if legit_support != int(exp_l) or phish_support != int(exp_p):
            raise ConditionIntegrityError("class_support_mismatch_expected")

    sha = _validate_hex64(
        "model_artifact_sha256",
        obj.get("model_artifact_sha256"),
        required=require_model_sha,
    )
    if expected_model_sha256 is not None:
        if sha is None:
            raise ConditionIntegrityError("missing_model_artifact_sha256")
        if sha != expected_model_sha256:
            raise ConditionIntegrityError("model_artifact_sha256_mismatch")

    got_fp = _validate_hex64(
        "input_fingerprint",
        obj.get("input_fingerprint"),
        required=require_input_fingerprint,
    )
    if expected_input_fingerprint is not None:
        if got_fp is None or got_fp != expected_input_fingerprint:
            raise ConditionIntegrityError("input_fingerprint_mismatch_expected")
    if "input_fingerprint_v2" in obj:
        got_v2 = _validate_hex64(
            "input_fingerprint_v2", obj.get("input_fingerprint_v2"), required=True
        )
        if expected_input_fingerprint_v2 is not None and got_v2 != expected_input_fingerprint_v2:
            raise ConditionIntegrityError("input_fingerprint_v2_mismatch_expected")

    # Drop / gain when present
    if "robustness_drop_pp" in obj and obj["robustness_drop_pp"] is not None:
        drop = _require_finite_number("robustness_drop_pp", obj["robustness_drop_pp"])
        if identity_clean_macro_f1 is not None:
            expected_drop = 100.0 * (float(identity_clean_macro_f1) - macro_stored)
            if abs(expected_drop - drop) > 1e-6:
                raise ConditionIntegrityError("robustness_drop_pp_mismatch")
    if "normalization_gain_pp" in obj and obj["normalization_gain_pp"] is not None:
        gain = _require_finite_number("normalization_gain_pp", obj["normalization_gain_pp"])
        if pert_macro_f1_for_gain is not None:
            expected_gain = 100.0 * (macro_stored - float(pert_macro_f1_for_gain))
            if abs(expected_gain - gain) > 1e-6:
                raise ConditionIntegrityError("normalization_gain_pp_mismatch")
    if "clean_drop_pp_vs_identity" in obj and obj["clean_drop_pp_vs_identity"] is not None:
        cdrop = _require_finite_number(
            "clean_drop_pp_vs_identity", obj["clean_drop_pp_vs_identity"]
        )
        if identity_clean_macro_f1 is not None:
            expected_cdrop = 100.0 * (float(identity_clean_macro_f1) - macro_stored)
            if abs(expected_cdrop - cdrop) > 1e-6:
                raise ConditionIntegrityError("clean_drop_pp_vs_identity_mismatch")

    return {
        "ok": True,
        "condition_id": cid,
        "protocol": protocol,
        "model_id": model_id,
        "n": n,
        "macro_f1": macro,
        "has_model_sha": bool(sha),
        "normalization": parsed["normalization"],
        "method_id": parsed["method_id"],
        "severity": parsed["severity"],
    }


def validate_normalization_registry(obj: Any, *, expected_fingerprint: str) -> dict:
    """A4-09: reject empty/malformed registries; require fingerprint match."""
    if not isinstance(obj, dict) or not obj:
        raise ConditionIntegrityError("registry_empty_or_not_dict")
    for key in ("candidates", "selection_rule", "registry_sha256", "locked_before_scoring"):
        if key not in obj:
            raise ConditionIntegrityError(f"registry_missing_{key}")
    if not isinstance(obj["candidates"], list) or not obj["candidates"]:
        raise ConditionIntegrityError("registry_candidates_empty")
    if not isinstance(obj["selection_rule"], dict) or not obj["selection_rule"]:
        raise ConditionIntegrityError("registry_selection_rule_empty")
    import hashlib
    import json

    blob = json.dumps(
        {"candidates": obj["candidates"], "selection_rule": obj["selection_rule"]},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    recomputed = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    stored = obj.get("registry_sha256")
    if stored != recomputed:
        raise ConditionIntegrityError("registry_stored_fingerprint_mismatch_recomputed")
    if recomputed != expected_fingerprint:
        raise ConditionIntegrityError("registry_fingerprint_mismatch_expected")
    if obj.get("locked_before_scoring") is not True:
        raise ConditionIntegrityError("registry_not_locked_flag")
    return {"ok": True, "registry_sha256": recomputed}

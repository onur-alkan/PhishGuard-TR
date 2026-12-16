#!/usr/bin/env python3
"""Validation metrics for R7–R9. Positive class = phishing (label 1).

Zero-division: precision/recall/F1 for a class with zero support or zero
predictions uses 0.0 (explicit; matches sklearn zero_division=0).
Confusion matrix order: legitimate (0), phishing (1).
"""

from __future__ import annotations

from numbers import Integral
from typing import Iterable, Sequence


LABEL_TO_ID = {"legitimate": 0, "phishing": 1}
ID_TO_LABEL = {0: "legitimate", 1: "phishing"}
POSITIVE_CLASS_ID = 1
POSITIVE_CLASS_NAME = "phishing"
CM_ORDER = ("legitimate", "phishing")


def _is_numpy_bool(value: object) -> bool:
    mod = getattr(type(value), "__module__", "")
    name = type(value).__name__
    return mod.startswith("numpy") and name in {"bool_", "bool8"}


def _coerce_binary_label(lab: object) -> int:
    """Map one label to {0, 1}. Rejects bool/float/None/invalid ints/strings."""
    if isinstance(lab, str) and lab in LABEL_TO_ID:
        return LABEL_TO_ID[lab]
    # bool is a Python int subclass; NumPy bool_ is not Integral — reject both.
    if isinstance(lab, bool) or _is_numpy_bool(lab):
        raise ValueError(f"invalid_label:{lab!r}")
    if isinstance(lab, Integral):
        as_int = int(lab)
        if as_int not in (0, 1):
            raise ValueError(f"invalid_label:{lab!r}")
        # Reject non-integral numeric lookalikes that somehow passed Integral.
        if lab != as_int and lab != type(lab)(as_int):
            raise ValueError(f"invalid_label:{lab!r}")
        return as_int
    raise ValueError(f"invalid_label:{lab!r}")


def labels_to_ids(labels: Iterable[object]) -> list[int]:
    """Accept Python/NumPy integers {0,1} and legitimate/phishing strings."""
    return [_coerce_binary_label(lab) for lab in labels]


def _safe_div(num: float, den: float) -> float:
    if den == 0.0:
        return 0.0
    return num / den


def confusion_matrix_2x2(y_true: Sequence[int], y_pred: Sequence[int]) -> list[list[int]]:
    """Rows = true (legit, phish), cols = pred (legit, phish)."""
    cm = [[0, 0], [0, 0]]
    if len(y_true) != len(y_pred):
        raise ValueError("y_true_y_pred_length_mismatch")
    for t, p in zip(y_true, y_pred):
        if t not in (0, 1) or p not in (0, 1):
            raise ValueError(f"invalid_binary_label true={t} pred={p}")
        cm[t][p] += 1
    return cm


def per_class_prf(
    y_true: Sequence[int], y_pred: Sequence[int]
) -> dict[str, dict[str, float | int]]:
    cm = confusion_matrix_2x2(y_true, y_pred)
    result: dict[str, dict[str, float | int]] = {}
    for cid, name in ID_TO_LABEL.items():
        tp = cm[cid][cid]
        fp = cm[1 - cid][cid]
        fn = cm[cid][1 - cid]
        support = cm[cid][0] + cm[cid][1]
        precision = _safe_div(float(tp), float(tp + fp))
        recall = _safe_div(float(tp), float(tp + fn))
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        result[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    return result


def compute_classification_metrics(
    y_true: Sequence[int] | Sequence[str],
    y_pred: Sequence[int] | Sequence[str],
    *,
    scope: str = "VALIDATION",
) -> dict:
    yt = labels_to_ids(y_true)
    yp = labels_to_ids(y_pred)
    if len(yt) != len(yp):
        raise ValueError("y_true_y_pred_length_mismatch")
    n = len(yt)
    cm = confusion_matrix_2x2(yt, yp)
    per = per_class_prf(yt, yp)
    macro_f1 = (float(per["legitimate"]["f1"]) + float(per["phishing"]["f1"])) / 2.0
    accuracy = _safe_div(float(cm[0][0] + cm[1][1]), float(n))
    # FP: legitimate -> phishing; FN: phishing -> legitimate
    fp = cm[0][1]
    fn = cm[1][0]
    return {
        "scope": scope,
        "n": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per,
        "phishing_class_f1": float(per["phishing"]["f1"]),
        "legitimate_class_f1": float(per["legitimate"]["f1"]),
        "confusion_matrix": {
            "order": list(CM_ORDER),
            "matrix": cm,
            "fp_legitimate_to_phishing": fp,
            "fn_phishing_to_legitimate": fn,
        },
        "positive_class": POSITIVE_CLASS_NAME,
        "zero_division_policy": "return_0.0",
        "note": "VALIDATION metrics only; not final test scores."
        if scope == "VALIDATION"
        else f"scope={scope}",
    }


def metrics_from_confusion_matrix(cm: list[list[int]], *, scope: str = "VALIDATION") -> dict:
    """Recompute accuracy / PRF / macro-F1 from a 2x2 confusion matrix."""
    if (
        not isinstance(cm, list)
        or len(cm) != 2
        or any(not isinstance(row, list) or len(row) != 2 for row in cm)
    ):
        raise ValueError("cm_not_2x2")
    matrix: list[list[int]] = []
    for row in cm:
        int_row: list[int] = []
        for x in row:
            if isinstance(x, bool) or not isinstance(x, Integral):
                raise ValueError(f"cm_non_integral:{x!r}")
            xi = int(x)
            if xi < 0:
                raise ValueError(f"cm_negative:{xi}")
            int_row.append(xi)
        matrix.append(int_row)
    n = sum(sum(row) for row in matrix)
    per: dict[str, dict[str, float | int]] = {}
    for cid, name in ID_TO_LABEL.items():
        tp = matrix[cid][cid]
        fp = matrix[1 - cid][cid]
        fn = matrix[cid][1 - cid]
        support = matrix[cid][0] + matrix[cid][1]
        precision = _safe_div(float(tp), float(tp + fp))
        recall = _safe_div(float(tp), float(tp + fn))
        f1 = _safe_div(2.0 * precision * recall, precision + recall)
        per[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }
    macro_f1 = (float(per["legitimate"]["f1"]) + float(per["phishing"]["f1"])) / 2.0
    accuracy = _safe_div(float(matrix[0][0] + matrix[1][1]), float(n))
    return {
        "scope": scope,
        "n": n,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per,
        "phishing_class_f1": float(per["phishing"]["f1"]),
        "legitimate_class_f1": float(per["legitimate"]["f1"]),
        "confusion_matrix": {
            "order": list(CM_ORDER),
            "matrix": matrix,
            "fp_legitimate_to_phishing": matrix[0][1],
            "fn_phishing_to_legitimate": matrix[1][0],
        },
        "positive_class": POSITIVE_CLASS_NAME,
        "zero_division_policy": "return_0.0",
    }


def assert_report_metrics_consistent(report: dict, *, protocol: str | None = None) -> dict:
    """Fail-closed consistency checks for a validation selection report."""
    import math

    issues: list[str] = []
    if not isinstance(report.get("selection"), dict) or "macro_f1" not in (
        report.get("selection") or {}
    ):
        raise ValueError("selection_block_missing")
    if not isinstance(report.get("trials"), list) or not report.get("trials"):
        raise ValueError("trials_missing")
    if not isinstance(report.get("selected_hyperparameters"), dict):
        raise ValueError("selected_hyperparameters_missing")
    vm = report.get("validation_metrics")
    if not isinstance(vm, dict):
        raise ValueError("missing_validation_metrics")
    if not isinstance(vm.get("per_class"), dict) or not vm.get("per_class"):
        raise ValueError("per_class_missing")
    n = vm.get("n")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("invalid_n")
    cm_block = vm.get("confusion_matrix")
    if isinstance(cm_block, dict):
        cm = cm_block.get("matrix")
        order = cm_block.get("order")
        if order is not None and list(order) != ["legitimate", "phishing"]:
            issues.append("cm_order_invalid")
    else:
        cm = cm_block
    if vm.get("positive_class") not in (None, "phishing"):
        issues.append("positive_class_invalid")
    recomputed = metrics_from_confusion_matrix(cm, scope=str(vm.get("scope") or "VALIDATION"))
    if recomputed["n"] != n:
        issues.append(f"cm_sum_ne_n:{recomputed['n']}:{n}")

    def _close(a: object, b: object, eps: float = 1e-12) -> bool:
        if a is None or b is None:
            return False
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(fa) and math.isfinite(fb)):
            return False
        return abs(fa - fb) <= eps

    for key in ("accuracy", "macro_f1", "phishing_class_f1", "legitimate_class_f1"):
        if key not in vm:
            issues.append(f"missing_metric:{key}")
        elif not _close(vm.get(key), recomputed.get(key)):
            issues.append(f"{key}_mismatch")
        elif not (0.0 <= float(vm[key]) <= 1.0):
            issues.append(f"{key}_out_of_range")
    sel_macro = (report.get("selection") or {}).get("macro_f1")
    if not _close(sel_macro, recomputed["macro_f1"]):
        issues.append("selection_macro_f1_mismatch")
    for key, val in list(vm.items()):
        if isinstance(val, float) and not math.isfinite(val):
            issues.append(f"non_finite:{key}")
    per = vm.get("per_class") or {}
    for cname, expected in recomputed["per_class"].items():
        got = per.get(cname)
        if not isinstance(got, dict):
            issues.append(f"per_class_{cname}_missing")
            continue
        for field in ("precision", "recall", "f1", "support", "tp", "fp", "fn"):
            if field not in got:
                issues.append(f"per_class_{cname}_{field}_missing")
            elif field in ("support", "tp", "fp", "fn"):
                if got.get(field) != expected.get(field):
                    issues.append(f"per_class_{cname}_{field}_mismatch")
            elif not _close(got.get(field), expected.get(field)):
                issues.append(f"per_class_{cname}_{field}_mismatch")

    # Selected hyperparameters must identify the winning trial; score must match
    hp = report.get("selected_hyperparameters") or {}
    lr = hp.get("learning_rate")
    trials = report.get("trials") or []
    ok_trials = [
        t
        for t in trials
        if isinstance(t, dict) and t.get("status") in (None, "ok") and "macro_f1" in t
    ]
    if not ok_trials:
        issues.append("no_ok_trials")
    else:
        # Tie-breakers: highest macro_f1 wins (primary)
        best = max(ok_trials, key=lambda t: float(t["macro_f1"]))
        if not _close(sel_macro, best["macro_f1"]):
            issues.append("selected_not_best_trial_macro_f1")
        if lr is not None:
            # Find trial matching selected LR token
            lr_token = None
            try:
                flr = float(lr)
                if abs(flr - 3e-5) < 1e-15:
                    lr_token = "lr3e-05"
                elif abs(flr - 2e-5) < 1e-15:
                    lr_token = "lr2e-05"
            except (TypeError, ValueError):
                lr_token = None
            if lr_token:
                matched = [
                    t
                    for t in ok_trials
                    if lr_token in str(t.get("trial_id") or "")
                ]
                if not matched:
                    issues.append("selected_lr_trial_missing")
                elif not _close(matched[0].get("macro_f1"), sel_macro):
                    issues.append("selected_lr_trial_score_mismatch")

    if issues:
        raise ValueError("metric_consistency_failed:" + ",".join(issues))
    return {"ok": True, "recomputed_macro_f1": recomputed["macro_f1"], "n": n}


def select_best_by_macro_f1(
    candidates: list[dict],
    *,
    macro_f1_key: str = "macro_f1",
    phishing_f1_key: str = "phishing_class_f1",
    complexity_key: str = "complexity",
    c_or_lr_key: str = "c_or_lr",
) -> dict:
    """R6 tie-breakers: macro_f1 → phishing_class_f1 → lower complexity → smaller C/lr."""
    if not candidates:
        raise ValueError("no_candidates")

    def key_fn(c: dict) -> tuple:
        return (
            -float(c[macro_f1_key]),
            -float(c.get(phishing_f1_key, 0.0)),
            float(c.get(complexity_key, 0.0)),
            float(c.get(c_or_lr_key, 0.0)),
        )

    ranked = sorted(candidates, key=key_fn)
    best = ranked[0]
    return {
        "selected": best,
        "tie_breakers": [
            "validation_macro_f1",
            "phishing_class_f1",
            "lower_complexity",
            "smaller_C_or_lr",
        ],
        "note": (
            "phishing_class_f1 is the F1 of the phishing (majority) class; "
            "not a minority-class label."
        ),
    }

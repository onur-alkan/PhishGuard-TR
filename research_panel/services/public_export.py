"""Canonical vs public derived condition schemas (R15).

Canonical JSONL (`FINAL_CONDITIONS_PRIVACY_SAFE.jsonl`) is frozen evidence and
MUST NOT be rewritten. Public release rows are a derived allowlist projection.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Fields actually stored in the canonical privacy-safe JSONL (frozen).
CANONICAL_JSONL_FIELDS = (
    "condition_id",
    "model_id",
    "protocol",
    "method_id",
    "severity",
    "normalization",
    "engine_version",
    "model_artifact_sha256",
    "input_fingerprint",
    "input_fingerprint_v2",
    "scope",
    "n",
    "accuracy",
    "macro_f1",
    "per_class",
    "confusion_matrix",
    "robustness_drop_pp",
    "normalization_gain_pp",
    "reused_from",
    "perturbation_accounting",
)

# Linkage / artifact metadata excluded from public derived export.
CANONICAL_EXCLUDED_FROM_PUBLIC = (
    "model_artifact_sha256",
    "input_fingerprint",
    "input_fingerprint_v2",
    "reused_from",
    "perturbation_accounting",
)

# Public allowlisted derived record fields (API/CSV-facing).
PUBLIC_DERIVED_FIELDS = (
    "condition_id",
    "model_id",
    "protocol",
    "method_id",
    "severity",
    "normalization",
    "engine_version",
    "scope",
    "n",
    "accuracy",
    "macro_f1",
    "per_class",
    "confusion_matrix",
    "robustness_drop_pp",
    "normalization_gain_pp",
    "legitimate_precision",
    "legitimate_recall",
    "legitimate_f1",
    "phishing_precision",
    "phishing_recall",
    "phishing_f1",
    "pr_auc",
    "pr_auc_available",
    "result_mode",
)


def to_public_derived(c: dict) -> dict[str, Any]:
    pc = c.get("per_class") or {}
    leg = pc.get("legitimate") or {}
    phi = pc.get("phishing") or {}
    return {
        "condition_id": c.get("condition_id"),
        "model_id": c.get("model_id"),
        "protocol": c.get("protocol"),
        "method_id": c.get("method_id"),
        "severity": c.get("severity"),
        "normalization": c.get("normalization"),
        "engine_version": c.get("engine_version"),
        "scope": c.get("scope"),
        "n": c.get("n"),
        "accuracy": c.get("accuracy"),
        "macro_f1": c.get("macro_f1"),
        "per_class": c.get("per_class"),
        "confusion_matrix": c.get("confusion_matrix"),
        "robustness_drop_pp": c.get("robustness_drop_pp"),
        "normalization_gain_pp": c.get("normalization_gain_pp"),
        "legitimate_precision": leg.get("precision"),
        "legitimate_recall": leg.get("recall"),
        "legitimate_f1": leg.get("f1"),
        "phishing_precision": phi.get("precision"),
        "phishing_recall": phi.get("recall"),
        "phishing_f1": phi.get("f1"),
        "pr_auc": None,
        "pr_auc_available": False,
        "result_mode": "FROZEN_EXPERIMENT_RESULTS",
    }


def public_derived_fingerprint(rows: list[dict]) -> str:
    ordered = sorted(rows, key=lambda x: x["condition_id"])
    blob = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def schema_docs(*, canonical_fp: str, public_fp: str) -> dict:
    return {
        "canonical_jsonl": {
            "path_rel": "results/final_evaluation_corrected_v2/FINAL_CONDITIONS_PRIVACY_SAFE.jsonl",
            "n": 186,
            "fields": list(CANONICAL_JSONL_FIELDS),
            "content_fingerprint": canonical_fp,
            "note": "Frozen evidence; do not mutate. Includes linkage fields not for public release.",
        },
        "public_derived": {
            "fields": list(PUBLIC_DERIVED_FIELDS),
            "excluded_from_canonical": list(CANONICAL_EXCLUDED_FROM_PUBLIC),
            "content_fingerprint": public_fp,
            "fingerprint_distinct_from_canonical": public_fp != canonical_fp,
            "pr_auc": "always null / pr_auc_available=false (no continuous scores in accepted evidence)",
            "result_mode": "always FROZEN_EXPERIMENT_RESULTS (derived; not stored in canonical JSONL)",
            "note": "Derived allowlist projection for release/API; fingerprint is NOT the canonical fp.",
        },
    }

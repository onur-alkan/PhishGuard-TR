#!/usr/bin/env python3
"""A4 final-gate helpers: accounting refresh, resume gates, tokenizer provenance.

Does not run model inference or mutate Lock A / historical archives.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import a4_condition_integrity as aci
import perturbation_engine as pe
import perturbation_engine_corrected_candidate as pec
import training_common as tc

ENGINE_VERSION = pec.ENGINE_VERSION
MODELS = ("word_tfidf_logreg", "char_tfidf_linearsvc", "berturk")
PROTOCOLS = ("normal", "heldout")
PA_KEYS = ("n_changed", "n_unchanged", "mean_realized_edit_rate", "skipped_edits_sum")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cond_filename(cid: str) -> str:
    return cid.replace("|", "__").replace(":", "_") + ".json"


def accounting_from_meta(meta: dict) -> dict[str, Any]:
    return {
        "n_changed": int(meta["n_changed"]),
        "n_unchanged": int(meta["n_unchanged"]),
        "mean_realized_edit_rate": float(meta["mean_realized_edit_rate"]),
        "skipped_edits_sum": int(meta["skipped_edits_sum"]),
    }


def require_perturbation_accounting(obj: dict[str, Any]) -> dict[str, Any]:
    pa = obj.get("perturbation_accounting")
    if not isinstance(pa, dict):
        raise aci.ConditionIntegrityError("missing_perturbation_accounting")
    for k in PA_KEYS:
        if k not in pa:
            raise aci.ConditionIntegrityError(f"perturbation_accounting_missing:{k}")
    if type(pa["n_changed"]) is not int or isinstance(pa["n_changed"], bool) or pa["n_changed"] < 0:
        raise aci.ConditionIntegrityError("pa_n_changed_invalid")
    if type(pa["n_unchanged"]) is not int or isinstance(pa["n_unchanged"], bool) or pa["n_unchanged"] < 0:
        raise aci.ConditionIntegrityError("pa_n_unchanged_invalid")
    if type(pa["skipped_edits_sum"]) is not int or isinstance(pa["skipped_edits_sum"], bool):
        raise aci.ConditionIntegrityError("pa_skipped_invalid")
    rate = pa["mean_realized_edit_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(float(rate)):
        raise aci.ConditionIntegrityError("pa_mean_rate_non_finite")
    if pa["n_changed"] + pa["n_unchanged"] != int(obj["metrics"]["n"]):
        raise aci.ConditionIntegrityError("pa_count_sum_mismatch_n")
    return pa


def try_load_final_completed(
    path: Path,
    cid: str,
    *,
    expected_model_id: str,
    expected_protocol: str,
    expected_model_sha256: str,
    expected_input_fingerprint: str,
    expected_input_fingerprint_v2: str,
    expected_class_support: tuple[int, int],
    expected_engine_version: str = ENGINE_VERSION,
    expected_tokenizer_artifact_fingerprint: str | None = None,
    expected_final_eval_config_fingerprint: str | None = None,
    identity_clean_macro_f1: float,
    pert_macro_f1_for_gain: float | None = None,
) -> dict | None:
    """FG-03: final-test resume — never skip solely because a JSON file exists."""
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    try:
        if obj.get("condition_id") != cid:
            raise aci.ConditionIntegrityError("condition_id_mismatch")
        if obj.get("engine_version") != expected_engine_version:
            raise aci.ConditionIntegrityError("engine_version_mismatch")
        if obj.get("protocol") != expected_protocol or obj.get("model_id") != expected_model_id:
            raise aci.ConditionIntegrityError("model_protocol_mismatch")
        # Derived metrics must be present and checked against mandatory references.
        has_method = bool(obj.get("method_id"))
        has_norm = obj.get("normalization") is not None
        if has_method and not has_norm:
            if "robustness_drop_pp" not in obj or obj["robustness_drop_pp"] is None:
                raise aci.ConditionIntegrityError("missing_robustness_drop_pp")
        if has_method and has_norm:
            if "normalization_gain_pp" not in obj or obj["normalization_gain_pp"] is None:
                raise aci.ConditionIntegrityError("missing_normalization_gain_pp")
            if pert_macro_f1_for_gain is None:
                raise aci.ConditionIntegrityError("pert_macro_f1_for_gain_required")
        aci.validate_condition_record(
            obj,
            expected_condition_id=cid,
            expected_protocol=expected_protocol,
            expected_model_id=expected_model_id,
            expected_model_sha256=expected_model_sha256,
            expected_input_fingerprint=expected_input_fingerprint,
            expected_input_fingerprint_v2=expected_input_fingerprint_v2,
            expected_class_support=expected_class_support,
            require_model_sha=True,
            require_input_fingerprint=True,
            identity_clean_macro_f1=identity_clean_macro_f1,
            pert_macro_f1_for_gain=pert_macro_f1_for_gain,
            expected_scope="FINAL_TEST",
        )
        if expected_tokenizer_artifact_fingerprint is not None:
            tok = (obj.get("inference_settings") or {}).get("tokenizer_artifact_fingerprint")
            if tok != expected_tokenizer_artifact_fingerprint:
                raise aci.ConditionIntegrityError("tokenizer_artifact_fingerprint_mismatch")
        if expected_final_eval_config_fingerprint is not None:
            if obj.get("final_evaluation_config_fingerprint") != expected_final_eval_config_fingerprint:
                raise aci.ConditionIntegrityError("final_eval_config_fingerprint_mismatch")
        if has_method and not has_norm:
            require_perturbation_accounting(obj)
    except aci.ConditionIntegrityError:
        return None
    return obj


def try_load_completed_strict(
    path: Path,
    cid: str,
    *,
    expected_engine_version: str = ENGINE_VERSION,
    expected_model_sha256: str | None = None,
    expected_input_fingerprint: str | None = None,
    expected_input_fingerprint_v2: str | None = None,
    expected_class_support: tuple[int, int] | None = None,
    require_reevaluation: bool = True,
    require_accounting_for_r10: bool = True,
) -> dict | None:
    """Strict resume loader: reject incomplete / inconsistent staging payloads."""
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    try:
        if obj.get("condition_id") != cid:
            return None
        if obj.get("engine_version") != expected_engine_version:
            return None
        if require_reevaluation and not obj.get("reevaluation"):
            return None
        aci.validate_condition_record(
            obj,
            expected_condition_id=cid,
            expected_model_sha256=expected_model_sha256,
            expected_input_fingerprint=expected_input_fingerprint,
            expected_input_fingerprint_v2=expected_input_fingerprint_v2,
            expected_class_support=expected_class_support,
            require_model_sha=True,
            require_input_fingerprint=True,
        )
        # Provenance required for corrected reevaluation records.
        if not isinstance(obj.get("model_artifact_sha256"), str):
            raise aci.ConditionIntegrityError("missing_model_artifact_sha256")
        if not isinstance(obj.get("input_fingerprint"), str):
            raise aci.ConditionIntegrityError("missing_input_fingerprint")
        if not isinstance(obj.get("input_fingerprint_v2"), str):
            raise aci.ConditionIntegrityError("missing_input_fingerprint_v2")
        if obj.get("method_id") and obj.get("normalization") is None and require_accounting_for_r10:
            require_perturbation_accounting(obj)
    except aci.ConditionIntegrityError:
        return None
    return obj


def tokenizer_artifact_fingerprint(tokenizer_dir: Path | None, *, checkpoint_id: str, max_len: int) -> dict:
    """Hash local tokenizer artifacts when present; always include config binding."""
    config_fp = sha256_bytes(
        json.dumps(
            {"checkpoint": checkpoint_id, "max_len": max_len, "local_files_only": True},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    files: dict[str, str] = {}
    combined = hashlib.sha256()
    wanted = {
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
        "merges.txt",
    }
    if tokenizer_dir is not None and tokenizer_dir.is_dir():
        for p in sorted(tokenizer_dir.iterdir(), key=lambda x: x.name):
            if not p.is_file():
                continue
            if p.name not in wanted and p.suffix.lower() not in {".json", ".txt", ".model"}:
                continue
            digest = sha256_file(p)
            files[p.name] = digest
            combined.update(p.name.encode())
            combined.update(b":")
            combined.update(digest.encode())
            combined.update(b"\n")
    artifact_fp = combined.hexdigest() if files else None
    return {
        "tokenizer_config_fingerprint": config_fp,
        "tokenizer_artifact_fingerprint": artifact_fp,
        "tokenizer_artifact_files": files,
        "tokenizer_artifacts_available": bool(files),
        "tokenizer_revision_pinned": False,
        "note": (
            "Config fingerprint is always present. Artifact file hashes are recorded "
            "when a local tokenizer directory is available; historical caches did not "
            "embed these hashes."
        ),
    }


def find_hf_tokenizer_dir(checkpoint_id: str, cache_root: Path | None = None) -> Path | None:
    """Best-effort locate a local HF snapshot for checkpoint_id."""
    import os

    roots: list[Path] = []
    if cache_root is not None:
        roots.append(cache_root)
    hf = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hf:
        roots.append(Path(hf))
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    slug = "models--" + checkpoint_id.replace("/", "--")
    for root in roots:
        base = root / "hub" / slug if (root / "hub").is_dir() else root / slug
        if not base.is_dir():
            # sometimes root IS hub
            cand = root / slug
            base = cand if cand.is_dir() else base
        snaps = base / "snapshots"
        if snaps.is_dir():
            subs = sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
            for s in subs:
                if (s / "tokenizer_config.json").is_file() or (s / "vocab.txt").is_file():
                    return s
    return None


def recompute_case_change_accounting(
    *,
    protocol: str,
    severity: str,
    examples: list,
    design: dict,
) -> dict[str, Any]:
    n_changed = 0
    rates: list[float] = []
    skipped = 0
    n_text_diff_vs_hist = 0
    for ex in examples:
        rid = int(ex.record_id)
        _m, _d, rng_h = pe.seed_material(protocol, "case_change", severity, rid)
        _m2, _d2, rng_c = pe.seed_material(protocol, "case_change", severity, rid)
        th, _ah = pe.apply_case_change(ex.text, severity, rng_h, design)
        tc, ac = pec.apply_case_change_corrected(ex.text, severity, rng_c, design)
        if th != tc:
            n_text_diff_vs_hist += 1
        n_changed += int(ac.get("n_changed", 0))
        rates.append(float(ac.get("realized_edit_rate", 0.0)))
        skipped += int(ac.get("skipped_edits", 0))
    if n_text_diff_vs_hist:
        raise RuntimeError(
            f"case_change_text_changed_vs_historical:{protocol}|{severity}|diffs={n_text_diff_vs_hist}"
        )
    return {
        "n_changed": n_changed,
        "n_unchanged": len(examples) - n_changed,
        "mean_realized_edit_rate": (sum(rates) / len(rates)) if rates else 0.0,
        "skipped_edits_sum": skipped,
        "engine_version": ENGINE_VERSION,
        "accounting_refresh": "corrected_candidate_v2_case_change",
        "text_identical_to_historical_engine": True,
    }


def metrics_fingerprint(obj: dict) -> str:
    m = obj["metrics"]
    blob = {
        "macro_f1": m["macro_f1"],
        "accuracy": m["accuracy"],
        "n": m["n"],
        "cm": m["confusion_matrix"]["matrix"],
        "per_class": m["per_class"],
    }
    return sha256_bytes(
        json.dumps(blob, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    )


def condition_set_fingerprint(cond_dir: Path) -> str:
    rows = []
    for p in sorted(cond_dir.glob("*.json")):
        o = json.loads(p.read_text(encoding="utf-8"))
        rows.append(
            {
                "condition_id": o["condition_id"],
                "metrics_fp": metrics_fingerprint(o),
                "model_artifact_sha256": o.get("model_artifact_sha256"),
                "input_fingerprint": o.get("input_fingerprint"),
                "input_fingerprint_v2": o.get("input_fingerprint_v2"),
                "engine_version": o.get("engine_version"),
                "perturbation_accounting": o.get("perturbation_accounting"),
            }
        )
    return sha256_bytes(
        json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    )


def engine_source_sha256(root: Path) -> str:
    return sha256_file(root / "src" / "perturbation_engine_corrected_candidate.py")

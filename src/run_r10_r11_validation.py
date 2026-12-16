#!/usr/bin/env python3
"""R10-V + R11-V validation robustness and normalization selection runner.

No training, no Lock B, no final test. Models loaded sequentially.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import experiment_data as ed  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine as pe  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402
import r9_berturk as r9  # noqa: E402
import test_time_normalization as ttn  # noqa: E402
import thermal_guard as thg  # noqa: E402
import training_common as tc  # noqa: E402
import training_metrics as tm  # noqa: E402

OUT = ROOT / "results" / "r10_r11_validation"
CACHE = OUT / "cache"
COND = OUT / "conditions"
PERT = OUT / "perturbed"
FIGS = OUT / "figures"
RUNNER_LOCK = OUT / "runner.lock"
THERMAL_LOG = OUT / "thermal_guard_log.jsonl"

_THERMAL: thg.ThermalGuard | None = None


def get_thermal() -> thg.ThermalGuard:
    global _THERMAL
    if _THERMAL is None:
        _THERMAL = thg.ThermalGuard(
            log_fn=lambda m: progress(m) if m else None,
        )
    return _THERMAL


def thermal_boundary_tick(*, where: str, force: bool = False) -> None:
    """Poll thermal policy; auto-wait for cooldown or raise if blocked."""
    guard = get_thermal()
    # Condition boundaries force a fresh sample; batch ticks respect 10s cadence.
    decision = guard.check_batch_boundary(force=force or where.startswith("condition:"))
    if decision.action in ("continue", "warn"):
        # WARN is logged once inside ThermalGuard; avoid per-batch spam here.
        return
    progress(f"THERMAL_EVENT@{where} action={decision.action} reason={decision.reason}")
    # Stop GPU work: wait for cool then continue, or BLOCKED
    result = guard.auto_handle_boundary(decision)
    if result == "continue":
        _atomic_json(OUT / "thermal_last_event.json", guard.snapshot())
        return
    if result == "blocked":
        _atomic_json(
            OUT / "thermal_blocked.json",
            {"status": "BLOCKED", "where": where, "snapshot": guard.snapshot()},
        )
        raise thg.ThermalPolicyError(f"thermal_resume_loop_blocked@{where}")
    # paused without cool — treat as cooperative pause
    _atomic_json(
        OUT / "PAUSE_STATUS.json",
        {
            "status": "PAUSED_FOR_COOLDOWN",
            "reason": decision.reason,
            "where": where,
            "temp_c": decision.celsius,
            "paused_at_utc": tc.utc_now(),
            "snapshot": guard.snapshot(),
        },
    )
    (OUT / "PAUSE_REQUESTED.json").write_text(
        json.dumps(
            {
                "status": "PAUSE_REQUESTED",
                "reason": decision.reason,
                "from": "thermal_guard",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    raise SystemExit(75)

MODEL_KEYS = [
    ("word_tfidf_logreg", "normal"),
    ("word_tfidf_logreg", "heldout"),
    ("char_tfidf_linearsvc", "normal"),
    ("char_tfidf_linearsvc", "heldout"),
    ("berturk", "normal"),
    ("berturk", "heldout"),
]

METHODS = list(pe.METHOD_IDS)
SEVERITIES = list(pe.SEVERITIES)


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(path, obj)


def recheck_fingerprints() -> dict:
    fps = json.loads(
        (ROOT / "results/r7_r9/a3_artifact_fingerprints.json").read_text(encoding="utf-8")
    )
    sr_map = {
        "word_tfidf_logreg_normal": "results/r7_r9/word_tfidf_logreg/normal/selection_report.json",
        "word_tfidf_logreg_heldout": "results/r7_r9/word_tfidf_logreg/heldout/selection_report.json",
        "char_tfidf_linearsvc_normal": "results/r7_r9/char_tfidf_linearsvc/normal/selection_report.json",
        "char_tfidf_linearsvc_heldout": "results/r7_r9/char_tfidf_linearsvc/heldout/selection_report.json",
        "berturk_normal": "results/r7_r9/berturk/colab_normal/selection_report.json",
        "berturk_heldout": "results/r7_r9/berturk/colab_heldout/selection_report.json",
    }
    checks = []
    all_ok = True
    for key, meta in fps.items():
        p = ROOT / Path(meta["path"])
        dig = tc.sha256_file(p)
        sz = p.stat().st_size
        hs = tc.sha256_file(ROOT / sr_map[key])
        ok = dig == meta["sha256"] and sz == meta["bytes"] and hs == meta["selection_report_sha256"]
        all_ok = all_ok and ok
        checks.append(
            {
                "key": key,
                "match": ok,
                "ckpt_match": dig == meta["sha256"],
                "bytes_match": sz == meta["bytes"],
                "selection_report_match": hs == meta["selection_report_sha256"],
            }
        )
    out = {"all_ok": all_ok, "checks": checks, "checked_at_utc": tc.utc_now()}
    _atomic_json(OUT / "model_fingerprint_recheck.json", out)
    return out


def load_validation(protocol: str) -> tuple[list, list[str], list[int], list[int]]:
    data = ed.load_partition_examples(
        protocol,
        ["validation"],
        root=ROOT,
        purpose="robustness_validation_selection",
    )
    ex = data["validation"]
    texts, labels = ed.texts_and_labels(ex)
    ids = [int(e.record_id) for e in ex]
    return ex, texts, labels, ids


def text_fp(texts: list[str]) -> str:
    """Historical corpus fingerprint (newline-joined). Kept for existing conditions.

    Ambiguous if a text itself contains newlines. New writes also store
    ``input_fingerprint_v2`` via ``text_fp_v2`` without invalidating history.
    """
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def text_fp_v2(texts: list[str]) -> str:
    """Unambiguous versioned fingerprint: length-prefixed UTF-8 segments."""
    parts: list[bytes] = [b"v2"]
    for t in texts:
        raw = t.encode("utf-8")
        parts.append(str(len(raw)).encode("ascii"))
        parts.append(b":")
        parts.append(raw)
        parts.append(b"|")
    return hashlib.sha256(b"".join(parts)).hexdigest()


def robustness_drop_pp(clean_f1: float, pert_f1: float) -> float:
    return 100.0 * (clean_f1 - pert_f1)


def normalization_gain_pp(norm_f1: float, pert_f1: float) -> float:
    return 100.0 * (norm_f1 - pert_f1)


# -------------------- classic models --------------------


def load_classic(model_id: str, protocol: str):
    import joblib

    path = (
        ROOT
        / "experiments"
        / "r7_r9"
        / "local"
        / model_id
        / protocol
        / "best_pipeline.joblib"
    )
    pipe = joblib.load(path)
    return pipe, path, tc.sha256_file(path)


def predict_classic(pipe, texts: list[str]) -> tuple[list[int], float]:
    t0 = time.perf_counter()
    pred = pipe.predict(texts)
    secs = time.perf_counter() - t0
    out = [int(x) for x in pred]
    return out, secs


# -------------------- BERTurk --------------------


def berturk_paths(protocol: str) -> Path:
    return (
        ROOT
        / "experiments"
        / "r7_r9"
        / "local"
        / "berturk"
        / f"colab_{protocol}"
        / "best_model.pt"
    )


def load_berturk(protocol: str, device, *, use_fp16: bool):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ckpt = berturk_paths(protocol)
    obj = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = obj["model_state"]
    del obj
    model = AutoModelForSequenceClassification.from_pretrained(
        r9.CHECKPOINT, num_labels=2, local_files_only=True
    )
    model.load_state_dict(state)
    del state
    model.to(device)
    model.eval()
    tok = AutoTokenizer.from_pretrained(r9.CHECKPOINT, local_files_only=True)
    return model, tok, tc.sha256_file(ckpt)


def predict_berturk(
    model,
    tok,
    texts: list[str],
    labels_dummy: list[int],
    device,
    *,
    batch_size: int,
    max_len: int,
    use_fp16: bool,
    thermal: bool = True,
) -> tuple[list[int], float, dict]:
    import torch

    preds: list[int] = []
    t0 = time.perf_counter()
    peak_alloc = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    # Fixed-length batches: better GPU utilization than dynamic padding on MX550.
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            if thermal and device.type == "cuda":
                # Pre-batch gate: do not start new GPU work if policy says stop.
                thermal_boundary_tick(where=f"pre_batch_{i}")
            chunk = texts[i : i + batch_size]
            enc = tok(
                chunk,
                padding="max_length",
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            if use_fp16 and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(**enc).logits
            else:
                logits = model(**enc).logits
            if device.type == "cuda":
                torch.cuda.synchronize()
            pred = logits.argmax(dim=-1)
            preds.extend(pred.detach().cpu().tolist())
            del logits, pred, enc
            if thermal and device.type == "cuda":
                thermal_boundary_tick(where=f"post_batch_{i}")
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_alloc = int(torch.cuda.max_memory_allocated(0))
    secs = time.perf_counter() - t0
    return preds, secs, {"peak_vram_allocated_bytes": peak_alloc}


def _json_load_reject_duplicate_keys(raw_text: str) -> Any:
    """Reject duplicate JSON keys before dict conversion (A4-07)."""

    def _hook(pairs: list[tuple[str, Any]]) -> dict:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate_json_key:{k}")
            out[k] = v
        return out

    return json.loads(raw_text, object_pairs_hook=_hook)


FINAL_PRED_CACHE_BINDING_SCHEMA = "berturk_final_pred_cache_binding_v1"
FINAL_PRED_CACHE_REQUIRED_FIELDS: dict[str, type | tuple[type, ...]] = {
    "schema": str,
    "scope": str,
    "checkpoint_sha256": str,
    "protocol": str,
    "tokenizer_config_fingerprint": str,
    "tokenizer_artifact_fingerprint": str,
    "final_evaluation_config_fingerprint": str,
    "engine_version": str,
    "max_seq_length": int,
    "padding": str,
    "truncation": bool,
    "fp16": bool,
    "batch_size": int,
    "device": str,
    "tokenizer_revision_pinned": bool,
}


def validate_final_pred_cache_binding(binding: object) -> dict:
    """Reject empty/incomplete/malformed final PredCache bindings before consume."""
    if not isinstance(binding, dict) or not binding:
        raise ValueError("final_cache_binding_empty_or_not_dict")
    missing = [k for k in FINAL_PRED_CACHE_REQUIRED_FIELDS if k not in binding]
    if missing:
        raise ValueError(f"final_cache_binding_incomplete:{','.join(missing)}")
    extra = [k for k in binding if k not in FINAL_PRED_CACHE_REQUIRED_FIELDS]
    if extra:
        raise ValueError(f"final_cache_binding_unexpected_keys:{','.join(sorted(extra))}")
    for key, typ in FINAL_PRED_CACHE_REQUIRED_FIELDS.items():
        val = binding[key]
        if typ is bool:
            if type(val) is not bool:
                raise ValueError(f"final_cache_binding_bad_type:{key}")
        elif typ is int:
            if type(val) is not int or isinstance(val, bool):
                raise ValueError(f"final_cache_binding_bad_type:{key}")
        elif not isinstance(val, typ):
            raise ValueError(f"final_cache_binding_bad_type:{key}")
    if binding["schema"] != FINAL_PRED_CACHE_BINDING_SCHEMA:
        raise ValueError("final_cache_binding_schema_invalid")
    if binding["scope"] != "FINAL_TEST":
        raise ValueError("final_cache_binding_scope_not_FINAL_TEST")
    for hk in (
        "checkpoint_sha256",
        "tokenizer_config_fingerprint",
        "tokenizer_artifact_fingerprint",
        "final_evaluation_config_fingerprint",
    ):
        v = binding[hk]
        if not isinstance(v, str) or len(v) != 64 or any(
            c not in "0123456789abcdefABCDEF" for c in v
        ):
            raise ValueError(f"final_cache_binding_bad_hash:{hk}")
        if v == "0" * 64:
            raise ValueError(f"final_cache_binding_all_zero_hash:{hk}")
    if binding["protocol"] not in ("normal", "heldout"):
        raise ValueError("final_cache_binding_protocol_invalid")
    if binding["engine_version"] != pec.ENGINE_VERSION:
        raise ValueError("final_cache_binding_engine_mismatch")
    if binding["max_seq_length"] <= 0 or binding["batch_size"] <= 0:
        raise ValueError("final_cache_binding_nonpositive_numeric")
    if binding["device"] not in ("cpu", "cuda"):
        raise ValueError("final_cache_binding_device_invalid")
    return binding


class PredCache:
    """Compact prediction cache: text sha -> pred.

    Historical files without cache_binding are marked legacy and left semantically
    intact; new saves may attach binding metadata without claiming historical
    provenance was proven.
    """

    def __init__(
        self,
        path: Path,
        *,
        binding: dict | None = None,
        require_complete_binding: bool = False,
        forbid_historical_namespace: bool = False,
    ) -> None:
        self.path = path
        self.text_pred: dict[str, int] = {}
        self.binding = binding
        self.legacy = False
        self.require_complete_binding = require_complete_binding
        hist_root = CACHE.resolve()
        try:
            under_hist = path.resolve().is_relative_to(hist_root)
        except AttributeError:
            under_hist = str(path.resolve()).startswith(str(hist_root))
        if forbid_historical_namespace and under_hist:
            raise ValueError("final_cache_forbids_historical_namespace")
        if require_complete_binding:
            if binding is None:
                raise ValueError("final_cache_requires_binding")
            # Reject empty/incomplete requested binding before any consume.
            validate_final_pred_cache_binding(binding)
            if path.is_file():
                raw_probe = _json_load_reject_duplicate_keys(path.read_text(encoding="utf-8"))
                if not isinstance(raw_probe, dict):
                    raise ValueError("cache_root_not_dict")
                # Reject missing/empty/incomplete binding BEFORE consuming predictions.
                probe_b = raw_probe.get("cache_binding")
                if not isinstance(probe_b, dict):
                    raise ValueError("final_cache_missing_binding")
                validate_final_pred_cache_binding(probe_b)
                if probe_b != binding:
                    keys = sorted(set(probe_b) | set(binding))
                    bad = next((k for k in keys if probe_b.get(k) != binding.get(k)), "<set>")
                    raise ValueError(f"cache_binding_mismatch:{bad}")
        if path.is_file():
            raw = _json_load_reject_duplicate_keys(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("cache_root_not_dict")
            tp = raw.get("text_pred")
            if not isinstance(tp, dict):
                raise ValueError("text_pred_not_dict")
            # Reject duplicate prediction conflicts and invalid types strictly
            cleaned: dict[str, int] = {}
            for k, v in tp.items():
                if not isinstance(k, str) or len(k) != 64:
                    raise ValueError(f"bad_cache_key:{k!r}")
                if any(c not in "0123456789abcdefABCDEF" for c in k):
                    raise ValueError(f"non_hex_cache_key:{k!r}")
                if k != k.lower():
                    # normalize only after validating hex; store lowercase
                    k_norm = k.lower()
                else:
                    k_norm = k
                if type(v) is not int or isinstance(v, bool) or v not in (0, 1):
                    raise ValueError(f"bad_cache_pred:{k}:{v!r}")
                if k_norm in cleaned and cleaned[k_norm] != v:
                    raise ValueError(f"conflicting_cache_pred:{k_norm}")
                cleaned[k_norm] = v
            self.text_pred = cleaned
            self.legacy = not isinstance(raw.get("cache_binding"), dict)
            if isinstance(raw.get("cache_binding"), dict) and binding is not None:
                # Corrected/versioned/final caches: require complete binding equality.
                prev = raw["cache_binding"]
                if require_complete_binding:
                    validate_final_pred_cache_binding(prev)
                if prev != binding:
                    keys = sorted(set(prev) | set(binding))
                    bad = next((k for k in keys if prev.get(k) != binding.get(k)), "<set>")
                    raise ValueError(f"cache_binding_mismatch:{bad}")
            elif require_complete_binding:
                # Defensive: should have been caught above.
                raise ValueError("final_cache_missing_binding")

    def save(self) -> None:
        hist_root = CACHE.resolve()
        try:
            under_hist = self.path.resolve().is_relative_to(hist_root)
        except AttributeError:
            under_hist = str(self.path.resolve()).startswith(str(hist_root))
        tmp = self.path.with_suffix(".json.tmp")
        # Historical namespace: never promote legacy entries with binding metadata.
        if under_hist:
            payload = {"text_pred": self.text_pred}
            tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
            tmp.replace(self.path)
            return
        # Versioned/corrected/final namespace: require full binding equality.
        if self.binding is None:
            raise RuntimeError("versioned_cache_requires_binding")
        if self.require_complete_binding:
            validate_final_pred_cache_binding(self.binding)
        if self.path.is_file():
            prev = _json_load_reject_duplicate_keys(self.path.read_text(encoding="utf-8"))
            prev_b = prev.get("cache_binding")
            if not isinstance(prev_b, dict) or prev_b != self.binding:
                raise RuntimeError("cache_binding_equality_failed_on_save")
            if self.require_complete_binding:
                validate_final_pred_cache_binding(prev_b)
        payload = {
            "text_pred": self.text_pred,
            "cache_binding": self.binding,
            "legacy_entries_may_predate_binding": False,
        }
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp.replace(self.path)

    @staticmethod
    def thash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def lookup_many(self, texts: list[str]) -> tuple[list[int | None], list[int]]:
        preds: list[int | None] = []
        missing: list[int] = []
        for i, t in enumerate(texts):
            h = self.thash(t)
            if h in self.text_pred:
                preds.append(self.text_pred[h])
            else:
                preds.append(None)
                missing.append(i)
        return preds, missing

    def store_many(self, texts: list[str], preds: list[int]) -> None:
        if len(texts) != len(preds):
            raise ValueError("store_many_length_mismatch")
        for t, p in zip(texts, preds):
            if type(p) is not int or isinstance(p, bool) or p not in (0, 1):
                raise ValueError(f"invalid_prediction:{p!r}")
            h = self.thash(t)
            if h in self.text_pred and self.text_pred[h] != int(p):
                raise ValueError(f"conflicting_write:{h}")
            self.text_pred[h] = int(p)


def metrics_bundle(y_true: list[int], y_pred: list[int], *, inference_seconds: float) -> dict:
    m = tm.compute_classification_metrics(y_true, y_pred, scope="VALIDATION")
    m["inference_seconds"] = inference_seconds
    m["final_test_used"] = False
    return m


# -------------------- pilot --------------------


def run_inference_pilot() -> dict:
    import torch
    import logging

    logging.getLogger("transformers").setLevel(logging.ERROR)
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    pilot_path = OUT / "environment_and_inference_pilot.json"
    # Re-pilot when force flag present or file missing.
    force = (OUT / "FORCE_REPILOT").is_file()
    if pilot_path.is_file() and not force:
        prev = json.loads(pilot_path.read_text(encoding="utf-8"))
        if prev.get("selected"):
            progress(f"reuse pilot selected={prev['selected']}")
            return prev

    tc.assert_disk_headroom(root=ROOT, upcoming_write_bytes=200 * 1024 * 1024)
    ex, texts, labels, _ = load_validation("normal")
    sample = texts[:64]
    sample_y = labels[:64]
    report = {
        "stage": "R10_V_INFERENCE_PILOT",
        "n_sample": len(sample),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "trials": [],
        "selected": None,
        "pretrained_revision_status": json.loads(
            (ROOT / "results/r7_r9/a3_pretrained_revision_probe.json").read_text(
                encoding="utf-8"
            )
        ).get("status"),
    }
    device_cpu = torch.device("cpu")
    model, tok, sha = load_berturk("normal", device_cpu, use_fp16=False)
    # baseline CPU preds for consistency
    base_preds, base_s, _ = predict_berturk(
        model, tok, sample, sample_y, device_cpu, batch_size=4, max_len=128, use_fp16=False
    )
    report["cpu_fp32_baseline_seconds"] = base_s
    report["cpu_fp32_samples_per_sec"] = len(sample) / max(base_s, 1e-9)

    configs = [
        {"device": "cpu", "fp16": False, "batch_size": 4},
        {"device": "cpu", "fp16": False, "batch_size": 8},
    ]
    if torch.cuda.is_available():
        configs.extend(
            [
                {"device": "cuda", "fp16": False, "batch_size": 2},
                {"device": "cuda", "fp16": False, "batch_size": 4},
                {"device": "cuda", "fp16": False, "batch_size": 8},
                {"device": "cuda", "fp16": False, "batch_size": 12},
                {"device": "cuda", "fp16": True, "batch_size": 2},
                {"device": "cuda", "fp16": True, "batch_size": 4},
                {"device": "cuda", "fp16": True, "batch_size": 8},
                {"device": "cuda", "fp16": True, "batch_size": 16},
            ]
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best = None
    for cfg in configs:
        trial: dict[str, Any] = dict(cfg)
        try:
            if cfg["device"] == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            device = torch.device(cfg["device"])
            model, tok, _ = load_berturk("normal", device, use_fp16=cfg["fp16"])
            rss0 = tc.rss_bytes() or 0
            preds, secs, mem = predict_berturk(
                model,
                tok,
                sample,
                sample_y,
                device,
                batch_size=cfg["batch_size"],
                max_len=128,
                use_fp16=cfg["fp16"],
            )
            rss1 = tc.rss_bytes() or 0
            consistent = preds == base_preds
            sps = len(sample) / max(secs, 1e-9)
            trial.update(
                {
                    "ok": True,
                    "seconds": secs,
                    "samples_per_sec": sps,
                    "peak_rss_delta_bytes": max(0, rss1 - rss0),
                    "peak_vram_allocated_bytes": mem.get("peak_vram_allocated_bytes"),
                    "prediction_consistency_vs_cpu_fp32": consistent,
                    "n_mismatch": sum(1 for a, b in zip(preds, base_preds) if a != b),
                }
            )
            # scientific consistency: require exact match to CPU FP32 on pilot sample
            if consistent:
                score = sps
                if best is None or score > best["samples_per_sec"]:
                    best = {**cfg, "samples_per_sec": sps, "seconds": secs}
            del model, tok
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            trial["ok"] = False
            trial["error"] = f"{type(exc).__name__}:{exc}"
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        report["trials"].append(trial)

    if best is None:
        best = {"device": "cpu", "fp16": False, "batch_size": 4, "samples_per_sec": report["cpu_fp32_samples_per_sec"]}
    report["selected"] = best
    # ETA: unique inputs ≈ 2 protocols * (1 clean + 15 pert) * n_val for berturk without cache reuse
    # with text cache, estimate unique ≈ clean + changed fraction * 15 * n
    n_norm = 2746
    n_hold = 2949
    sps = float(best["samples_per_sec"])
    # rough unique multiplier 8x average across methods (many unchanged)
    uniq_factor = 8.0
    est_bert = ((n_norm + n_hold) * uniq_factor) / max(sps, 1e-9)
    report["eta_seconds_berturk_r10v_approx"] = est_bert
    report["eta_hours_berturk_r10v_approx"] = est_bert / 3600.0
    report["disk_free_bytes"] = tc.disk_free_bytes(ROOT)
    report["recorded_at_utc"] = tc.utc_now()
    _atomic_json(OUT / "environment_and_inference_pilot.json", report)
    force_flag = OUT / "FORCE_REPILOT"
    if force_flag.is_file():
        force_flag.unlink()
    return report


# -------------------- perturbations --------------------


def ensure_perturbations(protocol: str, examples) -> dict[str, dict]:
    design = pe.load_design(ROOT)
    out: dict[str, dict] = {}
    for method in METHODS:
        for sev in SEVERITIES:
            key = f"{protocol}|{method}|{sev}"
            path = PERT / f"{protocol}__{method}__{sev}.json"
            meta_path = PERT / f"{protocol}__{method}__{sev}.meta.json"
            if meta_path.is_file() and path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                # load texts lazily via meta + rows file
                payload = json.loads(path.read_text(encoding="utf-8"))
                out[key] = payload
                continue
            payload = pe.perturb_partition(
                examples,
                protocol=protocol,
                method_id=method,
                severity=sev,
                design=design,
            )
            # store without original_text duplication in accounting file
            store = {
                "protocol": payload["protocol"],
                "method_id": payload["method_id"],
                "severity": payload["severity"],
                "global_seed": payload["global_seed"],
                "n": payload["n"],
                "n_candidates_sum": payload["n_candidates_sum"],
                "n_changed": payload["n_changed"],
                "n_unchanged": payload["n_unchanged"],
                "skipped_edits_sum": payload["skipped_edits_sum"],
                "mean_realized_edit_rate": payload["mean_realized_edit_rate"],
                "input_fingerprint": payload["input_fingerprint"],
                "seed_mechanism": payload["seed_mechanism"],
                "texts": payload["texts"],
                "labels": payload["labels"],
                "record_ids": [r["record_id"] for r in payload["rows"]],
                "accounting_rows": payload["accounting_rows"],
            }
            _atomic_json(path, store)
            meta = {k: store[k] for k in store if k not in ("texts", "labels", "accounting_rows")}
            _atomic_json(meta_path, meta)
            out[key] = store
            print(
                f"[pert] {key} changed={store['n_changed']} unchanged={store['n_unchanged']}",
                flush=True,
            )
    return out


# -------------------- condition eval --------------------


def condition_id(model_id: str, protocol: str, method: str | None, severity: str | None, norm: str | None) -> str:
    if method is None:
        base = f"{model_id}|{protocol}|clean"
    else:
        base = f"{model_id}|{protocol}|{method}|{severity}"
    if norm:
        base += f"|norm:{norm}"
    return base


def condition_path(cid: str) -> Path:
    safe = cid.replace("|", "__").replace(":", "_")
    return COND / f"{safe}.json"


def save_condition(cid: str, payload: dict) -> None:
    _atomic_json(condition_path(cid), payload)


def ensure_locked_normalization_registry() -> dict:
    """A4-09: do not silently replace an existing locked candidate registry."""
    import a4_condition_integrity as aci

    path = OUT / "validation_normalization_candidates.json"
    expected = ttn.locked_registry()
    expected_fp = expected["registry_sha256"]
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        try:
            aci.validate_normalization_registry(
                existing, expected_fingerprint=expected_fp
            )
        except aci.ConditionIntegrityError as exc:
            raise SystemExit(f"BLOCKED: normalization_registry:{exc}") from exc
        # Preserve existing file (including any historical preregistration metadata).
        return existing
    _atomic_json(path, expected)
    return expected


def load_condition(
    cid: str,
    *,
    expected_protocol: str | None = None,
    expected_model_id: str | None = None,
    expected_n: int | None = None,
    expected_model_sha256: str | None = None,
    require_model_sha: bool = False,
    require_input_fingerprint: bool = True,
    identity_clean_macro_f1: float | None = None,
    pert_macro_f1_for_gain: float | None = None,
) -> dict | None:
    """Load condition JSON with fail-closed integrity checks (A4-06)."""
    import a4_condition_integrity as aci

    p = condition_path(cid)
    if not p.is_file():
        return None
    obj = json.loads(p.read_text(encoding="utf-8"))
    parsed = aci.parse_condition_id(cid)
    # Connect expectations to condition_id + caller overrides (runner call sites).
    exp_proto = expected_protocol if expected_protocol is not None else parsed["protocol"]
    exp_model = expected_model_id if expected_model_id is not None else parsed["model_id"]
    aci.validate_condition_record(
        obj,
        expected_condition_id=cid,
        expected_protocol=exp_proto,
        expected_model_id=exp_model,
        expected_n=expected_n,
        expected_model_sha256=expected_model_sha256,
        require_model_sha=require_model_sha,
        require_input_fingerprint=require_input_fingerprint,
        identity_clean_macro_f1=identity_clean_macro_f1,
        pert_macro_f1_for_gain=pert_macro_f1_for_gain,
    )
    return obj


def progress(msg: str) -> None:
    free = tc.disk_free_bytes(ROOT)
    rss = tc.rss_bytes()
    print(
        f"[{tc.utc_now()}] {msg} | disk_free_GiB={free/2**30:.2f} rss_GiB={(rss or 0)/2**30:.2f}",
        flush=True,
    )


def check_pause_requested(*, boundary: str) -> None:
    """Cooperative pause at condition boundaries (thermal cooldown / operator)."""
    # Live thermal tick at condition boundary (also covers classic CPU segments).
    try:
        thermal_boundary_tick(where=f"condition:{boundary}")
    except SystemExit:
        raise
    except thg.ThermalPolicyError:
        raise
    flag = OUT / "PAUSE_REQUESTED.json"
    if not flag.is_file():
        return
    note = {
        "status": "PAUSED_FOR_COOLDOWN",
        "boundary": boundary,
        "paused_at_utc": tc.utc_now(),
        "resume": (
            "Remove results/r10_r11_validation/PAUSE_REQUESTED.json then run: "
            "python -u src/run_r10_r11_validation.py"
        ),
    }
    _atomic_json(OUT / "PAUSE_STATUS.json", note)
    progress(f"PAUSE_FOR_COOLDOWN at {boundary}")
    raise SystemExit(75)


def verify_pred_cache_integrity(path: Path) -> dict:
    if not path.is_file():
        return {"ok": True, "present": False, "path": str(path)}
    raw = json.loads(path.read_text(encoding="utf-8"))
    tp = raw.get("text_pred")
    if not isinstance(tp, dict):
        return {"ok": False, "present": True, "error": "text_pred_not_dict"}
    bad = 0
    conflicts = 0
    seen: dict[str, int] = {}
    for k, v in tp.items():
        if not isinstance(k, str) or len(k) != 64:
            bad += 1
            break
        try:
            int(k, 16)
        except ValueError:
            bad += 1
            break
        # Strict: JSON may decode ints as bool in edge cases; reject bool.
        if type(v) is not int or isinstance(v, bool) or v not in (0, 1):
            bad += 1
            break
        if k in seen and seen[k] != v:
            conflicts += 1
        seen[k] = v
    # Historical caches omit binding metadata; report uncertainty (A4-07).
    binding = raw.get("cache_binding")
    return {
        "ok": bad == 0 and conflicts == 0,
        "present": True,
        "n_entries": len(tp),
        "conflicts": conflicts,
        "historical_binding_present": isinstance(binding, dict),
        "historical_binding_uncertainty": not isinstance(binding, dict),
        "note": (
            "Historical PredCache files keyed by text SHA256 only; path uses "
            "checkpoint SHA256[:16]. Full tokenizer revision was not embedded "
            "in cache JSON at write time."
        ),
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
    }


def make_cache_binding(
    *,
    checkpoint_sha256: str,
    protocol: str,
    tokenizer_config_fingerprint: str | None,
    max_seq_length: int,
    padding: str,
    truncation: bool,
    fp16: bool,
    batch_size: int,
    device: str,
    tokenizer_artifact_fingerprint: str | None = None,
    engine_version: str | None = None,
    schema: str = "berturk_pred_cache_binding_v1",
) -> dict:
    """Cache identity binding (does not rewrite historical caches)."""
    out = {
        "schema": schema,
        "checkpoint_sha256": checkpoint_sha256,
        "protocol": protocol,
        "tokenizer_config_fingerprint": tokenizer_config_fingerprint,
        "max_seq_length": max_seq_length,
        "padding": padding,
        "truncation": truncation,
        "fp16": fp16,
        "batch_size": batch_size,
        "device": device,
        "tokenizer_revision_pinned": False,
        "note": (
            "Tokenizer revision was not historically pinned; config-hash is always "
            "recorded. tokenizer_artifact_fingerprint is optional and set when local "
            "tokenizer files are hashed for future final evaluation."
        ),
    }
    if tokenizer_artifact_fingerprint is not None:
        out["tokenizer_artifact_fingerprint"] = tokenizer_artifact_fingerprint
    if engine_version is not None:
        out["engine_version"] = engine_version
    return out


def verify_inference_settings_compat(pilot: dict) -> dict:
    sel = pilot.get("selected") or {}
    device = sel.get("device")
    if device not in ("cpu", "cuda"):
        return {"ok": False, "error": f"bad_device:{device}"}
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            return {
                "ok": False,
                "error": "pilot_cuda_but_cuda_unavailable",
                "fallback_suggestion": "cpu_fp32_or_colab_t4",
            }
    return {
        "ok": True,
        "selected": sel,
        "note": "Prediction-consistent pilot config reused; no silent setting drift.",
    }


def run_classic_protocol(model_id: str, protocol: str, pert_map: dict, clean_texts, clean_labels) -> list[dict]:
    pipe, path, sha = load_classic(model_id, protocol)
    results = []
    # clean
    cid = condition_id(model_id, protocol, None, None, None)
    existing = load_condition(
        cid, expected_protocol=protocol, expected_model_id=model_id
    )
    if existing:
        clean_f1 = existing["metrics"]["macro_f1"]
        results.append(existing)
        progress(f"skip {cid}")
    else:
        preds, secs = predict_classic(pipe, clean_texts)
        metrics = metrics_bundle(clean_labels, preds, inference_seconds=secs)
        payload = {
            "condition_id": cid,
            "model_id": model_id,
            "protocol": protocol,
            "method_id": None,
            "severity": None,
            "normalization": None,
            "input_fingerprint": text_fp(clean_texts),
            "input_fingerprint_v2": text_fp_v2(clean_texts),
            "model_artifact_sha256": sha,
            "metrics": metrics,
            "robustness_drop_pp": 0.0,
            "completed_at_utc": tc.utc_now(),
        }
        save_condition(cid, payload)
        results.append(payload)
        clean_f1 = metrics["macro_f1"]
        progress(f"done {cid} macro_f1={clean_f1:.6f}")
        check_pause_requested(boundary=cid)

    for method in METHODS:
        for sev in SEVERITIES:
            cid = condition_id(model_id, protocol, method, sev, None)
            existing = load_condition(
                cid,
                expected_protocol=protocol,
                expected_model_id=model_id,
                identity_clean_macro_f1=clean_f1,
            )
            if existing:
                results.append(existing)
                continue
            key = f"{protocol}|{method}|{sev}"
            store = pert_map[key]
            preds, secs = predict_classic(pipe, store["texts"])
            metrics = metrics_bundle(store["labels"], preds, inference_seconds=secs)
            drop = robustness_drop_pp(clean_f1, metrics["macro_f1"])
            payload = {
                "condition_id": cid,
                "model_id": model_id,
                "protocol": protocol,
                "method_id": method,
                "severity": sev,
                "normalization": None,
                "input_fingerprint": store["input_fingerprint"],
                "input_fingerprint_v2": text_fp_v2(store["texts"]),
                "model_artifact_sha256": sha,
                "metrics": metrics,
                "robustness_drop_pp": drop,
                "perturbation_accounting": {
                    "n_changed": store["n_changed"],
                    "n_unchanged": store["n_unchanged"],
                    "mean_realized_edit_rate": store["mean_realized_edit_rate"],
                    "skipped_edits_sum": store["skipped_edits_sum"],
                },
                "completed_at_utc": tc.utc_now(),
            }
            save_condition(cid, payload)
            results.append(payload)
            progress(
                f"done {cid} f1={metrics['macro_f1']:.6f} drop_pp={drop:.3f}"
            )
            check_pause_requested(boundary=cid)
    del pipe
    gc.collect()
    return results


def run_berturk_protocol(
    protocol: str,
    pert_map: dict,
    clean_texts,
    clean_labels,
    infer_cfg: dict,
) -> list[dict]:
    import torch

    device = torch.device(infer_cfg["device"])
    use_fp16 = bool(infer_cfg["fp16"]) and device.type == "cuda"
    batch_size = int(infer_cfg["batch_size"])
    model, tok, sha = load_berturk(protocol, device, use_fp16=use_fp16)
    tok_fp = hashlib.sha256(
        json.dumps(
            {"checkpoint": r9.CHECKPOINT, "max_len": 128, "local_files_only": True},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    binding = make_cache_binding(
        checkpoint_sha256=sha,
        protocol=protocol,
        tokenizer_config_fingerprint=tok_fp,
        max_seq_length=128,
        padding="max_length",
        truncation=True,
        fp16=use_fp16,
        batch_size=batch_size,
        device=str(device),
    )
    cache = PredCache(
        CACHE / f"berturk_{protocol}_{sha[:16]}.json", binding=binding
    )
    settings = {
        "device": str(device),
        "fp16": use_fp16,
        "batch_size": batch_size,
        "max_seq_length": 128,
        "tokenizer_config_fingerprint": tok_fp,
        "padding": "max_length",
        "truncation": True,
    }

    def predict_cached(texts: list[str], labels: list[int]) -> tuple[list[int], float]:
        partial, missing = cache.lookup_many(texts)
        secs = 0.0
        if missing:
            sub_t = [texts[i] for i in missing]
            sub_y = [labels[i] for i in missing]
            preds_m, secs, _ = predict_berturk(
                model,
                tok,
                sub_t,
                sub_y,
                device,
                batch_size=batch_size,
                max_len=128,
                use_fp16=use_fp16,
            )
            cache.store_many(sub_t, preds_m)
            # Persist once per condition (not mid-batch) for throughput.
            cache.save()
            for i, p in zip(missing, preds_m):
                partial[i] = p
        assert all(p is not None for p in partial)
        return [int(p) for p in partial], secs  # type: ignore[arg-type]

    results = []
    cid = condition_id("berturk", protocol, None, None, None)
    existing = load_condition(
        cid, expected_protocol=protocol, expected_model_id="berturk"
    )
    if existing:
        clean_f1 = existing["metrics"]["macro_f1"]
        results.append(existing)
        progress(f"skip {cid}")
    else:
        preds, secs = predict_cached(clean_texts, clean_labels)
        metrics = metrics_bundle(clean_labels, preds, inference_seconds=secs)
        payload = {
            "condition_id": cid,
            "model_id": "berturk",
            "protocol": protocol,
            "method_id": None,
            "severity": None,
            "normalization": None,
            "input_fingerprint": text_fp(clean_texts),
            "input_fingerprint_v2": text_fp_v2(clean_texts),
            "model_artifact_sha256": sha,
            "inference_settings": settings,
            "metrics": metrics,
            "robustness_drop_pp": 0.0,
            "completed_at_utc": tc.utc_now(),
        }
        save_condition(cid, payload)
        results.append(payload)
        clean_f1 = metrics["macro_f1"]
        progress(f"done {cid} macro_f1={clean_f1:.6f}")
        check_pause_requested(boundary=cid)

    total = len(METHODS) * len(SEVERITIES)
    done = 0
    t_start = time.perf_counter()
    for method in METHODS:
        for sev in SEVERITIES:
            done += 1
            cid = condition_id("berturk", protocol, method, sev, None)
            existing = load_condition(
                cid,
                expected_protocol=protocol,
                expected_model_id="berturk",
                identity_clean_macro_f1=clean_f1,
            )
            if existing:
                results.append(existing)
                continue
            store = pert_map[f"{protocol}|{method}|{sev}"]
            preds, secs = predict_cached(store["texts"], store["labels"])
            metrics = metrics_bundle(store["labels"], preds, inference_seconds=secs)
            drop = robustness_drop_pp(clean_f1, metrics["macro_f1"])
            payload = {
                "condition_id": cid,
                "model_id": "berturk",
                "protocol": protocol,
                "method_id": method,
                "severity": sev,
                "normalization": None,
                "input_fingerprint": store["input_fingerprint"],
                "input_fingerprint_v2": text_fp_v2(store["texts"]),
                "model_artifact_sha256": sha,
                "inference_settings": settings,
                "metrics": metrics,
                "robustness_drop_pp": drop,
                "perturbation_accounting": {
                    "n_changed": store["n_changed"],
                    "n_unchanged": store["n_unchanged"],
                    "mean_realized_edit_rate": store["mean_realized_edit_rate"],
                    "skipped_edits_sum": store["skipped_edits_sum"],
                },
                "completed_at_utc": tc.utc_now(),
            }
            save_condition(cid, payload)
            results.append(payload)
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / max(done, 1)) * (total - done)
            progress(
                f"done {cid} ({done}/{total}) f1={metrics['macro_f1']:.6f} "
                f"drop_pp={drop:.3f} eta_s={eta:.0f}"
            )
            check_pause_requested(boundary=cid)

    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def run_normalization_for_model(
    model_id: str,
    protocol: str,
    pert_map: dict,
    clean_texts,
    clean_labels,
    *,
    classic_pipe=None,
    berturk_bundle=None,
) -> dict:
    """Evaluate clean+norm and perturbed+norm for all locked candidates."""
    cands = [c["candidate_id"] for c in ttn.CANDIDATES]
    # identity clean already exists
    clean_id = load_condition(condition_id(model_id, protocol, None, None, None))
    assert clean_id is not None
    identity_clean_f1 = float(clean_id["metrics"]["macro_f1"])
    clean_f1s: dict[str, float] = {"identity": identity_clean_f1}
    mean_pert_norm: dict[str, list[float]] = {c: [] for c in cands}

    def predict(texts, labels):
        if classic_pipe is not None:
            return predict_classic(classic_pipe, texts)
        model, tok, device, settings = berturk_bundle
        cache: PredCache = settings["cache"]
        partial, missing = cache.lookup_many(texts)
        secs = 0.0
        if missing:
            sub_t = [texts[i] for i in missing]
            sub_y = [labels[i] for i in missing]
            preds_m, secs, _ = predict_berturk(
                model,
                tok,
                sub_t,
                sub_y,
                device,
                batch_size=settings["batch_size"],
                max_len=128,
                use_fp16=settings["fp16"],
            )
            cache.store_many(sub_t, preds_m)
            cache.save()
            for i, p in zip(missing, preds_m):
                partial[i] = p
        return [int(p) for p in partial], secs  # type: ignore[arg-type]

    for cid_norm in cands:
        if cid_norm == "identity":
            continue
        # clean + norm
        cid = condition_id(model_id, protocol, None, None, cid_norm)
        existing = load_condition(
            cid,
            expected_protocol=protocol,
            expected_model_id=model_id,
            identity_clean_macro_f1=identity_clean_f1,
        )
        if existing:
            clean_f1s[cid_norm] = existing["metrics"]["macro_f1"]
        else:
            ntexts = ttn.apply_to_texts(cid_norm, clean_texts)
            preds, secs = predict(ntexts, clean_labels)
            metrics = metrics_bundle(clean_labels, preds, inference_seconds=secs)
            payload = {
                "condition_id": cid,
                "model_id": model_id,
                "protocol": protocol,
                "method_id": None,
                "severity": None,
                "normalization": cid_norm,
                "input_fingerprint": text_fp(ntexts),
                "input_fingerprint_v2": text_fp_v2(ntexts),
                "metrics": metrics,
                "clean_drop_pp_vs_identity": robustness_drop_pp(
                    identity_clean_f1, metrics["macro_f1"]
                ),
                "completed_at_utc": tc.utc_now(),
            }
            save_condition(cid, payload)
            clean_f1s[cid_norm] = metrics["macro_f1"]
            progress(f"norm-clean {cid} f1={metrics['macro_f1']:.6f}")
            check_pause_requested(boundary=cid)

    for method in METHODS:
        for sev in SEVERITIES:
            store = pert_map[f"{protocol}|{method}|{sev}"]
            pert_cond = load_condition(
                condition_id(model_id, protocol, method, sev, None),
                expected_protocol=protocol,
                expected_model_id=model_id,
                identity_clean_macro_f1=identity_clean_f1,
            )
            assert pert_cond is not None
            pert_f1 = float(pert_cond["metrics"]["macro_f1"])
            for cid_norm in cands:
                cid = condition_id(model_id, protocol, method, sev, cid_norm)
                existing = load_condition(
                    cid,
                    expected_protocol=protocol,
                    expected_model_id=model_id,
                    identity_clean_macro_f1=identity_clean_f1,
                    pert_macro_f1_for_gain=pert_f1,
                )
                if existing:
                    mean_pert_norm[cid_norm].append(existing["metrics"]["macro_f1"])
                    continue
                if cid_norm == "identity":
                    # reuse perturbed metrics
                    payload = {
                        "condition_id": cid,
                        "model_id": model_id,
                        "protocol": protocol,
                        "method_id": method,
                        "severity": sev,
                        "normalization": "identity",
                        "input_fingerprint": store["input_fingerprint"],
                        "input_fingerprint_v2": text_fp_v2(store["texts"]),
                        "metrics": pert_cond["metrics"],
                        "normalization_gain_pp": 0.0,
                        "reused_from": pert_cond["condition_id"],
                        "completed_at_utc": tc.utc_now(),
                    }
                    save_condition(cid, payload)
                    mean_pert_norm[cid_norm].append(pert_f1)
                    continue
                ntexts = ttn.apply_to_texts(cid_norm, store["texts"])
                preds, secs = predict(ntexts, store["labels"])
                metrics = metrics_bundle(store["labels"], preds, inference_seconds=secs)
                gain = normalization_gain_pp(metrics["macro_f1"], pert_f1)
                payload = {
                    "condition_id": cid,
                    "model_id": model_id,
                    "protocol": protocol,
                    "method_id": method,
                    "severity": sev,
                    "normalization": cid_norm,
                    "input_fingerprint": text_fp(ntexts),
                    "input_fingerprint_v2": text_fp_v2(ntexts),
                    "metrics": metrics,
                    "normalization_gain_pp": gain,
                    "completed_at_utc": tc.utc_now(),
                }
                save_condition(cid, payload)
                mean_pert_norm[cid_norm].append(metrics["macro_f1"])
                progress(
                    f"norm {cid} f1={metrics['macro_f1']:.6f} gain_pp={gain:.3f}"
                )
                check_pause_requested(boundary=cid)

    means = {c: (sum(vs) / len(vs) if vs else float("nan")) for c, vs in mean_pert_norm.items()}
    sel = ttn.select_winner(
        candidate_ids=cands,
        mean_perturbed_norm_macro_f1=means,
        clean_macro_f1=clean_f1s,
        identity_clean_macro_f1=identity_clean_f1,
    )
    return {
        "model_id": model_id,
        "protocol": protocol,
        "clean_macro_f1": clean_f1s,
        "mean_perturbed_norm_macro_f1": means,
        "selection": sel,
    }


def aggregate_and_write(all_r10: list[dict], selections: list[dict], pilot: dict) -> None:
    # perturbation engine report
    design = pe.load_design(ROOT)
    eng = {
        "design_status": design.get("design_status"),
        "design_path": "results/r6/r6_perturbation_design.json",
        "methods": METHODS,
        "severities": SEVERITIES,
        "global_seed": pe.GLOBAL_SEED,
        "generation_rule": design.get("generation_rule"),
        "stage": "R10-V",
        "scope": "VALIDATION",
        "final_test_used": False,
    }
    _atomic_json(OUT / "perturbation_engine_report.json", eng)

    accounting = {}
    for protocol in ("normal", "heldout"):
        accounting[protocol] = {}
        for method in METHODS:
            accounting[protocol][method] = {}
            for sev in SEVERITIES:
                meta = json.loads(
                    (PERT / f"{protocol}__{method}__{sev}.meta.json").read_text(
                        encoding="utf-8"
                    )
                )
                accounting[protocol][method][sev] = meta
    _atomic_json(OUT / "perturbation_validation_accounting.json", accounting)

    # robustness metrics table
    rows = []
    for p in all_r10:
        if p.get("normalization"):
            continue
        rows.append(
            {
                "condition_id": p["condition_id"],
                "model_id": p["model_id"],
                "protocol": p["protocol"],
                "method_id": p["method_id"],
                "severity": p["severity"],
                "macro_f1": p["metrics"]["macro_f1"],
                "accuracy": p["metrics"]["accuracy"],
                "robustness_drop_pp": p.get("robustness_drop_pp"),
                "n": p["metrics"]["n"],
                "confusion_matrix": p["metrics"]["confusion_matrix"]["matrix"],
                "per_class": p["metrics"]["per_class"],
                "fp": p["metrics"]["confusion_matrix"]["fp_legitimate_to_phishing"],
                "fn": p["metrics"]["confusion_matrix"]["fn_phishing_to_legitimate"],
                "inference_seconds": p["metrics"].get("inference_seconds"),
            }
        )
    _atomic_json(
        OUT / "validation_robustness_metrics.json",
        {
            "scope": "VALIDATION",
            "final_test_used": False,
            "n_conditions": len(rows),
            "rows": rows,
        },
    )

    ensure_locked_normalization_registry()
    _atomic_json(
        OUT / "validation_normalization_selection.json",
        {
            "scope": "VALIDATION",
            "final_test_used": False,
            "selection_rule": ttn.SELECTION_RULE,
            "per_model_protocol": selections,
            "shared_mode": Counter(
                s["selection"]["winner"] for s in selections
            ).most_common(),
        },
    )

    # registry of all condition files
    registry = []
    for p in sorted(COND.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        registry.append(
            {
                "file": str(p.relative_to(ROOT)).replace("\\", "/"),
                "condition_id": obj.get("condition_id"),
                "model_id": obj.get("model_id"),
                "protocol": obj.get("protocol"),
                "method_id": obj.get("method_id"),
                "severity": obj.get("severity"),
                "normalization": obj.get("normalization"),
                "macro_f1": (obj.get("metrics") or {}).get("macro_f1"),
            }
        )
    _atomic_json(
        OUT / "validation_condition_registry.json",
        {"n": len(registry), "conditions": registry},
    )


def make_figures(rows: list[dict]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        (FIGS / "FIGURES_SKIPPED.txt").write_text(
            f"matplotlib unavailable: {exc}\n", encoding="utf-8"
        )
        return

    # Method x severity macro-F1 for each model/protocol
    for model_id, protocol in MODEL_KEYS:
        sub = [
            r
            for r in rows
            if r["model_id"] == model_id
            and r["protocol"] == protocol
            and r["method_id"] is not None
        ]
        if not sub:
            continue
        fig, ax = plt.subplots(figsize=(10, 5))
        for method in METHODS:
            ys = []
            for sev in SEVERITIES:
                hit = [
                    r["macro_f1"]
                    for r in sub
                    if r["method_id"] == method and r["severity"] == sev
                ]
                ys.append(hit[0] if hit else float("nan"))
            ax.plot(SEVERITIES, ys, marker="o", label=method)
        clean = [
            r["macro_f1"]
            for r in rows
            if r["model_id"] == model_id
            and r["protocol"] == protocol
            and r["method_id"] is None
        ]
        if clean:
            ax.axhline(clean[0], color="black", linestyle="--", label="clean")
        ax.set_title(f"Macro-F1 method×severity — {model_id} / {protocol}")
        ax.set_ylabel("Macro-F1")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGS / f"macro_f1_{model_id}_{protocol}.png", dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        for method in METHODS:
            ys = []
            for sev in SEVERITIES:
                hit = [
                    r["robustness_drop_pp"]
                    for r in sub
                    if r["method_id"] == method and r["severity"] == sev
                ]
                ys.append(hit[0] if hit else float("nan"))
            ax.plot(SEVERITIES, ys, marker="o", label=method)
        ax.axhline(0.0, color="black", linestyle=":")
        ax.set_title(f"Robustness drop (pp) — {model_id} / {protocol}")
        ax.set_ylabel("drop pp")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGS / f"drop_pp_{model_id}_{protocol}.png", dpi=120)
        plt.close(fig)

    # model comparison clean
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = []
    vals = []
    for model_id, protocol in MODEL_KEYS:
        hit = [
            r["macro_f1"]
            for r in rows
            if r["model_id"] == model_id
            and r["protocol"] == protocol
            and r["method_id"] is None
        ]
        if hit:
            labels.append(f"{model_id[:10]}\n{protocol}")
            vals.append(hit[0])
    ax.bar(range(len(vals)), vals)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("Clean Macro-F1")
    ax.set_title("Clean validation Macro-F1 by model/protocol")
    fig.tight_layout()
    fig.savefig(FIGS / "clean_macro_f1_comparison.png", dpi=120)
    plt.close(fig)


def compare_clean_to_reports(all_r10: list[dict]) -> dict:
    out = {}
    mapping = {
        ("word_tfidf_logreg", "normal"): "results/r7_r9/word_tfidf_logreg/normal/selection_report.json",
        ("word_tfidf_logreg", "heldout"): "results/r7_r9/word_tfidf_logreg/heldout/selection_report.json",
        ("char_tfidf_linearsvc", "normal"): "results/r7_r9/char_tfidf_linearsvc/normal/selection_report.json",
        ("char_tfidf_linearsvc", "heldout"): "results/r7_r9/char_tfidf_linearsvc/heldout/selection_report.json",
        ("berturk", "normal"): "results/r7_r9/berturk/colab_normal/selection_report.json",
        ("berturk", "heldout"): "results/r7_r9/berturk/colab_heldout/selection_report.json",
    }
    for (mid, proto), rel in mapping.items():
        report = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        expected = (report.get("selection") or {}).get("macro_f1")
        hit = [
            r
            for r in all_r10
            if r["model_id"] == mid
            and r["protocol"] == proto
            and r["method_id"] is None
            and not r.get("normalization")
        ]
        got = hit[0]["metrics"]["macro_f1"] if hit else None
        out[f"{mid}_{proto}"] = {
            "report_macro_f1": expected,
            "r10v_clean_macro_f1": got,
            "abs_diff": None if got is None or expected is None else abs(got - expected),
            "note": (
                "BERTurk Colab trained FP16; local inference may differ slightly"
                if mid == "berturk"
                else "classic pipelines should match closely"
            ),
        }
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    COND.mkdir(parents=True, exist_ok=True)
    PERT.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)

    try:
        thg.acquire_runner_lock(RUNNER_LOCK)
    except thg.ThermalPolicyError as exc:
        print("BLOCKED_DUAL_RUNNER", exc, flush=True)
        return 3

    try:
        return _main_locked()
    finally:
        thg.release_runner_lock(RUNNER_LOCK)
        snap = get_thermal().snapshot()
        _atomic_json(OUT / "thermal_guard_snapshot.json", snap)


def _main_locked() -> int:
    progress("start R10-V/R11-V THERMAL_SAFE_RESUME")
    ftg.verify_lock_a_integrity(ROOT)
    lbs = ftg.lock_b_status(ROOT)
    if lbs.get("present") or lbs.get("unlocked_for_final_test"):
        raise SystemExit("BLOCKED: Lock B unexpectedly present/unlocked")
    try:
        ftg.assert_final_evaluation_access(["test"], root=ROOT)
        raise SystemExit("BLOCKED: final test unexpectedly open")
    except ftg.FinalTestAccessError:
        pass

    fps = recheck_fingerprints()
    if not fps["all_ok"]:
        raise SystemExit("BLOCKED: model fingerprint mismatch")

    # Intentional thermal-safe resume: clear operator pause flag if present.
    pause_flag = OUT / "PAUSE_REQUESTED.json"
    if pause_flag.is_file():
        pause_flag.unlink()
        progress("cleared PAUSE_REQUESTED for THERMAL_SAFE_RESUME")

    # Cache + pilot settings checks
    fps_auth = json.loads(
        (ROOT / "results/r7_r9/a3_artifact_fingerprints.json").read_text(encoding="utf-8")
    )
    cache_reports = {}
    for protocol in ("normal", "heldout"):
        sha = fps_auth[f"berturk_{protocol}"]["sha256"][:16]
        crep = verify_pred_cache_integrity(CACHE / f"berturk_{protocol}_{sha}.json")
        cache_reports[protocol] = crep
        if crep["present"] and not crep["ok"]:
            raise SystemExit(f"BLOCKED: cache_integrity_failed:{protocol}")
    _atomic_json(OUT / "cache_integrity_check.json", cache_reports)

    # lock normalization registry before scoring (fail-closed if drift)
    ensure_locked_normalization_registry()

    pilot = run_inference_pilot()
    compat = verify_inference_settings_compat(pilot)
    _atomic_json(OUT / "inference_settings_compat.json", compat)
    if not compat["ok"]:
        raise SystemExit(f"BLOCKED: inference_settings:{compat}")
    progress(f"pilot selected={pilot['selected']}")

    # Initial thermal sample
    sample0 = get_thermal().poll(force=True)
    progress(
        f"thermal_init ok={sample0.ok} temp_c={sample0.celsius} source={sample0.source}"
    )
    if not sample0.ok:
        progress("THERMAL sensor unreadable at start — pausing")
        thermal_boundary_tick(where="startup_sensor")

    all_r10: list[dict] = []
    selections: list[dict] = []

    for protocol in ("normal", "heldout"):
        progress(f"load validation {protocol}")
        examples, clean_texts, clean_labels, _ids = load_validation(protocol)
        pert_map = ensure_perturbations(protocol, examples)

        for model_id in ("word_tfidf_logreg", "char_tfidf_linearsvc"):
            progress(f"R10-V classic {model_id}/{protocol}")
            res = run_classic_protocol(
                model_id, protocol, pert_map, clean_texts, clean_labels
            )
            all_r10.extend(res)
            pipe, _, _ = load_classic(model_id, protocol)
            progress(f"R11-V classic {model_id}/{protocol}")
            sel = run_normalization_for_model(
                model_id,
                protocol,
                pert_map,
                clean_texts,
                clean_labels,
                classic_pipe=pipe,
            )
            selections.append(sel)
            del pipe
            gc.collect()

        progress(f"R10-V berturk/{protocol}")
        res = run_berturk_protocol(
            protocol, pert_map, clean_texts, clean_labels, pilot["selected"]
        )
        all_r10.extend(res)

        # R11-V berturk
        import torch

        device = torch.device(pilot["selected"]["device"])
        use_fp16 = bool(pilot["selected"]["fp16"]) and device.type == "cuda"
        model, tok, sha = load_berturk(protocol, device, use_fp16=use_fp16)
        tok_fp = hashlib.sha256(
            json.dumps(
                {"checkpoint": r9.CHECKPOINT, "max_len": 128, "local_files_only": True},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        binding = make_cache_binding(
            checkpoint_sha256=sha,
            protocol=protocol,
            tokenizer_config_fingerprint=tok_fp,
            max_seq_length=128,
            padding="max_length",
            truncation=True,
            fp16=use_fp16,
            batch_size=int(pilot["selected"]["batch_size"]),
            device=str(device),
        )
        cache = PredCache(
            CACHE / f"berturk_{protocol}_{sha[:16]}.json", binding=binding
        )
        crep = verify_pred_cache_integrity(cache.path)
        if crep["present"] and not crep["ok"]:
            raise SystemExit(f"BLOCKED: cache_integrity_failed_before_r11:{protocol}")
        bundle = (
            model,
            tok,
            device,
            {
                "cache": cache,
                "batch_size": int(pilot["selected"]["batch_size"]),
                "fp16": use_fp16,
            },
        )
        progress(f"R11-V berturk/{protocol}")
        sel = run_normalization_for_model(
            "berturk",
            protocol,
            pert_map,
            clean_texts,
            clean_labels,
            berturk_bundle=bundle,
        )
        selections.append(sel)
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aggregate_and_write(all_r10, selections, pilot)
    rows = json.loads(
        (OUT / "validation_robustness_metrics.json").read_text(encoding="utf-8")
    )["rows"]
    make_figures(rows)
    clean_cmp = compare_clean_to_reports(all_r10)
    _atomic_json(OUT / "clean_baseline_vs_selection_reports.json", clean_cmp)

    progress("R10-V/R11-V core complete")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except tc.ResourceGuardError as exc:
        print("BLOCKED_RESOURCE", exc, flush=True)
        raise SystemExit(2)
    except thg.ThermalPolicyError as exc:
        print("BLOCKED_THERMAL", exc, flush=True)
        raise SystemExit(3)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)

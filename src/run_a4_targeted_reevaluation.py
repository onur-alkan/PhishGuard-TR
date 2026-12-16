#!/usr/bin/env python3
"""A4 targeted reevaluation for corrected controlled_typos (staging only).

Preserves historical 666 results. Writes versioned staging outputs.
No Lock B / final test / retrain / D: / git.
"""

from __future__ import annotations

import gc
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_condition_integrity as aci  # noqa: E402
import experiment_data as ed  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine as pe  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402
import r9_berturk as r9  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402
import test_time_normalization as ttn  # noqa: E402
import thermal_guard as thg  # noqa: E402
import training_common as tc  # noqa: E402
import training_metrics as tm  # noqa: E402

HIST = ROOT / "results" / "r10_r11_validation"
STAGE = ROOT / "results" / "r10_r11_validation_corrected_v2"
STAGE_COND = STAGE / "conditions"
STAGE_CACHE = STAGE / "cache"
STAGE_PERT = STAGE / "perturbed"
HIST_COND = HIST / "conditions"
MODELS = ("word_tfidf_logreg", "char_tfidf_linearsvc", "berturk")
NORMS = [c["candidate_id"] for c in ttn.CANDIDATES]
METHOD = "controlled_typos"


def progress(msg: str) -> None:
    print(f"[{tc.utc_now()}] {msg}", flush=True)


def metrics_bundle(y_true, y_pred, *, inference_seconds: float) -> dict:
    m = tm.compute_classification_metrics(y_true, y_pred, scope="VALIDATION")
    m["inference_seconds"] = inference_seconds
    m["final_test_used"] = False
    return m


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(path, obj)


def cond_path(cid: str) -> Path:
    return STAGE_COND / (cid.replace("|", "__").replace(":", "_") + ".json")


def try_load_completed(
    cid: str,
    *,
    expected_model_sha256: str | None = None,
    expected_input_fingerprint: str | None = None,
    expected_input_fingerprint_v2: str | None = None,
    expected_class_support: tuple[int, int] | None = None,
) -> dict | None:
    """Resume helper with strict integrity gates (reject incomplete staging rows)."""
    import a4_gate_remediation as agr  # local import avoids cycle at module load

    return agr.try_load_completed_strict(
        cond_path(cid),
        cid,
        expected_engine_version=pec.ENGINE_VERSION,
        expected_model_sha256=expected_model_sha256,
        expected_input_fingerprint=expected_input_fingerprint,
        expected_input_fingerprint_v2=expected_input_fingerprint_v2,
        expected_class_support=expected_class_support,
        require_reevaluation=True,
        require_accounting_for_r10=True,
    )


def class_support(labels: list[int]) -> tuple[int, int]:
    return labels.count(0), labels.count(1)


def build_corrected_pert(protocol: str, examples) -> dict[str, dict]:
    design = pe.load_design(ROOT)
    out: dict[str, dict] = {}
    for sev in pe.SEVERITIES:
        texts = []
        labels = []
        ids = []
        n_changed = 0
        rates = []
        skipped = 0
        for ex in examples:
            rid = int(ex.record_id)
            new_t, acct = pec.perturb_record_corrected(
                protocol=protocol,
                method_id=METHOD,
                severity=sev,
                record_id=rid,
                text=ex.text,
                design=design,
            )
            texts.append(new_t)
            _t, labs = ed.texts_and_labels([ex])
            labels.append(int(labs[0]))
            ids.append(rid)
            n_changed += int(acct.get("n_changed", 0))
            rates.append(float(acct.get("realized_edit_rate", 0.0)))
            skipped += int(acct.get("skipped_edits", 0))
        meta = {
            "protocol": protocol,
            "method_id": METHOD,
            "severity": sev,
            "engine_version": pec.ENGINE_VERSION,
            "n": len(texts),
            "n_changed": n_changed,
            "n_unchanged": len(texts) - n_changed,
            "mean_realized_edit_rate": sum(rates) / len(rates) if rates else 0.0,
            "skipped_edits_sum": skipped,
            "record_id_list_sha256": hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest(),
            "input_fingerprint": base.text_fp(texts),
            "input_fingerprint_v2": base.text_fp_v2(texts),
        }
        save_json(STAGE_PERT / f"{protocol}__{METHOD}__{sev}.meta.json", meta)
        out[f"{protocol}|{METHOD}|{sev}"] = {
            "texts": texts,
            "labels": labels,
            **meta,
        }
    return out


def run_classic_condition(
    model_id: str,
    protocol: str,
    sev: str,
    texts: list[str],
    labels: list[int],
    *,
    clean_f1: float,
    model_sha: str,
    support: tuple[int, int],
    perturbation_accounting: dict | None = None,
) -> dict:
    cid = f"{model_id}|{protocol}|{METHOD}|{sev}"
    in_fp = base.text_fp(texts)
    in_fp2 = base.text_fp_v2(texts)
    existing = try_load_completed(
        cid,
        expected_model_sha256=model_sha,
        expected_input_fingerprint=in_fp,
        expected_input_fingerprint_v2=in_fp2,
        expected_class_support=support,
    )
    if existing is not None:
        progress(f"R10 {cid} resume_skip f1={existing['metrics']['macro_f1']:.6f}")
        return existing
    pipe, _path, sha = base.load_classic(model_id, protocol)
    assert sha == model_sha
    t0 = time.perf_counter()
    preds, secs = base.predict_classic(pipe, texts)
    metrics = metrics_bundle(labels, preds, inference_seconds=secs)
    drop = base.robustness_drop_pp(clean_f1, metrics["macro_f1"])
    # Accounting is attached by the caller via store meta when available.
    payload = {
        "condition_id": cid,
        "model_id": model_id,
        "protocol": protocol,
        "method_id": METHOD,
        "severity": sev,
        "normalization": None,
        "input_fingerprint": in_fp,
        "input_fingerprint_v2": in_fp2,
        "model_artifact_sha256": model_sha,
        "metrics": metrics,
        "robustness_drop_pp": drop,
        "engine_version": pec.ENGINE_VERSION,
        "reevaluation": True,
        "completed_at_utc": tc.utc_now(),
    }
    if perturbation_accounting is not None:
        payload["perturbation_accounting"] = {
            "n_changed": int(perturbation_accounting["n_changed"]),
            "n_unchanged": int(perturbation_accounting["n_unchanged"]),
            "mean_realized_edit_rate": float(perturbation_accounting["mean_realized_edit_rate"]),
            "skipped_edits_sum": int(perturbation_accounting["skipped_edits_sum"]),
        }
    aci.validate_condition_record(
        payload,
        expected_condition_id=cid,
        expected_protocol=protocol,
        expected_model_id=model_id,
        expected_model_sha256=model_sha,
        expected_input_fingerprint=payload["input_fingerprint"],
        expected_input_fingerprint_v2=payload["input_fingerprint_v2"],
        expected_class_support=support,
        require_model_sha=True,
        require_input_fingerprint=True,
        identity_clean_macro_f1=clean_f1,
    )
    save_json(cond_path(cid), payload)
    del pipe
    gc.collect()
    progress(f"R10 {cid} f1={metrics['macro_f1']:.6f} drop={drop:.3f} secs={time.perf_counter()-t0:.1f}")
    return payload


def run_classic_norm(
    model_id: str,
    protocol: str,
    sev: str,
    norm: str,
    texts: list[str],
    labels: list[int],
    *,
    pert_f1: float,
    clean_f1: float,
    model_sha: str,
    support: tuple[int, int],
    reused_from: str | None = None,
    metrics: dict | None = None,
) -> dict:
    cid = f"{model_id}|{protocol}|{METHOD}|{sev}|norm:{norm}"
    if reused_from is None and metrics is None:
        existing = try_load_completed(cid)
        if existing is not None:
            progress(f"R11 {cid} resume_skip f1={existing['metrics']['macro_f1']:.6f}")
            return existing
    if metrics is None:
        pipe, _path, sha = base.load_classic(model_id, protocol)
        assert sha == model_sha
        ntexts = ttn.apply_to_texts(norm, texts) if norm != "identity" else texts
        preds, secs = base.predict_classic(pipe, ntexts)
        metrics = metrics_bundle(labels, preds, inference_seconds=secs)
        del pipe
        gc.collect()
        in_fp = base.text_fp(ntexts)
        in_fp2 = base.text_fp_v2(ntexts)
    else:
        ntexts = texts
        in_fp = base.text_fp(texts)
        in_fp2 = base.text_fp_v2(texts)
        secs = metrics.get("inference_seconds", 0.0)
    gain = 0.0 if norm == "identity" else base.normalization_gain_pp(metrics["macro_f1"], pert_f1)
    payload = {
        "condition_id": cid,
        "model_id": model_id,
        "protocol": protocol,
        "method_id": METHOD,
        "severity": sev,
        "normalization": norm,
        "input_fingerprint": in_fp,
        "input_fingerprint_v2": in_fp2,
        "model_artifact_sha256": model_sha,
        "metrics": metrics,
        "normalization_gain_pp": gain,
        "engine_version": pec.ENGINE_VERSION,
        "reevaluation": True,
        "completed_at_utc": tc.utc_now(),
    }
    if reused_from:
        payload["reused_from"] = reused_from
    aci.validate_condition_record(
        payload,
        expected_condition_id=cid,
        expected_protocol=protocol,
        expected_model_id=model_id,
        expected_model_sha256=model_sha,
        expected_input_fingerprint=in_fp,
        expected_input_fingerprint_v2=in_fp2,
        expected_class_support=support,
        require_model_sha=True,
        require_input_fingerprint=True,
        identity_clean_macro_f1=clean_f1,
        pert_macro_f1_for_gain=pert_f1,
    )
    save_json(STAGE_COND / (cid.replace("|", "__").replace(":", "_") + ".json"), payload)
    progress(f"R11 {cid} f1={metrics['macro_f1']:.6f} gain={gain:.3f}")
    return payload


def berturk_predict_cached(cache, model, tok, device, texts, labels, batch_size, use_fp16):
    partial, missing = cache.lookup_many(texts)
    secs = 0.0
    if missing:
        # Deduplicate identical missing texts within this call
        uniq: dict[str, int] = {}
        order: list[str] = []
        miss_map: list[tuple[int, str]] = []
        for i in missing:
            t = texts[i]
            miss_map.append((i, t))
            if t not in uniq:
                uniq[t] = len(order)
                order.append(t)
        progress(f"berturk_infer missing_unique={len(order)} batch_size={batch_size}")
        sub_y = [0] * len(order)
        preds_u, secs, _ = base.predict_berturk(
            model,
            tok,
            order,
            sub_y,
            device,
            batch_size=batch_size,
            max_len=128,
            use_fp16=use_fp16,
        )
        cache.store_many(order, preds_u)
        cache.save()
        for i, t in miss_map:
            partial[i] = preds_u[uniq[t]]
    return [int(p) for p in partial], secs  # type: ignore[misc]


def main() -> int:
    ftg.verify_lock_a_integrity(ROOT)
    try:
        ftg.assert_final_evaluation_access(["test"], root=ROOT)
        raise SystemExit("BLOCKED: final_test_open")
    except ftg.FinalTestAccessError:
        pass
    lbs = ftg.lock_b_status(ROOT)
    if lbs.get("present"):
        raise SystemExit("BLOCKED: lock_b_present")

    impact = json.loads((HIST / "A4_FINAL_ENGINE_IMPACT.json").read_text(encoding="utf-8"))
    if impact.get("gate") != "PASS":
        raise SystemExit("BLOCKED_PREFLIGHT: impact gate not PASS")
    if impact.get("methods_with_text_diff") != ["controlled_typos"]:
        raise SystemExit("BLOCKED_PREFLIGHT: scope expanded")

    STAGE.mkdir(parents=True, exist_ok=True)
    STAGE_COND.mkdir(parents=True, exist_ok=True)
    STAGE_CACHE.mkdir(parents=True, exist_ok=True)
    STAGE_PERT.mkdir(parents=True, exist_ok=True)

    # Compute full affected set (R10 + all R11 norms including identity).
    affected_all: set[str] = set(impact["affected_r10_ids"])
    for r10 in impact["affected_r10_ids"]:
        parts = r10.split("|")
        for norm in NORMS:
            affected_all.add("|".join(parts) + f"|norm:{norm}")

    copied = 0
    for p in HIST_COND.glob("*.json"):
        obj = json.loads(p.read_text(encoding="utf-8"))
        cid = obj["condition_id"]
        if cid in affected_all:
            continue
        dest = STAGE_COND / p.name
        if not dest.exists():
            shutil.copy2(p, dest)
            copied += 1
    progress(f"copied_unaffected={copied} affected={len(affected_all)}")

    auth = json.loads(
        (ROOT / "results/r7_r9/a3_artifact_fingerprints.json").read_text(encoding="utf-8")
    )
    before_after: dict[str, Any] = {"conditions": {}}

    # Throughput pilot (classic + berturk small); skip on resume.
    import torch

    pilot_path = STAGE / "throughput_pilot.json"
    if pilot_path.is_file():
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        progress(
            f"pilot resume_skip classic={pilot.get('classic_samples_per_sec', 0):.2f}/s "
            f"berturk={pilot.get('berturk_samples_per_sec', 0):.2f}/s device={pilot.get('device')}"
        )
    else:
        progress("throughput_pilot_start")
        pilot_examples = ed.load_partition_examples(
            "heldout", ["validation"], root=ROOT, purpose="a4_reeval_pilot"
        )["validation"][:32]
        pilot_texts, pilot_labels = ed.texts_and_labels(pilot_examples)
        pipe, _, _ = base.load_classic("word_tfidf_logreg", "heldout")
        t0 = time.perf_counter()
        base.predict_classic(pipe, pilot_texts)
        classic_sps = len(pilot_texts) / max(1e-9, time.perf_counter() - t0)
        del pipe
        gc.collect()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, tok, _ = base.load_berturk("heldout", device, use_fp16=False)
        t0 = time.perf_counter()
        base.predict_berturk(
            model,
            tok,
            pilot_texts,
            pilot_labels,
            device,
            batch_size=2,
            max_len=128,
            use_fp16=False,
            thermal=False,
        )
        bert_sps = len(pilot_texts) / max(1e-9, time.perf_counter() - t0)
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pilot = {
            "classic_samples_per_sec": classic_sps,
            "berturk_samples_per_sec": bert_sps,
            "device": str(device),
            "n": len(pilot_texts),
        }
        save_json(pilot_path, pilot)
        progress(f"pilot classic={classic_sps:.2f}/s berturk={bert_sps:.2f}/s device={device}")

    # Build corrected perturbations
    pert_maps = {}
    supports = {}
    clean_f1s = {}
    for protocol in ("normal", "heldout"):
        examples = ed.load_partition_examples(
            protocol, ["validation"], root=ROOT, purpose="a4_targeted_reeval"
        )["validation"]
        texts, labels = ed.texts_and_labels(examples)
        supports[protocol] = class_support(labels)
        pert_maps[protocol] = build_corrected_pert(protocol, examples)
        for model_id in MODELS:
            clean = json.loads(
                (HIST_COND / f"{model_id}__{protocol}__clean.json").read_text(encoding="utf-8")
            )
            clean_f1s[(model_id, protocol)] = float(clean["metrics"]["macro_f1"])

    # Classical models first
    for protocol in ("normal", "heldout"):
        for model_id in ("word_tfidf_logreg", "char_tfidf_linearsvc"):
            model_sha = auth[f"{model_id}_{protocol}"]["sha256"]
            clean_f1 = clean_f1s[(model_id, protocol)]
            support = supports[protocol]
            for sev in pe.SEVERITIES:
                store = pert_maps[protocol][f"{protocol}|{METHOD}|{sev}"]
                hist_path = HIST_COND / f"{model_id}__{protocol}__{METHOD}__{sev}.json"
                hist = json.loads(hist_path.read_text(encoding="utf-8"))
                payload = run_classic_condition(
                    model_id,
                    protocol,
                    sev,
                    store["texts"],
                    store["labels"],
                    clean_f1=clean_f1,
                    model_sha=model_sha,
                    support=support,
                    perturbation_accounting={
                        "n_changed": store["n_changed"],
                        "n_unchanged": store["n_unchanged"],
                        "mean_realized_edit_rate": store["mean_realized_edit_rate"],
                        "skipped_edits_sum": store["skipped_edits_sum"],
                    },
                )
                before_after["conditions"][payload["condition_id"]] = {
                    "before_macro_f1": hist["metrics"]["macro_f1"],
                    "after_macro_f1": payload["metrics"]["macro_f1"],
                    "before_drop_pp": hist.get("robustness_drop_pp"),
                    "after_drop_pp": payload.get("robustness_drop_pp"),
                }
                pert_f1 = payload["metrics"]["macro_f1"]
                # identity reuse
                run_classic_norm(
                    model_id,
                    protocol,
                    sev,
                    "identity",
                    store["texts"],
                    store["labels"],
                    pert_f1=pert_f1,
                    clean_f1=clean_f1,
                    model_sha=model_sha,
                    support=support,
                    reused_from=payload["condition_id"],
                    metrics=payload["metrics"],
                )
                for norm in NORMS:
                    if norm == "identity":
                        continue
                    hist_n = HIST_COND / f"{model_id}__{protocol}__{METHOD}__{sev}__norm_{norm}.json"
                    hist_obj = json.loads(hist_n.read_text(encoding="utf-8"))
                    npay = run_classic_norm(
                        model_id,
                        protocol,
                        sev,
                        norm,
                        store["texts"],
                        store["labels"],
                        pert_f1=pert_f1,
                        clean_f1=clean_f1,
                        model_sha=model_sha,
                        support=support,
                    )
                    before_after["conditions"][npay["condition_id"]] = {
                        "before_macro_f1": hist_obj["metrics"]["macro_f1"],
                        "after_macro_f1": npay["metrics"]["macro_f1"],
                        "before_gain_pp": hist_obj.get("normalization_gain_pp"),
                        "after_gain_pp": npay.get("normalization_gain_pp"),
                    }

    # BERTurk with versioned bound cache
    for protocol in ("normal", "heldout"):
        model_sha = auth[f"berturk_{protocol}"]["sha256"]
        clean_f1 = clean_f1s[("berturk", protocol)]
        support = supports[protocol]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = False
        batch_size = 2
        # Skip loading weights if every severity/norm for this protocol is already staged.
        pending = False
        for sev in pe.SEVERITIES:
            if try_load_completed(f"berturk|{protocol}|{METHOD}|{sev}") is None:
                pending = True
                break
            for norm in NORMS:
                if try_load_completed(f"berturk|{protocol}|{METHOD}|{sev}|norm:{norm}") is None:
                    pending = True
                    break
            if pending:
                break
        if not pending:
            progress(f"berturk|{protocol} resume_skip_all")
            for sev in pe.SEVERITIES:
                cid = f"berturk|{protocol}|{METHOD}|{sev}"
                payload = try_load_completed(cid)
                assert payload is not None
                hist = json.loads(
                    (HIST_COND / f"berturk__{protocol}__{METHOD}__{sev}.json").read_text(
                        encoding="utf-8"
                    )
                )
                before_after["conditions"][cid] = {
                    "before_macro_f1": hist["metrics"]["macro_f1"],
                    "after_macro_f1": payload["metrics"]["macro_f1"],
                    "before_drop_pp": hist.get("robustness_drop_pp"),
                    "after_drop_pp": payload.get("robustness_drop_pp"),
                }
                for norm in NORMS:
                    ncid = f"{cid}|norm:{norm}"
                    npay = try_load_completed(ncid)
                    assert npay is not None
                    hist_n = json.loads(
                        (
                            HIST_COND
                            / f"berturk__{protocol}__{METHOD}__{sev}__norm_{norm}.json"
                        ).read_text(encoding="utf-8")
                    )
                    before_after["conditions"][ncid] = {
                        "before_macro_f1": hist_n["metrics"]["macro_f1"],
                        "after_macro_f1": npay["metrics"]["macro_f1"],
                        "before_gain_pp": hist_n.get("normalization_gain_pp"),
                        "after_gain_pp": npay.get("normalization_gain_pp"),
                    }
            continue

        progress(f"berturk_load_start protocol={protocol} device={device}")
        model, tok, sha = base.load_berturk(protocol, device, use_fp16=use_fp16)
        assert sha == model_sha
        progress(f"berturk_load_ok sha={sha[:16]}")
        tok_fp = hashlib.sha256(
            json.dumps(
                {"checkpoint": r9.CHECKPOINT, "max_len": 128, "local_files_only": True},
                sort_keys=True,
            ).encode()
        ).hexdigest()
        # Prefer hashing local tokenizer files if present under HF cache — config fingerprint only.
        binding = base.make_cache_binding(
            checkpoint_sha256=model_sha,
            protocol=protocol,
            tokenizer_config_fingerprint=tok_fp,
            max_seq_length=128,
            padding="max_length",
            truncation=True,
            fp16=use_fp16,
            batch_size=batch_size,
            device=str(device),
        )
        binding["schema"] = "berturk_pred_cache_binding_v2_corrected"
        binding["engine_version"] = pec.ENGINE_VERSION
        cache_path = STAGE_CACHE / f"berturk_{protocol}_{model_sha[:16]}_corrected_v2.json"
        cache = base.PredCache(cache_path, binding=binding)
        # Initialize empty bound cache file if needed
        if not cache_path.is_file():
            cache.legacy = False
            cache.save()
            cache = base.PredCache(cache_path, binding=binding)

        for sev in pe.SEVERITIES:
            store = pert_maps[protocol][f"{protocol}|{METHOD}|{sev}"]
            thg_guard = thg.ThermalGuard()
            # thermal tick
            d = thg_guard.check_batch_boundary(force=True)
            if d.action in ("pause_boundary", "emergency_stop"):
                save_json(
                    STAGE / "PAUSE_STATUS.json",
                    {"status": "PAUSED_TARGETED_REEVALUATION", "reason": d.reason, "temp_c": d.celsius},
                )
                return 75
            cid = f"berturk|{protocol}|{METHOD}|{sev}"
            in_fp = base.text_fp(store["texts"])
            in_fp2 = base.text_fp_v2(store["texts"])
            payload = try_load_completed(
                cid,
                expected_model_sha256=model_sha,
                expected_input_fingerprint=in_fp,
                expected_input_fingerprint_v2=in_fp2,
                expected_class_support=support,
            )
            if payload is None:
                progress(f"berturk_predict_start {cid} n={len(store['texts'])}")
                preds, secs = berturk_predict_cached(
                    cache, model, tok, device, store["texts"], store["labels"], batch_size, use_fp16
                )
                metrics = metrics_bundle(store["labels"], preds, inference_seconds=secs)
                drop = base.robustness_drop_pp(clean_f1, metrics["macro_f1"])
                payload = {
                    "condition_id": cid,
                    "model_id": "berturk",
                    "protocol": protocol,
                    "method_id": METHOD,
                    "severity": sev,
                    "normalization": None,
                    "input_fingerprint": in_fp,
                    "input_fingerprint_v2": in_fp2,
                    "model_artifact_sha256": model_sha,
                    "inference_settings": {
                        "device": str(device),
                        "fp16": use_fp16,
                        "batch_size": batch_size,
                        "max_seq_length": 128,
                        "padding": "max_length",
                        "truncation": True,
                        "tokenizer_config_fingerprint": tok_fp,
                    },
                    "metrics": metrics,
                    "robustness_drop_pp": drop,
                    "perturbation_accounting": {
                        "n_changed": store["n_changed"],
                        "n_unchanged": store["n_unchanged"],
                        "mean_realized_edit_rate": store["mean_realized_edit_rate"],
                        "skipped_edits_sum": store["skipped_edits_sum"],
                    },
                    "engine_version": pec.ENGINE_VERSION,
                    "reevaluation": True,
                    "completed_at_utc": tc.utc_now(),
                }
                aci.validate_condition_record(
                    payload,
                    expected_condition_id=cid,
                    expected_protocol=protocol,
                    expected_model_id="berturk",
                    expected_model_sha256=model_sha,
                    expected_input_fingerprint=payload["input_fingerprint"],
                    expected_input_fingerprint_v2=payload["input_fingerprint_v2"],
                    expected_class_support=support,
                    require_model_sha=True,
                    require_input_fingerprint=True,
                    identity_clean_macro_f1=clean_f1,
                )
                save_json(cond_path(cid), payload)
                progress(f"R10 {cid} f1={metrics['macro_f1']:.6f}")
            else:
                progress(f"R10 {cid} resume_skip f1={payload['metrics']['macro_f1']:.6f}")
            hist = json.loads(
                (HIST_COND / f"berturk__{protocol}__{METHOD}__{sev}.json").read_text(
                    encoding="utf-8"
                )
            )
            before_after["conditions"][cid] = {
                "before_macro_f1": hist["metrics"]["macro_f1"],
                "after_macro_f1": payload["metrics"]["macro_f1"],
                "before_drop_pp": hist.get("robustness_drop_pp"),
                "after_drop_pp": payload.get("robustness_drop_pp"),
            }
            pert_f1 = float(payload["metrics"]["macro_f1"])
            # identity
            id_cid = f"{cid}|norm:identity"
            id_payload = try_load_completed(id_cid)
            if id_payload is None:
                id_payload = dict(payload)
                id_payload["condition_id"] = id_cid
                id_payload["normalization"] = "identity"
                id_payload["normalization_gain_pp"] = 0.0
                id_payload["reused_from"] = cid
                aci.validate_condition_record(
                    id_payload,
                    expected_condition_id=id_payload["condition_id"],
                    expected_protocol=protocol,
                    expected_model_id="berturk",
                    expected_model_sha256=model_sha,
                    require_model_sha=True,
                    require_input_fingerprint=True,
                    expected_class_support=support,
                    identity_clean_macro_f1=clean_f1,
                    pert_macro_f1_for_gain=pert_f1,
                )
                save_json(cond_path(id_cid), id_payload)
            for norm in NORMS:
                if norm == "identity":
                    continue
                ncid = f"{cid}|norm:{norm}"
                npayload = try_load_completed(ncid)
                if npayload is None:
                    ntexts = ttn.apply_to_texts(norm, store["texts"])
                    progress(f"berturk_predict_start {ncid} n={len(ntexts)}")
                    preds_n, secs_n = berturk_predict_cached(
                        cache, model, tok, device, ntexts, store["labels"], batch_size, use_fp16
                    )
                    metrics_n = metrics_bundle(store["labels"], preds_n, inference_seconds=secs_n)
                    gain = base.normalization_gain_pp(metrics_n["macro_f1"], pert_f1)
                    npayload = {
                        "condition_id": ncid,
                        "model_id": "berturk",
                        "protocol": protocol,
                        "method_id": METHOD,
                        "severity": sev,
                        "normalization": norm,
                        "input_fingerprint": base.text_fp(ntexts),
                        "input_fingerprint_v2": base.text_fp_v2(ntexts),
                        "model_artifact_sha256": model_sha,
                        "inference_settings": payload["inference_settings"],
                        "metrics": metrics_n,
                        "normalization_gain_pp": gain,
                        "engine_version": pec.ENGINE_VERSION,
                        "reevaluation": True,
                        "completed_at_utc": tc.utc_now(),
                    }
                    aci.validate_condition_record(
                        npayload,
                        expected_condition_id=ncid,
                        expected_protocol=protocol,
                        expected_model_id="berturk",
                        expected_model_sha256=model_sha,
                        expected_input_fingerprint=npayload["input_fingerprint"],
                        expected_input_fingerprint_v2=npayload["input_fingerprint_v2"],
                        expected_class_support=support,
                        require_model_sha=True,
                        require_input_fingerprint=True,
                        identity_clean_macro_f1=clean_f1,
                        pert_macro_f1_for_gain=pert_f1,
                    )
                    save_json(cond_path(ncid), npayload)
                    progress(f"R11 {ncid} f1={metrics_n['macro_f1']:.6f}")
                else:
                    progress(f"R11 {ncid} resume_skip f1={npayload['metrics']['macro_f1']:.6f}")
                hist_n = json.loads(
                    (
                        HIST_COND
                        / f"berturk__{protocol}__{METHOD}__{sev}__norm_{norm}.json"
                    ).read_text(encoding="utf-8")
                )
                before_after["conditions"][ncid] = {
                    "before_macro_f1": hist_n["metrics"]["macro_f1"],
                    "after_macro_f1": npayload["metrics"]["macro_f1"],
                    "before_gain_pp": hist_n.get("normalization_gain_pp"),
                    "after_gain_pp": npayload.get("normalization_gain_pp"),
                }

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_json(STAGE / "A4_REEVALUATION_BEFORE_AFTER.json", before_after)
    save_json(
        STAGE / "reeval_progress.json",
        {
            "status": "CORE_REEVAL_COMPLETE",
            "affected": len(affected_all),
            "staging_conditions": len(list(STAGE_COND.glob("*.json"))),
            "pilot": pilot,
        },
    )
    progress("targeted_reevaluation_core_complete")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        import traceback

        tb = traceback.format_exc()
        print(tb, flush=True)
        try:
            STAGE.mkdir(parents=True, exist_ok=True)
            (STAGE / "reeval_crash.txt").write_text(tb, encoding="utf-8")
        except OSError:
            pass
        raise SystemExit(1)
        raise SystemExit(1)

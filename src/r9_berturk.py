#!/usr/bin/env python3
"""R9 — BERTurk feasibility pilot + limited fine-tuning (Normal / held-out).

Uses existing HF cache. No Lock B / final test. Independent per protocol.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import experiment_data as ed
import training_common as tc
import training_metrics as tm


MODEL_ID = "berturk"
CHECKPOINT = "dbmdz/bert-base-turkish-cased"
ORIGINAL_LOCK_SEARCH = {
    "learning_rate": [2e-5, 3e-5],
    "max_seq_length": [128, 256],
    "train_batch_size": [4, 8],
    "gradient_accumulation_steps": [2, 4],
    "max_epochs": 3,
    "early_stopping_patience": 1,
}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _hf_cache_dirs(root: Path) -> list[Path]:
    candidates = [
        root / "hf_cache",
        root / ".cache" / "huggingface",
        root / "experiments" / "a2" / "local" / "hf_cache",
        Path.home() / ".cache" / "huggingface",
    ]
    return [p for p in candidates if p.exists()]


def resolve_pretrained(root: Path) -> dict:
    import os
    from transformers import AutoConfig, AutoTokenizer, AutoModel

    # Prefer project-local caches; do not force re-download
    for cache in _hf_cache_dirs(root):
        os.environ.setdefault("HF_HOME", str(cache))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(cache))
        break

    tok = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=False)
    cfg = AutoConfig.from_pretrained(CHECKPOINT, local_files_only=False)
    # Probe model files without keeping weights if possible
    meta = {
        "checkpoint": CHECKPOINT,
        "model_type": getattr(cfg, "model_type", None),
        "hidden_size": getattr(cfg, "hidden_size", None),
        "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
        "vocab_size": getattr(cfg, "vocab_size", None),
        "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
        "tokenizer_class": type(tok).__name__,
        "pad_token_id": tok.pad_token_id,
        "license_note": "dbmdz/bert-base-turkish-cased — see model card on Hugging Face",
    }
    # Try to capture revision from config if present
    for attr in ("_name_or_path", "name_or_path"):
        if hasattr(cfg, attr):
            meta["name_or_path"] = getattr(cfg, attr)
    return {"tokenizer": tok, "config": cfg, "meta": meta}


def token_length_stats(texts: list[str], tokenizer, max_len: int = 512) -> dict:
    lengths = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=True, truncation=False)
        lengths.append(len(ids))
    lengths.sort()
    n = len(lengths)

    def pct(p: float) -> int:
        if n == 0:
            return 0
        idx = min(n - 1, max(0, int(math.ceil(p * n) - 1)))
        return lengths[idx]

    trunc = {
        str(L): {
            "truncated_count": sum(1 for x in lengths if x > L),
            "truncated_rate": (sum(1 for x in lengths if x > L) / n) if n else 0.0,
        }
        for L in (64, 128, 256, 512)
    }
    return {
        "n": n,
        "min": lengths[0] if lengths else 0,
        "max": lengths[-1] if lengths else 0,
        "mean": (sum(lengths) / n) if n else 0.0,
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "truncation": trunc,
    }


def investigate_vram_reporting() -> dict:
    """Document allocated vs reserved vs driver-reported memory (no assumed cause)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda": False}
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        props = torch.cuda.get_device_properties(0)
        total = int(props.total_memory)
        # Allocate a small tensor and compare APIs
        x = torch.zeros((1024, 1024), device="cuda", dtype=torch.float32)
        allocated = int(torch.cuda.memory_allocated(0))
        reserved = int(torch.cuda.memory_reserved(0))
        max_alloc = int(torch.cuda.max_memory_allocated(0))
        free_b, total_b = torch.cuda.mem_get_info(0)
        del x
        torch.cuda.empty_cache()
        return {
            "cuda": True,
            "device": torch.cuda.get_device_name(0),
            "total_memory_bytes": total,
            "total_memory_mib": total / (1024 * 1024),
            "notes": [
                "torch.cuda.memory_allocated = tensors currently held by PyTorch",
                "torch.cuda.memory_reserved = caching allocator pool (may exceed allocated)",
                "torch.cuda.mem_get_info free/total = CUDA driver view of device memory",
                "A2 reported physical ~2047.8 MiB vs max allocation 2129.4 MiB: "
                "possible unit mix (MiB vs MB), reserved>allocated caching, or "
                "driver/shared-memory accounting; not asserted as a single cause here.",
            ],
            "sample_after_1MiB_tensor": {
                "allocated_bytes": allocated,
                "reserved_bytes": reserved,
                "max_allocated_bytes": max_alloc,
                "mem_get_info_free_bytes": int(free_b),
                "mem_get_info_total_bytes": int(total_b),
            },
        }
    except Exception as exc:  # noqa: BLE001
        return {"cuda": False, "error": f"{type(exc).__name__}:{exc}"}


def run_memory_pilot(
    *,
    root: Path | None = None,
    train_texts: list[str] | None = None,
) -> dict:
    """Real length + multi-step optimizer memory pilot. Batch size 1."""
    import torch
    from torch.optim import AdamW
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    root = root or project_root()
    out = {
        "stage": "R9_PILOT",
        "checkpoint": CHECKPOINT,
        "vram_reporting": investigate_vram_reporting(),
        "devices_tested": [],
    }
    resolved = resolve_pretrained(root)
    tok = resolved["tokenizer"]
    out["pretrained_meta"] = resolved["meta"]

    # Prefer real train sample texts if provided; else safe synthetic
    if train_texts:
        sample = train_texts[:32]
        out["text_source"] = "train_sample"
    else:
        sample = [
            "Bu bir meşru sipariş onay mesajıdır. " * 20,
            "Hesabınızı hemen doğrulayın aksi halde kapatılacaktır. " * 20,
        ] * 8
        out["text_source"] = "synthetic_safe"

    length_stats = token_length_stats(sample, tok)
    out["sample_length_stats"] = length_stats

    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
    devices.append("cpu")

    for device in devices:
        device_report: dict[str, Any] = {"device": device, "seq_lens": {}}
        for seq_len in (64, 128):
            torch.cuda.empty_cache() if device == "cuda" and torch.cuda.is_available() else None
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                model = AutoModelForSequenceClassification.from_pretrained(
                    CHECKPOINT, num_labels=2
                )
                model.to(device)
                model.train()
                # Gradient checkpointing if CUDA tight
                if device == "cuda" and hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable()
                optim = AdamW(model.parameters(), lr=2e-5)
                enc = tok(
                    sample[0],
                    padding="max_length",
                    truncation=True,
                    max_length=seq_len,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                labels = torch.tensor([1], device=device)
                shape = {
                    "input_ids": list(enc["input_ids"].shape),
                    "attention_mask": list(enc["attention_mask"].shape),
                }
                assert shape["input_ids"] == [1, seq_len], shape

                step_times = []
                losses = []
                oom = False
                for step in range(3):
                    t0 = time.perf_counter()
                    out_m = model(**enc, labels=labels)
                    loss = out_m.loss
                    loss.backward()
                    optim.step()
                    optim.zero_grad(set_to_none=True)
                    step_times.append(time.perf_counter() - t0)
                    losses.append(float(loss.detach().cpu()))
                    if not math.isfinite(losses[-1]):
                        raise RuntimeError("non_finite_loss")

                mem = {}
                if device == "cuda" and torch.cuda.is_available():
                    mem = {
                        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
                        **tc.gpu_memory_snapshot(),
                    }
                # Checkpoint size probe (once per device at 128)
                ckpt_info = None
                if seq_len == 128:
                    ckpt_dir = (
                        root
                        / "experiments"
                        / "r7_r9"
                        / "local"
                        / MODEL_ID
                        / "_pilot_tmp"
                    )
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    ckpt_path = ckpt_dir / f"pilot_{device}.pt"
                    disk_before = tc.disk_free_bytes(root)
                    tc.assert_disk_headroom(root=root, upcoming_write_bytes=600 * 1024 * 1024)
                    torch.save({"model": model.state_dict()}, ckpt_path)
                    disk_after = tc.disk_free_bytes(root)
                    ckpt_info = {
                        "size_bytes": tc.file_size(ckpt_path),
                        "sha256": tc.sha256_file(ckpt_path),
                        "disk_free_before": disk_before,
                        "disk_free_after": disk_after,
                        "disk_delta": disk_before - disk_after,
                    }
                    ckpt_path.unlink(missing_ok=True)

                device_report["seq_lens"][str(seq_len)] = {
                    "ok": True,
                    "input_tensor_shape": shape,
                    "step_seconds": step_times,
                    "losses": losses,
                    "loss_finite": all(math.isfinite(x) for x in losses),
                    "oom": oom,
                    "memory": mem,
                    "checkpoint": ckpt_info,
                    "rss": tc.rss_bytes(),
                }
                del optim, model
                if device == "cuda":
                    torch.cuda.empty_cache()
            except RuntimeError as exc:
                msg = str(exc).lower()
                device_report["seq_lens"][str(seq_len)] = {
                    "ok": False,
                    "oom": "out of memory" in msg,
                    "error": f"{type(exc).__name__}:{exc}",
                    "rss": tc.rss_bytes(),
                }
                if device == "cuda":
                    torch.cuda.empty_cache()
        out["devices_tested"].append(device_report)

    # Feasibility decision
    cuda_128 = None
    cpu_128 = None
    for d in out["devices_tested"]:
        if d["device"] == "cuda":
            cuda_128 = d["seq_lens"].get("128")
        if d["device"] == "cpu":
            cpu_128 = d["seq_lens"].get("128")

    revised = {
        "learning_rate": [2e-5, 3e-5],
        "max_seq_length": [128],
        "physical_batch_size": [1],
        "gradient_accumulation_steps": [8],
        "effective_batch_size": [8],
        "max_epochs": 3,
        "early_stopping_patience": 1,
        "early_stopping_metric": "validation_macro_f1",
        "gradient_checkpointing": True,
        "mixed_precision": False,
        "device_preference": None,
    }
    feasible = False
    rationale = []
    if cuda_128 and cuda_128.get("ok"):
        peak = (cuda_128.get("memory") or {}).get("peak_allocated_bytes") or 0
        total = (cuda_128.get("memory") or {}).get("total_memory_bytes") or 1
        headroom = 1.0 - (peak / total)
        rationale.append(
            f"CUDA seq=128 multi-step pilot ok; peak_allocated/total≈{peak/total:.3f}"
        )
        if headroom < 0.15:
            rationale.append(
                "Low VRAM headroom after optimizer steps; keep batch=1, "
                "grad_checkpointing, no mixed precision unless separately validated."
            )
        revised["device_preference"] = "cuda"
        feasible = True
    elif cpu_128 and cpu_128.get("ok"):
        step = (cpu_128.get("step_seconds") or [None])[-1]
        rationale.append(
            f"CUDA infeasible or unavailable for seq=128; CPU pilot ok step≈{step}s"
        )
        rationale.append(
            "CPU↔GPU device change affects nondeterminism and throughput; "
            "weights start from same pretrained checkpoint but training trajectory differs."
        )
        revised["device_preference"] = "cpu"
        # CPU may be extremely slow — mark conditional
        if step is not None and step > 30:
            rationale.append(
                "CPU step >30s: full 3-epoch fine-tune likely impractical on this host."
            )
            feasible = False
        else:
            feasible = True
    else:
        rationale.append("Neither CUDA nor CPU seq=128 multi-step pilot succeeded.")
        feasible = False

    # Drop 256 from practical search (original Lock A preserved separately)
    rationale.append(
        "Revised search drops max_seq_length=256 and physical batch>1 for MX550 2GB / "
        "measured pilot; original Lock A config SHA unchanged."
    )
    out["feasibility"] = {
        "feasible_for_full_training": feasible,
        "revised_search_space": revised,
        "rationale": rationale,
        "original_lock_a_search_preserved": ORIGINAL_LOCK_SEARCH,
    }
    return out


def _build_dataloader(texts, labels, tokenizer, max_len, batch_size, shuffle, seed):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class _DS(Dataset):
        def __init__(self, texts, labels):
            self.texts = texts
            self.labels = labels

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, idx):
            return self.texts[idx], int(self.labels[idx])

    def collate(batch):
        ts, ys = zip(*batch)
        enc = tokenizer(
            list(ts),
            padding=True,  # dynamic padding
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(ys, dtype=torch.long)
        return enc

    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        _DS(texts, labels),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=g if shuffle else None,
        num_workers=0,
    )


def _evaluate(model, loader, device) -> tuple[list[int], list[int], float]:
    import torch

    model.eval()
    preds: list[int] = []
    golds: list[int] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            pred = logits.argmax(dim=-1)
            preds.extend(pred.cpu().tolist())
            golds.extend(labels.cpu().tolist())
    return golds, preds, time.perf_counter() - t0


def train_protocol(
    protocol: str,
    *,
    root: Path | None = None,
    preflight: dict | None = None,
    pilot: dict | None = None,
) -> dict:
    import torch
    from torch.optim import AdamW
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    root = root or project_root()
    if pilot is None or not pilot.get("feasibility", {}).get("feasible_for_full_training"):
        return {
            "stage": "R9",
            "model_id": MODEL_ID,
            "protocol": protocol,
            "status": "NOT_TRAINED",
            "reason": "pilot_infeasible_or_missing",
            "pilot_feasibility": (pilot or {}).get("feasibility"),
            "final_test_used": False,
            "scope": "VALIDATION",
        }

    revised = pilot["feasibility"]["revised_search_space"]
    device_pref = revised["device_preference"]
    if device_pref == "cuda" and not torch.cuda.is_available():
        device_pref = "cpu"
    device = torch.device(device_pref)

    universe = (preflight or {}).get("_universe_cache")
    validated = ((preflight or {}).get("_validated") or {}).get(protocol)
    data = ed.load_partition_examples(
        protocol,
        ["train", "validation"],
        root=root,
        purpose="model_training_or_selection",
        universe=universe,
        validated=validated,
    )
    x_train, y_train = ed.texts_and_labels(data["train"])
    x_val, y_val = ed.texts_and_labels(data["validation"])

    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    length_stats = token_length_stats(x_train, tok)

    max_len = revised["max_seq_length"][0]
    phys_bs = revised["physical_batch_size"][0]
    accum = revised["gradient_accumulation_steps"][0]
    max_epochs = revised["max_epochs"]
    patience = revised["early_stopping_patience"]
    lrs = revised["learning_rate"]

    out_dir = root / "experiments" / "r7_r9" / "local" / MODEL_ID / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = root / "results" / "r7_r9" / MODEL_ID / protocol
    results_dir.mkdir(parents=True, exist_ok=True)

    trials = []
    candidates = []
    tracker = tc.PeakTracker()

    for lr in lrs:
        tc.assert_disk_headroom(root=root, upcoming_write_bytes=900 * 1024 * 1024)
        tc.set_global_seeds(tc.SPLIT_SEED)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        trial_id = f"lr{lr}_seq{max_len}_bs{phys_bs}_acc{accum}"
        trial_dir = out_dir / "trials" / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)
        best_path = trial_dir / "best.pt"
        status = "pending"
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                CHECKPOINT, num_labels=2
            )
            model.to(device)
            if revised.get("gradient_checkpointing") and hasattr(
                model, "gradient_checkpointing_enable"
            ):
                model.gradient_checkpointing_enable()
            optim = AdamW(model.parameters(), lr=lr)
            train_loader = _build_dataloader(
                x_train, y_train, tok, max_len, phys_bs, True, tc.SPLIT_SEED
            )
            val_loader = _build_dataloader(
                x_val, y_val, tok, max_len, 1, False, tc.SPLIT_SEED
            )
            steps_per_epoch = math.ceil(len(train_loader) / accum)
            total_steps = steps_per_epoch * max_epochs
            sched = get_linear_schedule_with_warmup(
                optim, num_warmup_steps=0, num_training_steps=total_steps
            )

            best_macro = -1.0
            best_metrics = None
            best_pred = None
            epochs_no_improve = 0
            history = []
            t_train0 = time.perf_counter()
            global_step = 0
            oom = False

            for epoch in range(1, max_epochs + 1):
                model.train()
                optim.zero_grad(set_to_none=True)
                running = 0.0
                micro = 0
                for step_i, batch in enumerate(train_loader, start=1):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    loss = model(**batch).loss
                    loss = loss / accum
                    loss.backward()
                    running += float(loss.detach().cpu()) * accum
                    micro += 1
                    if step_i % accum == 0 or step_i == len(train_loader):
                        # Final incomplete accum group still steps (documented)
                        optim.step()
                        sched.step()
                        optim.zero_grad(set_to_none=True)
                        global_step += 1
                    tracker.sample("train_step")

                golds, preds, val_s = _evaluate(model, val_loader, device)
                metrics = tm.compute_classification_metrics(golds, preds, scope="VALIDATION")
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss_avg": running / max(1, micro),
                        "validation_macro_f1": metrics["macro_f1"],
                        "validation_seconds": val_s,
                        "optimizer_steps": global_step,
                    }
                )
                if metrics["macro_f1"] > best_macro:
                    best_macro = metrics["macro_f1"]
                    best_metrics = metrics
                    best_pred = preds
                    epochs_no_improve = 0
                    tc.assert_disk_headroom(
                        root=root, upcoming_write_bytes=500 * 1024 * 1024
                    )
                    payload = {
                        "model_state": model.state_dict(),
                        "config": {
                            "lr": lr,
                            "max_seq_length": max_len,
                            "physical_batch_size": phys_bs,
                            "gradient_accumulation_steps": accum,
                            "epoch": epoch,
                        },
                    }
                    tmp = best_path.with_suffix(".pt.tmp")
                    torch.save(payload, tmp)
                    tmp.replace(best_path)
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve > patience:
                        break

            train_seconds = time.perf_counter() - t_train0
            # Reload best and verify predictions
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            golds2, preds2, reload_s = _evaluate(model, val_loader, device)
            match = preds2 == best_pred
            if not match:
                raise RuntimeError("checkpoint_reload_prediction_mismatch")
            metrics_reload = tm.compute_classification_metrics(
                golds2, preds2, scope="VALIDATION"
            )
            sha = tc.sha256_file(best_path)
            mem = tc.gpu_memory_snapshot() if device.type == "cuda" else {}
            cand = {
                "learning_rate": lr,
                "max_seq_length": max_len,
                "physical_batch_size": phys_bs,
                "gradient_accumulation_steps": accum,
                "effective_batch_size": phys_bs * accum,
                "macro_f1": metrics_reload["macro_f1"],
                "phishing_class_f1": metrics_reload["phishing_class_f1"],
                "complexity": float(max_len),
                "c_or_lr": float(lr),
                "metrics": metrics_reload,
                "train_seconds": train_seconds,
                "inference_seconds": reload_s,
                "checkpoint_path": str(best_path.relative_to(root)),
                "checkpoint_sha256": sha,
                "checkpoint_size_bytes": tc.file_size(best_path),
                "history": history,
                "device": str(device),
                "gpu_memory": mem,
            }
            candidates.append(cand)
            status = "ok"
            trials.append(
                {
                    "trial_id": trial_id,
                    "status": status,
                    "config": {
                        "learning_rate": lr,
                        "max_seq_length": max_len,
                        "physical_batch_size": phys_bs,
                        "gradient_accumulation_steps": accum,
                    },
                    "macro_f1": cand["macro_f1"],
                    "checkpoint_sha256": sha,
                }
            )
            del model, optim
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as exc:
            msg = str(exc).lower()
            oom = "out of memory" in msg
            trials.append(
                {
                    "trial_id": trial_id,
                    "status": "failed",
                    "oom": oom,
                    "error": f"{type(exc).__name__}:{exc}",
                }
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            # Do not continue from corrupted state; next lr is fresh model
            continue

    if not candidates:
        fail_report = {
            "stage": "R9",
            "model_id": MODEL_ID,
            "protocol": protocol,
            "status": "FAILED",
            "reason": "no_successful_trials",
            "n_trials": len(trials),
            "n_success": 0,
            "n_failed": sum(1 for t in trials if t.get("status") == "failed"),
            "trials": trials,
            "train_token_length_stats": length_stats,
            "final_test_used": False,
            "scope": "VALIDATION",
            "peak_ram": tracker.summary(),
            "generated_at_utc": tc.utc_now(),
        }
        tc.atomic_write_json(results_dir / "selection_report.json", fail_report)
        return fail_report

    selection = tm.select_best_by_macro_f1(candidates)
    best = selection["selected"]
    # Promote best checkpoint
    final_ckpt = out_dir / "best_model.pt"
    src = root / best["checkpoint_path"]
    tc.assert_disk_headroom(root=root, upcoming_write_bytes=tc.file_size(src) + 10_000_000)
    final_ckpt.write_bytes(src.read_bytes())
    final_sha = tc.sha256_file(final_ckpt)
    # Rotate: remove non-selected trial checkpoints after verified
    for c in candidates:
        p = root / c["checkpoint_path"]
        if p.resolve() != final_ckpt.resolve() and p.is_file():
            if c["checkpoint_sha256"] != final_sha:
                # keep until final verified
                pass
        if p.is_file() and p.resolve() != final_ckpt.resolve():
            # safe: final exists and hashed
            p.unlink(missing_ok=True)

    report = {
        "stage": "R9",
        "model_id": MODEL_ID,
        "protocol": protocol,
        "status": "TRAINED",
        "scope": "VALIDATION",
        "device": best["device"],
        "revised_search_space": revised,
        "original_lock_a_search_preserved": True,
        "n_trials": len(trials),
        "trials": trials,
        "selected_hyperparameters": {
            "learning_rate": best["learning_rate"],
            "max_seq_length": best["max_seq_length"],
            "physical_batch_size": best["physical_batch_size"],
            "gradient_accumulation_steps": best["gradient_accumulation_steps"],
            "effective_batch_size": best["effective_batch_size"],
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
        },
        "selection": {
            "primary_metric": "validation_macro_f1",
            "tie_breakers": selection["tie_breakers"],
            "macro_f1": best["macro_f1"],
            "phishing_class_f1": best["phishing_class_f1"],
        },
        "validation_metrics": best["metrics"],
        "train_seconds_selected": best["train_seconds"],
        "inference_seconds_selected": best["inference_seconds"],
        "model_size_bytes": best["checkpoint_size_bytes"],
        "checkpoint_sha256": final_sha,
        "train_token_length_stats": length_stats,
        "history": best["history"],
        "peak_ram": tracker.summary(),
        "gpu_memory": best.get("gpu_memory"),
        "final_test_used": False,
        "generated_at_utc": tc.utc_now(),
    }
    tc.atomic_write_json(results_dir / "selection_report.json", report)
    tc.atomic_write_json(
        out_dir / "run_manifest.json",
        {
            "model_id": MODEL_ID,
            "protocol": protocol,
            "checkpoint": str(final_ckpt.relative_to(root)),
            "checkpoint_sha256": final_sha,
            "selected_hyperparameters": report["selected_hyperparameters"],
            "validation_macro_f1": best["macro_f1"],
        },
    )
    return report


def write_revision_lock(root: Path, pilot: dict) -> Path:
    """Versioned BERTurk hardware revision; does not alter original Lock A."""
    path = root / "results" / "r7_r9" / "r9_berturk_hardware_revision_v1.json"
    payload = {
        "revision_id": "R9_BERTURK_HARDWARE_REVISION_V1",
        "created_at_utc": tc.utc_now(),
        "preserves_lock_a": True,
        "lock_a_path": "results/r6/r6_protocol_lock.json",
        "lock_a_config_sha256": tc.sha256_file(
            root / "results/r6/r6_protocol_config.json"
        ),
        "unchanged": {
            "split_seed": 42,
            "model_family": CHECKPOINT,
            "research_scope": "three_models_five_perturbations",
            "input_policy": "H4_SAFE",
        },
        "original_search_space": ORIGINAL_LOCK_SEARCH,
        "revised_search_space": pilot["feasibility"]["revised_search_space"],
        "rationale": pilot["feasibility"]["rationale"],
        "pilot_summary": {
            "feasible": pilot["feasibility"]["feasible_for_full_training"],
            "devices": [
                {
                    "device": d["device"],
                    "seq128_ok": (d.get("seq_lens") or {}).get("128", {}).get("ok"),
                }
                for d in pilot.get("devices_tested", [])
            ],
        },
    }
    tc.atomic_write_json(path, payload)
    return path


def main() -> int:
    root = project_root()
    pre = ed.preflight_for_training(root)
    # Length stats on normal train for pilot context
    data = ed.load_partition_examples(
        "normal",
        ["train"],
        root=root,
        purpose="pilot",
        universe=pre["_universe_cache"],
        validated=pre["_validated"]["normal"],
    )
    texts = [e.text for e in data["train"]]
    print("R9 pilot starting", flush=True)
    pilot = run_memory_pilot(root=root, train_texts=texts)
    results_dir = root / "results" / "r7_r9" / MODEL_ID
    results_dir.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(results_dir / "pilot_report.json", pilot)
    rev_path = write_revision_lock(root, pilot)
    print(
        "R9 pilot feasible=",
        pilot["feasibility"]["feasible_for_full_training"],
        "revision=",
        rev_path,
        flush=True,
    )
    reports = {}
    for protocol in ("normal", "heldout"):
        print(f"R9 train {protocol}", flush=True)
        reports[protocol] = train_protocol(
            protocol, root=root, preflight=pre, pilot=pilot
        )
        print(f"R9 {protocol} status={reports[protocol].get('status')}", flush=True)
    summary = {
        "stage": "R9",
        "pilot_feasible": pilot["feasibility"]["feasible_for_full_training"],
        "revision": str(rev_path.relative_to(root)),
        "protocols": {
            k: {
                "status": v.get("status"),
                "macro_f1": (v.get("selection") or {}).get("macro_f1"),
                "checkpoint_sha256": v.get("checkpoint_sha256"),
                "selected_hyperparameters": v.get("selected_hyperparameters"),
            }
            for k, v in reports.items()
        },
        "generated_at_utc": tc.utc_now(),
    }
    tc.atomic_write_json(results_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

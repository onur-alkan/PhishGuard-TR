#!/usr/bin/env python3
"""Colab / Linux-portable R9 BERTurk runtime (T4-oriented).

Does not depend on Windows-only disk APIs.
Does not load final-test data.
Preserves Lock A science: H4 texts already applied in package; seed 42;
independent pretrained starts per protocol; validation Macro-F1 selection.

Early stopping: R6 patience=1 → stop when epochs_no_improve >= patience
(one non-improving validation epoch). Local MX550 code historically used
`>` which is stricter; this Colab runtime follows R6 patience semantics
explicitly and documents the difference.

Package hash note: ``partition_manifest.json`` field ``files.*.sha256`` uses the
content-line scheme (per-row ``json.dumps`` then ``\\n``, not raw gzip bytes).
A whole-file SHA over ``*.jsonl.gz`` bytes may differ from ``files.*.sha256``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Prefer package-local metrics when unzipped as code/training_metrics.py
try:
    import training_metrics as tm
except ImportError:  # pragma: no cover
    from pathlib import Path as _P
    import sys

    sys.path.insert(0, str(_P(__file__).resolve().parent))
    import training_metrics as tm


CHECKPOINT = "dbmdz/bert-base-turkish-cased"
SPLIT_SEED = 42


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def set_seeds(seed: int = SPLIT_SEED) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl_gz(path: Path) -> list[dict]:
    rows: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


PACKAGE_COUNTS_EXPECTED: dict[str, dict[str, int]] = {
    "normal": {"train": 12813, "validation": 2746, "test_excluded_expected": 2743},
    "heldout": {"train": 11785, "validation": 2949, "test_excluded_expected": 3568},
}

# Standalone portability: do not import experiment_data on Colab.
LOCK_A_PARTITION_FINGERPRINTS = {
    "normal": "afb1572bacc07f1ab3549bc6c264baa2a23e7fdd55e1afbbb19dcce44df37249",
    "heldout": "288b4d672a9dc8ebeda72f736d70954b351ecfacb7f782a96d045bce4a37af4e",
}


def _sha256_jsonl_content(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for row in rows:
        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _sha256_text_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _assert_strict_binary_label(label: object, *, part_name: str, idx: int) -> None:
    # Reject bool/float/str; require exact Python int 0/1 (JSON ints).
    if type(label) is not int or label not in (0, 1):
        raise RuntimeError(f"package_invalid_label:{part_name}:{idx}:{label!r}")


def _assert_ord_sequence(rows: list[dict], *, part_name: str) -> None:
    seen: set[int] = set()
    for idx, row in enumerate(rows):
        ord_v = row.get("ord")
        if type(ord_v) is not int or isinstance(ord_v, bool):
            raise RuntimeError(f"package_ord_invalid:{part_name}:{idx}:{ord_v!r}")
        if ord_v in seen:
            raise RuntimeError(f"package_ord_duplicate:{part_name}:{ord_v}")
        seen.add(ord_v)
        if ord_v != idx:
            raise RuntimeError(f"package_ord_mismatch:{part_name}:expected={idx}:got={ord_v}")


def verify_package_manifest(pkg_root: Path) -> dict:
    """Validate Colab train/validation package. Standalone — no experiment_data import.

    Manifest self-hashes prove package internal integrity only; they are not by
    themselves a Lock A membership proof for local split IDs.
    """
    man_path = pkg_root / "data" / "partition_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))

    protocol = man.get("protocol")
    if protocol not in ("normal", "heldout"):
        raise RuntimeError("package_protocol_invalid")

    partitions_included = set(man.get("partitions_included", []))
    partitions_excluded = set(man.get("partitions_excluded", []))
    if partitions_included != {"train", "validation"}:
        raise RuntimeError("package_partitions_included_invalid")
    if partitions_excluded != {"test"}:
        raise RuntimeError("package_partitions_excluded_invalid")
    if man.get("final_test_access") != "FORBIDDEN":
        raise RuntimeError("package_final_test_flag_invalid")

    exp_counts = PACKAGE_COUNTS_EXPECTED[protocol]
    counts = man.get("counts", {})
    if (
        counts.get("train") != exp_counts["train"]
        or counts.get("validation") != exp_counts["validation"]
    ):
        raise RuntimeError("package_count_mismatch")
    if counts.get("test_excluded_expected") != exp_counts["test_excluded_expected"]:
        raise RuntimeError("package_test_excluded_expected_mismatch")

    if (pkg_root / "data" / "test.jsonl.gz").exists():
        raise RuntimeError("test_file_present_in_package")

    expected_lock_fp = LOCK_A_PARTITION_FINGERPRINTS[protocol]
    lock_fp = man.get("lock_a_partition_fingerprint_verified")
    if lock_fp != expected_lock_fp:
        raise RuntimeError("package_lock_a_fingerprint_mismatch")

    train = load_jsonl_gz(pkg_root / "data" / "train.jsonl.gz")
    val = load_jsonl_gz(pkg_root / "data" / "validation.jsonl.gz")
    if len(train) != counts["train"] or len(val) != counts["validation"]:
        raise RuntimeError("package_row_count_mismatch")

    for part_name, rows in (("train", train), ("validation", val)):
        for idx, row in enumerate(rows):
            _assert_strict_binary_label(row.get("label"), part_name=part_name, idx=idx)
        _assert_ord_sequence(rows, part_name=part_name)

    train_texts = [r["text"] for r in train]
    val_texts = [r["text"] for r in val]
    overlap = set(train_texts) & set(val_texts)
    if overlap:
        raise RuntimeError(f"package_train_validation_exact_text_overlap:{len(overlap)}")

    file_checks: dict[str, bool] = {}
    files_meta = man.get("files", {})
    for part_name, rows in (("train", train), ("validation", val)):
        computed = _sha256_jsonl_content(rows)
        expected = files_meta.get(part_name, {}).get("sha256")
        if computed != expected:
            raise RuntimeError(f"package_file_content_hash_mismatch:{part_name}")
        file_checks[part_name] = True

    train_texts_hash = _sha256_text_lines(train_texts)
    val_texts_hash = _sha256_text_lines(val_texts)
    if train_texts_hash != man.get("train_texts_sha256"):
        raise RuntimeError("package_train_texts_hash_mismatch")
    if val_texts_hash != man.get("validation_texts_sha256"):
        raise RuntimeError("package_validation_texts_hash_mismatch")

    train_labels_hash = _sha256_text_lines([str(r["label"]) for r in train])
    val_labels_hash = _sha256_text_lines([str(r["label"]) for r in val])
    if train_labels_hash != man.get("train_labels_sha256"):
        raise RuntimeError("package_train_labels_hash_mismatch")
    if val_labels_hash != man.get("validation_labels_sha256"):
        raise RuntimeError("package_validation_labels_hash_mismatch")

    verification = {
        "protocol": protocol,
        "partitions_included": sorted(partitions_included),
        "partitions_excluded": sorted(partitions_excluded),
        "final_test_access": man.get("final_test_access"),
        "counts": counts,
        "lock_a_partition_fingerprint_verified": lock_fp,
        "lock_a_fingerprint_note": (
            "Fingerprint constant matched against packaged manifest only; "
            "not a substitute for local Lock A membership validation."
        ),
        "file_content_sha256_ok": file_checks,
        "train_texts_sha256_ok": True,
        "validation_texts_sha256_ok": True,
        "train_labels_sha256_ok": True,
        "validation_labels_sha256_ok": True,
        "labels_binary_only": True,
        "train_validation_exact_text_overlap": 0,
        "test_jsonl_absent": True,
        "group_map_fingerprint_present": "group_map_fingerprint" in man,
        "group_membership_proven": False,
        "group_map_fingerprint_note": (
            "group_map_fingerprint in manifest is informational; "
            "group membership is not proven by this package verifier alone."
        ),
    }
    if "group_map_fingerprint" in man:
        verification["group_map_fingerprint"] = man["group_map_fingerprint"]

    return {
        "manifest": man,
        "train": train,
        "validation": val,
        "verification": verification,
    }


def env_report() -> dict:
    import platform
    import shutil
    import torch

    total, used, free = shutil.disk_usage("/")
    report = {
        "generated_at_utc": utc_now(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "disk_free_gb": round(free / (1024**3), 2),
        "disk_total_gb": round(total / (1024**3), 2),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        report["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "total_memory_gib": round(props.total_memory / (1024**3), 2),
            "mem_get_info_free_gib": round(free_b / (1024**3), 2),
            "mem_get_info_total_gib": round(total_b / (1024**3), 2),
        }
    return report


@dataclass
class TrainConfig:
    learning_rate: float = 2e-5
    max_seq_length: int = 128
    physical_batch_size: int = 8
    gradient_accumulation: int = 1
    max_epochs: int = 3
    early_stopping_patience: int = 1
    mixed_precision: bool = False
    gradient_checkpointing: bool = False
    num_workers: int = 2


def _build_loader(texts, labels, tokenizer, cfg: TrainConfig, shuffle: bool):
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
            padding=True,
            truncation=True,
            max_length=cfg.max_seq_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(ys, dtype=torch.long)
        return enc

    g = torch.Generator()
    g.manual_seed(SPLIT_SEED)
    return DataLoader(
        _DS(texts, labels),
        batch_size=cfg.physical_batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=g if shuffle else None,
        num_workers=cfg.num_workers,
    )


def _evaluate(model, loader, device):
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
            preds.extend(int(x) for x in pred.cpu().tolist())
            golds.extend(int(x) for x in labels.cpu().tolist())
    return golds, preds, time.perf_counter() - t0


def run_t4_pilot(pkg_root: Path, out_dir: Path) -> dict:
    """FP32 then FP16 multi-step pilots with real shapes and CUDA sync timing."""
    import torch
    from torch.optim import AdamW
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    verified = verify_package_manifest(pkg_root)
    sample_texts = [r["text"] for r in verified["train"][:64]]
    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)

    def one_pilot(name: str, batch_size: int, accum: int, use_fp16: bool, grad_ckpt: bool) -> dict:
        torch.cuda.empty_cache() if device.type == "cuda" else None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=2)
        model.to(device)
        if grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        model.train()
        optim = AdamW(model.parameters(), lr=2e-5)
        scaler = torch.cuda.amp.GradScaler(enabled=use_fp16 and device.type == "cuda")
        # Build a tiny repeated batch from real package texts
        texts = (sample_texts * ((batch_size // max(1, len(sample_texts))) + 1))[:batch_size]
        labels = torch.tensor([1 if i % 2 else 0 for i in range(batch_size)], device=device)
        enc = tok(
            texts,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        shape = {k: list(v.shape) for k, v in enc.items()}
        assert shape["input_ids"] == [batch_size, 128], shape

        step_times = []
        losses = []
        oom = False
        try:
            optim.zero_grad(set_to_none=True)
            for step in range(4):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.cuda.amp.autocast(enabled=use_fp16 and device.type == "cuda"):
                    out_m = model(**enc, labels=labels)
                    loss = out_m.loss / accum
                if use_fp16 and device.type == "cuda":
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if (step + 1) % accum == 0:
                    if use_fp16 and device.type == "cuda":
                        scaler.step(optim)
                        scaler.update()
                    else:
                        optim.step()
                    optim.zero_grad(set_to_none=True)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t0)
                lv = float(loss.detach().float().cpu()) * accum
                losses.append(lv)
                if not math.isfinite(lv):
                    raise RuntimeError("non_finite_loss")
            # Checkpoint probe
            ckpt_path = out_dir / f"pilot_{name}.pt"
            payload = {"model": model.state_dict(), "optim": optim.state_dict()}
            torch.save(payload, ckpt_path)
            loaded = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(loaded["model"])
            ckpt_ok = True
            ckpt_size = ckpt_path.stat().st_size
            ckpt_path.unlink(missing_ok=True)
        except RuntimeError as exc:
            msg = str(exc).lower()
            oom = "out of memory" in msg
            return {
                "name": name,
                "ok": False,
                "oom": oom,
                "error": f"{type(exc).__name__}:{exc}",
                "batch_size": batch_size,
                "gradient_accumulation": accum,
                "fp16": use_fp16,
                "gradient_checkpointing": grad_ckpt,
            }

        mem = {}
        if device.type == "cuda":
            mem = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
            }
        del optim, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "name": name,
            "ok": True,
            "oom": False,
            "batch_size": batch_size,
            "gradient_accumulation": accum,
            "effective_batch_size": batch_size * accum,
            "fp16": use_fp16,
            "gradient_checkpointing": grad_ckpt,
            "input_tensor_shape": shape,
            "step_seconds": step_times,
            "mean_step_seconds": sum(step_times) / len(step_times),
            "losses": losses,
            "loss_finite": all(math.isfinite(x) for x in losses),
            "checkpoint_reload_ok": ckpt_ok,
            "checkpoint_size_bytes": ckpt_size,
            "memory": mem,
            "device": str(device),
        }

    pilots = [
        one_pilot("fp32_bs8_acc1", 8, 1, False, False),
        one_pilot("fp16_bs8_acc1", 8, 1, True, False),
    ]
    if not pilots[0]["ok"] or pilots[0].get("oom"):
        pilots.append(one_pilot("fp32_bs4_acc2", 4, 2, False, False))
    if not any(p.get("ok") for p in pilots):
        pilots.append(one_pilot("fp16_bs4_acc2", 4, 2, True, False))

    ok_pilots = [p for p in pilots if p.get("ok")]
    chosen = None
    if ok_pilots:
        # Prefer fastest stable with effective batch 8
        eff8 = [p for p in ok_pilots if p.get("effective_batch_size") == 8]
        pool = eff8 or ok_pilots
        chosen = min(pool, key=lambda p: p.get("mean_step_seconds", 1e9))

    revision = {
        "revision_id": "R9_BERTURK_COLAB_T4_REVISION_V1",
        "created_at_utc": utc_now(),
        "preserves_lock_a": True,
        "hardware": env_report(),
        "pilots": pilots,
        "selected": chosen,
        "early_stopping_semantics": {
            "r6_patience": 1,
            "colab_rule": "epochs_no_improve >= patience",
            "local_mx550_historical_rule": "epochs_no_improve > patience",
            "note": (
                "Bit-identical results across GPU/precision are NOT claimed. "
                "Same protocol, seed, and selection metric are preserved."
            ),
        },
        "nondeterminism_note": (
            "CUDA / mixed precision / hardware differences can change training "
            "trajectories; do not claim bitwise reproducibility vs MX550."
        ),
    }
    (out_dir / "t4_pilot_revision.json").write_text(
        json.dumps(revision, indent=2) + "\n", encoding="utf-8"
    )
    return revision


def save_full_checkpoint(
    path: Path,
    *,
    model,
    optim,
    scheduler,
    epoch: int,
    global_step: int,
    best_macro: float,
    cfg: TrainConfig,
    scaler=None,
) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optim.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "best_macro": best_macro,
        "config": cfg.__dict__,
        "rng": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "resume_supported": True,
        "note": "Includes optimizer/scheduler/scaler/RNG for resume.",
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_protocol_from_package(
    pkg_root: Path,
    out_dir: Path,
    *,
    cfg: TrainConfig | None = None,
    lr_candidates: list[float] | None = None,
) -> dict:
    """Full validation selection training for one protocol package."""
    import torch
    from torch.optim import AdamW
    from tqdm.auto import tqdm
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    verified = verify_package_manifest(pkg_root)
    man = verified["manifest"]
    protocol = man["protocol"]
    train_rows = verified["train"]
    val_rows = verified["validation"]
    x_train = [r["text"] for r in train_rows]
    y_train = [int(r["label"]) for r in train_rows]
    x_val = [r["text"] for r in val_rows]
    y_val = [int(r["label"]) for r in val_rows]

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    lr_candidates = lr_candidates or [2e-5, 3e-5]
    cfg = cfg or TrainConfig()
    trials = []
    candidates = []

    for lr in lr_candidates:
        set_seeds(SPLIT_SEED)
        trial_cfg = TrainConfig(**{**cfg.__dict__, "learning_rate": lr})
        trial_id = f"lr{lr}_bs{trial_cfg.physical_batch_size}_acc{trial_cfg.gradient_accumulation}"
        trial_dir = out_dir / "trials" / trial_id
        trial_dir.mkdir(parents=True, exist_ok=True)
        best_path = trial_dir / "best.pt"
        resume_path = trial_dir / "resume.pt"

        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                CHECKPOINT, num_labels=2
            )
            model.to(device)
            if trial_cfg.gradient_checkpointing and hasattr(
                model, "gradient_checkpointing_enable"
            ):
                model.gradient_checkpointing_enable()
            optim = AdamW(model.parameters(), lr=lr)
            train_loader = _build_loader(x_train, y_train, tok, trial_cfg, True)
            val_loader = _build_loader(x_val, y_val, tok, trial_cfg, False)
            steps_per_epoch = math.ceil(len(train_loader) / trial_cfg.gradient_accumulation)
            total_steps = steps_per_epoch * trial_cfg.max_epochs
            sched = get_linear_schedule_with_warmup(
                optim, num_warmup_steps=0, num_training_steps=total_steps
            )
            scaler = torch.cuda.amp.GradScaler(
                enabled=trial_cfg.mixed_precision and device.type == "cuda"
            )

            best_macro = -1.0
            best_metrics = None
            best_pred = None
            epochs_no_improve = 0
            history = []
            global_step = 0
            t0 = time.perf_counter()

            for epoch in range(1, trial_cfg.max_epochs + 1):
                model.train()
                optim.zero_grad(set_to_none=True)
                running = 0.0
                micro = 0
                pbar = tqdm(
                    train_loader,
                    desc=f"{protocol} lr={lr} epoch={epoch}/{trial_cfg.max_epochs}",
                )
                epoch_start = time.perf_counter()
                for step_i, batch in enumerate(pbar, start=1):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    with torch.cuda.amp.autocast(
                        enabled=trial_cfg.mixed_precision and device.type == "cuda"
                    ):
                        loss = model(**batch).loss / trial_cfg.gradient_accumulation
                    if trial_cfg.mixed_precision and device.type == "cuda":
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    running += float(loss.detach().float().cpu()) * trial_cfg.gradient_accumulation
                    micro += 1
                    if (
                        step_i % trial_cfg.gradient_accumulation == 0
                        or step_i == len(train_loader)
                    ):
                        if trial_cfg.mixed_precision and device.type == "cuda":
                            scaler.step(optim)
                            scaler.update()
                        else:
                            optim.step()
                        sched.step()
                        optim.zero_grad(set_to_none=True)
                        global_step += 1
                    elapsed = time.perf_counter() - epoch_start
                    done = step_i
                    total_b = len(train_loader)
                    eta = (elapsed / done) * (total_b - done) if done else None
                    mem = (
                        torch.cuda.max_memory_allocated(0) / (1024**2)
                        if device.type == "cuda"
                        else None
                    )
                    pbar.set_postfix(
                        loss=f"{running / max(1, micro):.4f}",
                        eta_s=f"{eta:.0f}" if eta is not None else "?",
                        gpu_mib=f"{mem:.0f}" if mem is not None else "-",
                    )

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
                improved = metrics["macro_f1"] > best_macro
                if improved:
                    best_macro = metrics["macro_f1"]
                    best_metrics = metrics
                    best_pred = preds
                    epochs_no_improve = 0
                    save_full_checkpoint(
                        best_path,
                        model=model,
                        optim=optim,
                        scheduler=sched,
                        epoch=epoch,
                        global_step=global_step,
                        best_macro=best_macro,
                        cfg=trial_cfg,
                        scaler=scaler,
                    )
                else:
                    epochs_no_improve += 1
                # Always refresh resume checkpoint
                save_full_checkpoint(
                    resume_path,
                    model=model,
                    optim=optim,
                    scheduler=sched,
                    epoch=epoch,
                    global_step=global_step,
                    best_macro=best_macro,
                    cfg=trial_cfg,
                    scaler=scaler,
                )
                # R6 patience=1 → stop after one non-improving epoch
                if epochs_no_improve >= trial_cfg.early_stopping_patience:
                    break

            train_seconds = time.perf_counter() - t0
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            golds2, preds2, reload_s = _evaluate(model, val_loader, device)
            if preds2 != best_pred:
                raise RuntimeError("checkpoint_reload_prediction_mismatch")
            metrics_reload = tm.compute_classification_metrics(
                golds2, preds2, scope="VALIDATION"
            )
            cand = {
                "learning_rate": lr,
                "max_seq_length": trial_cfg.max_seq_length,
                "physical_batch_size": trial_cfg.physical_batch_size,
                "gradient_accumulation_steps": trial_cfg.gradient_accumulation,
                "effective_batch_size": trial_cfg.physical_batch_size
                * trial_cfg.gradient_accumulation,
                "mixed_precision": trial_cfg.mixed_precision,
                "macro_f1": metrics_reload["macro_f1"],
                "phishing_class_f1": metrics_reload["phishing_class_f1"],
                "complexity": float(trial_cfg.max_seq_length),
                "c_or_lr": float(lr),
                "metrics": metrics_reload,
                "train_seconds": train_seconds,
                "inference_seconds": reload_s,
                "history": history,
                "checkpoint": str(best_path),
                "resume_checkpoint": str(resume_path),
            }
            candidates.append(cand)
            trials.append({"trial_id": trial_id, "status": "ok", "macro_f1": cand["macro_f1"]})
            del model, optim
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            trials.append(
                {
                    "trial_id": trial_id,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:300],
                }
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if not candidates:
        report = {
            "stage": "R9_COLAB",
            "protocol": protocol,
            "status": "FAILED",
            "trials": trials,
            "scope": "VALIDATION",
            "final_test_used": False,
            "generated_at_utc": utc_now(),
        }
        (out_dir / "selection_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report

    selection = tm.select_best_by_macro_f1(candidates)
    best = selection["selected"]
    report = {
        "stage": "R9_COLAB",
        "protocol": protocol,
        "status": "TRAINED",
        "scope": "VALIDATION",
        "package_protocol": protocol,
        "selected_hyperparameters": {
            "learning_rate": best["learning_rate"],
            "max_seq_length": best["max_seq_length"],
            "physical_batch_size": best["physical_batch_size"],
            "gradient_accumulation_steps": best["gradient_accumulation_steps"],
            "effective_batch_size": best["effective_batch_size"],
            "mixed_precision": best["mixed_precision"],
            "max_epochs": cfg.max_epochs,
            "early_stopping_patience": cfg.early_stopping_patience,
            "early_stopping_rule": "epochs_no_improve >= patience",
        },
        "selection": {
            "primary_metric": "validation_macro_f1",
            "tie_breakers": selection["tie_breakers"],
            "macro_f1": best["macro_f1"],
            "phishing_class_f1": best["phishing_class_f1"],
        },
        "validation_metrics": best["metrics"],
        "trials": trials,
        "history": best["history"],
        "train_seconds_selected": best["train_seconds"],
        "inference_seconds_selected": best["inference_seconds"],
        "checkpoint": best["checkpoint"],
        "resume_checkpoint": best["resume_checkpoint"],
        "final_test_used": False,
        "environment": env_report(),
        "generated_at_utc": utc_now(),
    }
    (out_dir / "selection_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report

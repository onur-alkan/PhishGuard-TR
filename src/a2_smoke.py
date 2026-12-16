#!/usr/bin/env python3
"""A2 smoke tests for classic models and BERTurk feasibility.

Uses synthetic text only (or tiny train-sample slices without publishing IDs).
Does not run hyperparameter search or produce final-test scores.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def smoke_word_lr(out: dict) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.pipeline import Pipeline
    import joblib

    texts_train = [
        "siparis onaylandi tesekkurler",
        "hesap bilginizi hemen guncelleyin",
        "toplanti yarın saat onda",
        "kredi karti dogrulama linki",
        "ders kayitlari acildi",
        "parola sifirla acil islem",
    ]
    y_train = [0, 1, 0, 1, 0, 1]
    texts_val = ["tesekkurler siparis", "acil sifre guncelle"]
    y_val = [0, 1]
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1),
            ),
            (
                "clf",
                LogisticRegression(max_iter=200, class_weight="balanced"),
            ),
        ]
    )
    t0 = time.perf_counter()
    pipe.fit(texts_train, y_train)
    pred = pipe.predict(texts_val)
    macro = float(f1_score(y_val, pred, average="macro"))
    path = project_root() / "experiments" / "a2" / "local" / "smoke_word_lr.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    loaded = joblib.load(path)
    pred2 = loaded.predict(texts_val)
    path.unlink(missing_ok=True)
    out["word_tfidf_logreg"] = {
        "ok": list(pred) == list(pred2),
        "macro_f1_smoke_only": macro,
        "fit_transform_predict": True,
        "save_load_ok": list(pred) == list(pred2),
        "vectorizer_fit_on_train_only": True,
        "text_only_input": True,
        "elapsed_seconds": time.perf_counter() - t0,
        "note": "Synthetic smoke only; not validation/test protocol scores.",
    }


def smoke_char_svm(out: dict) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    from sklearn.metrics import f1_score
    from sklearn.pipeline import Pipeline
    import joblib

    texts_train = [
        "siparis onaylandi tesekkurler",
        "hesap bilginizi hemen guncelleyin",
        "toplanti yarın saat onda",
        "kredi karti dogrulama linki",
        "ders kayitlari acildi",
        "parola sifirla acil islem",
    ]
    y_train = [0, 1, 0, 1, 0, 1]
    texts_val = ["tesekkurler siparis", "acil sifre guncelle"]
    y_val = [0, 1]
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1),
            ),
            ("clf", LinearSVC(class_weight="balanced")),
        ]
    )
    t0 = time.perf_counter()
    pipe.fit(texts_train, y_train)
    pred = pipe.predict(texts_val)
    macro = float(f1_score(y_val, pred, average="macro"))
    path = project_root() / "experiments" / "a2" / "local" / "smoke_char_svm.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    loaded = joblib.load(path)
    pred2 = loaded.predict(texts_val)
    path.unlink(missing_ok=True)
    out["char_tfidf_linearsvc"] = {
        "ok": list(pred) == list(pred2),
        "macro_f1_smoke_only": macro,
        "fit_transform_predict": True,
        "save_load_ok": list(pred) == list(pred2),
        "vectorizer_fit_on_train_only": True,
        "text_only_input": True,
        "elapsed_seconds": time.perf_counter() - t0,
        "note": "Synthetic smoke only; not validation/test protocol scores.",
    }


def smoke_berturk(out: dict, cache_dir: Path) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ckpt = "dbmdz/bert-base-turkish-cased"
    device_info = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        device_info["name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        device_info["total_memory_bytes"] = int(props.total_memory)
        device_info["total_memory_mb"] = round(props.total_memory / (1024**2), 1)
        device_info["allocated_mb_before"] = round(
            torch.cuda.memory_allocated(0) / (1024**2), 1
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["TRANSFORMERS_CACHE"] = str(cache_dir / "transformers")
    os.environ["HF_HUB_CACHE"] = str(cache_dir / "hub")

    t_dl = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=2)
    download_s = time.perf_counter() - t_dl

    texts = [
        "Siparişiniz onaylandı, teşekkür ederiz.",
        "Hesap bilgilerinizi hemen güncelleyin.",
    ]
    labels = torch.tensor([0, 1])

    trials = []
    for seq_len, batch_note in ((64, "seq64"), (128, "seq128")):
        for use_cuda in ([True, False] if torch.cuda.is_available() else [False]):
            entry = {
                "seq_len": seq_len,
                "device": "cuda" if use_cuda else "cpu",
                "ok": False,
            }
            try:
                device = torch.device("cuda" if use_cuda else "cpu")
                if use_cuda:
                    torch.cuda.empty_cache()
                m = model.to(device)
                m.train()
                enc = tok(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=seq_len,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                y = labels.to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=2e-5)
                t0 = time.perf_counter()
                out_fwd = m(**enc, labels=y)
                loss = out_fwd.loss
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                m.eval()
                with torch.no_grad():
                    logits = m(**enc).logits
                    pred = logits.argmax(dim=-1)
                # checkpoint save/load smoke (local only; delete after)
                ckpt_path = (
                    project_root()
                    / "experiments"
                    / "a2"
                    / "local"
                    / f"smoke_berturk_{batch_note}_{entry['device']}"
                )
                ckpt_path.mkdir(parents=True, exist_ok=True)
                m.cpu()
                m.save_pretrained(ckpt_path)
                tok.save_pretrained(ckpt_path)
                reloaded = AutoModelForSequenceClassification.from_pretrained(ckpt_path)
                # cleanup smoke weights
                for p in ckpt_path.rglob("*"):
                    if p.is_file():
                        p.unlink()
                for p in sorted(ckpt_path.rglob("*"), reverse=True):
                    if p.is_dir():
                        p.rmdir()
                ckpt_path.rmdir()
                entry.update(
                    {
                        "ok": True,
                        "loss": float(loss.detach().cpu()),
                        "pred": [int(x) for x in pred.detach().cpu().tolist()],
                        "elapsed_seconds": time.perf_counter() - t0,
                        "save_load_ok": True,
                        "oom": False,
                    }
                )
                if use_cuda:
                    entry["allocated_mb_after"] = round(
                        torch.cuda.memory_allocated(0) / (1024**2), 1
                    )
                    entry["max_allocated_mb"] = round(
                        torch.cuda.max_memory_allocated(0) / (1024**2), 1
                    )
                    torch.cuda.empty_cache()
            except RuntimeError as exc:
                msg = str(exc).lower()
                entry["ok"] = False
                entry["oom"] = "out of memory" in msg or "cuda" in msg and "memory" in msg
                entry["error"] = type(exc).__name__
                entry["error_detail"] = str(exc)[:300]
                if use_cuda:
                    torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                entry["ok"] = False
                entry["oom"] = False
                entry["error"] = type(exc).__name__
                entry["error_detail"] = str(exc)[:300]
            trials.append(entry)

    gpu_ok = any(t["ok"] and t["device"] == "cuda" for t in trials)
    cpu_ok = any(t["ok"] and t["device"] == "cpu" for t in trials)
    out["berturk"] = {
        "checkpoint": ckpt,
        "download_elapsed_seconds": download_s,
        "cache_dir": str(cache_dir),
        "device_info": device_info,
        "trials": trials,
        "gpu_forward_backward_ok": gpu_ok,
        "cpu_forward_backward_ok": cpu_ok,
        "feasible_for_limited_finetune": bool(gpu_ok or cpu_ok),
        "recommendation": (
            "Prefer seq_len<=128, batch=1–2, grad_accumulation>=4 on MX550 2GB; "
            "CPU fallback viable for smoke; full R9 may need external GPU."
            if (gpu_ok or cpu_ok)
            else "BERTurk smoke failed on both devices; see trial errors."
        ),
        "note": "Smoke only; do not reuse smoke checkpoint for real experiments.",
    }


def main() -> int:
    root = project_root()
    out_dir = root / "results" / "a2"
    out_dir.mkdir(parents=True, exist_ok=True)
    local = root / "experiments" / "a2" / "local"
    local.mkdir(parents=True, exist_ok=True)
    (local / ".gitkeep").write_text("", encoding="utf-8")

    report: dict = {
        "stage": "A2_SMOKE",
        "generated_at_utc": _now(),
        "python": None,
        "imports": {},
    }
    try:
        import sys
        import numpy
        import scipy
        import pandas
        import sklearn
        import torch
        import transformers

        report["python"] = sys.version
        report["imports"] = {
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "pandas": pandas.__version__,
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "transformers": transformers.__version__,
        }
        smoke_word_lr(report)
        smoke_char_svm(report)
        smoke_berturk(report, cache_dir=local / "hf_cache")
    except Exception as exc:  # noqa: BLE001
        report["fatal_error"] = {
            "type": type(exc).__name__,
            "detail": str(exc)[:500],
            "traceback": traceback.format_exc()[-2000:],
        }

    path = out_dir / "a2_smoke_evidence.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report.get(k) for k in ("imports", "word_tfidf_logreg", "char_tfidf_linearsvc")}, indent=2))
    b = report.get("berturk") or {}
    print(
        "berturk gpu_ok",
        b.get("gpu_forward_backward_ok"),
        "cpu_ok",
        b.get("cpu_forward_backward_ok"),
    )
    return 0 if not report.get("fatal_error") else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""R7 — Word TF-IDF + Logistic Regression (Normal + Education held-out).

Train-only vectorizer fit. Validation Macro-F1 selection. No final test.
"""

from __future__ import annotations

import json
import time
import warnings
from itertools import product
from pathlib import Path
from typing import Any

import experiment_data as ed
import training_common as tc
import training_metrics as tm


MODEL_ID = "word_tfidf_logreg"
SEARCH_SPACE = {
    "word_ngram_range": [(1, 1), (1, 2)],
    "min_df": [2, 5],
    "max_features": [50000, 100000],
    "C": [0.25, 1.0, 4.0],
    "class_weight": [None, "balanced"],
}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def compare_search_space_to_lock(root: Path | None = None) -> dict:
    root = root or project_root()
    cfg = json.loads(
        (root / "results/r6/r6_protocol_config.json").read_text(encoding="utf-8")
    )
    locked = next(m for m in cfg["models"] if m["id"] == MODEL_ID)["search_space"]
    # Normalize tuples/lists
    local = {
        "word_ngram_range": [list(x) for x in SEARCH_SPACE["word_ngram_range"]],
        "min_df": list(SEARCH_SPACE["min_df"]),
        "max_features": list(SEARCH_SPACE["max_features"]),
        "C": list(SEARCH_SPACE["C"]),
        "class_weight": list(SEARCH_SPACE["class_weight"]),
    }
    match = local == {
        "word_ngram_range": locked["word_ngram_range"],
        "min_df": locked["min_df"],
        "max_features": locked["max_features"],
        "C": locked["C"],
        "class_weight": locked["class_weight"],
    }
    return {"ok": match, "local": local, "locked": locked}


def _complexity(ngram, max_features: int) -> float:
    width = ngram[1] - ngram[0] + 1
    return float(max_features) * width


def _safe_trial_error(exc: BaseException) -> dict[str, str]:
    """Record failure type/message without texts, IDs, or raw metadata."""
    msg = str(exc)
    # Bound length; strip accidental multiline corpus dumps.
    if len(msg) > 300:
        msg = msg[:300] + "..."
    return {
        "error_type": type(exc).__name__,
        "error_message": msg,
        "error": f"{type(exc).__name__}:{msg}",
    }


def _is_better_candidate(cand: dict, best: dict | None) -> bool:
    if best is None:
        return True
    return tm.select_best_by_macro_f1([cand, best])["selected"] is cand


def run_protocol(
    protocol: str,
    *,
    root: Path | None = None,
    preflight: dict | None = None,
) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    import joblib
    import numpy as np

    root = root or project_root()
    space_check = compare_search_space_to_lock(root)
    if not space_check["ok"]:
        raise RuntimeError(f"search_space_mismatch_vs_lock_A:{space_check}")

    tc.assert_disk_headroom(root=root, upcoming_write_bytes=200 * 1024 * 1024)
    tracker = tc.PeakTracker()
    tracker.sample("start")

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
    tracker.sample("data_loaded")

    out_dir = root / "experiments" / "r7_r9" / "local" / MODEL_ID / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = root / "results" / "r7_r9" / MODEL_ID / protocol
    results_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict] = []
    trials: list[dict] = []
    best: dict | None = None

    vec_keys = list(
        product(
            SEARCH_SPACE["word_ngram_range"],
            SEARCH_SPACE["min_df"],
            SEARCH_SPACE["max_features"],
        )
    )
    clf_keys = list(product(SEARCH_SPACE["C"], SEARCH_SPACE["class_weight"]))

    tc.set_global_seeds(tc.SPLIT_SEED)
    t_search0 = time.perf_counter()

    for ngram, min_df, max_features in vec_keys:
        # Fit each vectorizer config once; do not retain all matrices in RAM.
        vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=ngram,
            min_df=min_df,
            max_features=max_features,
        )
        t0 = time.perf_counter()
        xtr = vec.fit_transform(x_train)
        xva = vec.transform(x_val)
        fit_s = time.perf_counter() - t0
        vocab_size = int(len(vec.vocabulary_))
        tracker.sample(f"vec_fit_{(ngram, min_df, max_features)}")

        for C, class_weight in clf_keys:
            cfg = {
                "word_ngram_range": list(ngram),
                "min_df": min_df,
                "max_features": max_features,
                "C": C,
                "class_weight": class_weight,
            }
            trial: dict[str, Any] = {"config": cfg, "status": "pending"}
            try:
                # n_jobs removed: no effect since sklearn 1.8; FutureWarning noise only.
                clf = LogisticRegression(
                    C=C,
                    class_weight=class_weight,
                    max_iter=2000,
                    solver="saga",
                    random_state=tc.SPLIT_SEED,
                )
                t0 = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    clf.fit(xtr, y_train)
                train_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                pred = clf.predict(xva)
                infer_s = time.perf_counter() - t1
                metrics = tm.compute_classification_metrics(y_val, pred, scope="VALIDATION")
                n_iter = getattr(clf, "n_iter_", None)
                if n_iter is not None:
                    n_iter = int(np.max(n_iter)) if hasattr(n_iter, "__len__") else int(n_iter)
                converged = True
                warn_msgs = [str(w.message) for w in caught][:5]
                if any(
                    getattr(w, "category", type).__name__ == "ConvergenceWarning"
                    for w in caught
                ):
                    converged = False
                cand = {
                    **cfg,
                    "macro_f1": metrics["macro_f1"],
                    "phishing_class_f1": metrics["phishing_class_f1"],
                    "complexity": _complexity(ngram, max_features),
                    "c_or_lr": float(C),
                    "vocab_size": vocab_size,
                    "metrics": metrics,
                    "train_seconds": train_s + fit_s,
                    "inference_seconds": infer_s,
                    "converged": converged,
                    "n_iter": n_iter,
                    "warnings": warn_msgs,
                }
                candidates.append(dict(cand))
                if _is_better_candidate(cand, best):
                    # Drop previous best heavy objects before retaining the new ones.
                    if best is not None:
                        best.pop("_clf", None)
                        best.pop("_vectorizer", None)
                        best.pop("_pred", None)
                    cand["_clf"] = clf
                    cand["_vectorizer"] = vec
                    cand["_pred"] = pred
                    best = cand
                else:
                    del clf, pred
                trial.update(
                    {
                        "status": "ok",
                        "macro_f1": metrics["macro_f1"],
                        "phishing_class_f1": metrics["phishing_class_f1"],
                        "vocab_size": vocab_size,
                        "train_seconds": train_s + fit_s,
                        "inference_seconds": infer_s,
                        "converged": converged,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                trial.update({"status": "failed", **_safe_trial_error(exc)})
            trials.append(trial)
            tracker.sample("trial")

        # Release sparse matrices for this vectorizer config.
        del xtr, xva
        if best is None or best.get("_vectorizer") is not vec:
            del vec

    search_seconds = time.perf_counter() - t_search0
    if best is None:
        fail_report = {
            "stage": "R7",
            "model_id": MODEL_ID,
            "protocol": protocol,
            "scope": "VALIDATION",
            "status": "FAILED",
            "reason": f"no_successful_trials:{protocol}",
            "search_space_match_lock_a": space_check["ok"],
            "n_trials": len(trials),
            "n_success": 0,
            "n_failed": sum(1 for t in trials if t["status"] == "failed"),
            "trials": trials,
            "final_test_used": False,
            "search_seconds_total": search_seconds,
            "peak_ram": tracker.summary(),
            "generated_at_utc": tc.utc_now(),
        }
        tc.atomic_write_json(results_dir / "selection_report.json", fail_report)
        raise RuntimeError(f"no_successful_trials:{protocol}")

    selection = tm.select_best_by_macro_f1(candidates)

    from sklearn.pipeline import Pipeline

    pipe = Pipeline(
        [
            ("tfidf", best["_vectorizer"]),
            ("clf", best["_clf"]),
        ]
    )
    model_path = out_dir / "best_pipeline.joblib"
    tc.assert_disk_headroom(root=root, upcoming_write_bytes=150 * 1024 * 1024)
    joblib.dump(pipe, model_path)
    model_sha = tc.sha256_file(model_path)
    model_size = tc.file_size(model_path)

    # Reload equivalence
    loaded = joblib.load(model_path)
    t_rel = time.perf_counter()
    pred_reload = loaded.predict(x_val)
    reload_infer_s = time.perf_counter() - t_rel
    pred_match = list(map(int, pred_reload)) == list(map(int, best["_pred"]))
    if not pred_match:
        raise RuntimeError("reload_prediction_mismatch")

    selected_hyper = {
        "word_ngram_range": best["word_ngram_range"],
        "min_df": best["min_df"],
        "max_features": best["max_features"],
        "C": best["C"],
        "class_weight": best["class_weight"],
    }
    report = {
        "stage": "R7",
        "model_id": MODEL_ID,
        "protocol": protocol,
        "scope": "VALIDATION",
        "search_space_match_lock_a": space_check["ok"],
        "n_trials": len(trials),
        "n_success": sum(1 for t in trials if t["status"] == "ok"),
        "n_failed": sum(1 for t in trials if t["status"] == "failed"),
        "trials": [
            {k: v for k, v in t.items() if not k.startswith("_")} for t in trials
        ],
        "selected_hyperparameters": selected_hyper,
        "selection": {
            "primary_metric": "validation_macro_f1",
            "tie_breakers": selection["tie_breakers"],
            "note": selection["note"],
            "macro_f1": best["macro_f1"],
            "phishing_class_f1": best["phishing_class_f1"],
        },
        "validation_metrics": best["metrics"],
        "vocab_size": best["vocab_size"],
        "train_seconds_selected": best["train_seconds"],
        "inference_seconds_selected": best["inference_seconds"],
        "reload_inference_seconds": reload_infer_s,
        "search_seconds_total": search_seconds,
        "model_size_bytes": model_size,
        "checkpoint_sha256": model_sha,
        "converged": best["converged"],
        "n_iter": best["n_iter"],
        "peak_ram": tracker.summary(),
        "reload_prediction_match": pred_match,
        "vectorizer_fit_on_train_only": True,
        "final_test_used": False,
        "disk_after": tc.disk_free_bytes(root),
        "generated_at_utc": tc.utc_now(),
    }
    # Strip non-serializable from trials already done
    tc.atomic_write_json(results_dir / "selection_report.json", report)
    tc.atomic_write_json(
        out_dir / "run_manifest.json",
        {
            "model_id": MODEL_ID,
            "protocol": protocol,
            "checkpoint": str(model_path.relative_to(root)),
            "checkpoint_sha256": model_sha,
            "selected_hyperparameters": selected_hyper,
            "validation_macro_f1": best["macro_f1"],
        },
    )
    return report


def main() -> int:
    root = project_root()
    pre = ed.preflight_for_training(root)
    reports = {}
    for protocol in ("normal", "heldout"):
        print(f"R7 starting {protocol}", flush=True)
        reports[protocol] = run_protocol(protocol, root=root, preflight=pre)
        print(
            f"R7 done {protocol} macro_f1={reports[protocol]['selection']['macro_f1']:.4f}",
            flush=True,
        )
    summary = {
        "stage": "R7",
        "protocols": {
            k: {
                "macro_f1": v["selection"]["macro_f1"],
                "selected_hyperparameters": v["selected_hyperparameters"],
                "checkpoint_sha256": v["checkpoint_sha256"],
            }
            for k, v in reports.items()
        },
        "generated_at_utc": tc.utc_now(),
    }
    out = root / "results" / "r7_r9" / MODEL_ID
    out.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

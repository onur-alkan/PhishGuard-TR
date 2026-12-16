#!/usr/bin/env python3
"""R12 explainability/error-analysis core helpers (post-hoc; no Lock-B mutation)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

EXPECTED_SUPPORT = {
    "normal": {"n": 2743, "legitimate": 1082, "phishing": 1661},
    "heldout": {"n": 3568, "legitimate": 1444, "phishing": 2124},
}
SAMPLING_SEED = 42
TOP_K_GLOBAL = 15
TOP_K_LOCAL = 12
MAX_SEQ_LEN = 128
SENSITIVE_FEATURE_RE = re.compile(
    r"(?i)(@|\.com|\.tr|\.net|\.org|http|www\d*|password|şifre|sifre|\d{7,})"
)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def nearly_eq(a: float, b: float, tol: float = 1e-9) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(float(a) - float(b)) <= tol


def metrics_close(a: dict, b: dict, tol: float = 1e-12) -> list[str]:
    issues: list[str] = []
    for k in ("accuracy", "macro_f1"):
        if not nearly_eq(float(a[k]), float(b[k]), tol):
            issues.append(f"{k}_mismatch")
    cm_a = a["confusion_matrix"]["matrix"]
    cm_b = b["confusion_matrix"]["matrix"]
    if cm_a != cm_b:
        issues.append("confusion_matrix_mismatch")
    if int(a["n"]) != int(b["n"]):
        issues.append("n_mismatch")
    return issues


def cond_filename(cid: str) -> str:
    return cid.replace("|", "__").replace(":", "_") + ".json"


def winner_for(model_id: str, protocol: str, winners: dict[tuple[str, str], str]) -> str:
    return winners[(model_id, protocol)]


def flag_sensitive_feature(feat: str) -> bool:
    return bool(SENSITIVE_FEATURE_RE.search(feat))


def safe_feature_label(feat: str) -> str:
    if flag_sensitive_feature(feat):
        return f"[REDACTED_FEATURE len={len(feat)} hash={sha256_bytes(feat.encode())[:12]}]"
    # Keep short character n-grams readable; truncate long tokens.
    if len(feat) > 48:
        return feat[:45] + "..."
    return feat


def privacy_mask_text(text: str, *, max_chars: int = 280) -> dict[str, Any]:
    """Mask identifiers/URLs/emails; return excerpt metadata (never invent content)."""
    raw = text or ""
    masked = raw
    masked = re.sub(
        r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "[EMAIL]",
        masked,
    )
    masked = re.sub(r"(?i)https?://\S+|www\.\S+", "[URL]", masked)
    masked = re.sub(r"\b\d{7,}\b", "[NUM]", masked)
    masked = re.sub(
        r"(?i)\b(iban|tckn|tc\s*kimlik|şifre|sifre|password|otp)\b\s*[:#-]?\s*\S+",
        r"\1 [REDACTED]",
        masked,
    )
    excerpted = len(masked) > max_chars
    excerpt = masked[:max_chars] + ("…" if excerpted else "")
    return {
        "excerpt": excerpt,
        "excerpted": excerpted,
        "masked": True,
        "original_char_len": len(raw),
        "content_sha256_12": sha256_bytes(raw.encode("utf-8"))[:12],
    }


@dataclass
class LocalContributionResult:
    model_id: str
    protocol: str
    condition_id: str
    local_ref: str
    y_true: int
    y_pred: int
    decision_score: float
    intercept: float
    reconstructed_score: float
    residual: float
    positive_features: list[dict]
    negative_features: list[dict]
    error_or_transition: str
    n_nonzero_features: int


def extract_global_coefficients(pipe, *, model_id: str, protocol: str, top_k: int = TOP_K_GLOBAL) -> dict:
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    names = list(vec.get_feature_names_out())
    coef = np.asarray(clf.coef_, dtype=float).reshape(-1)
    intercept = float(np.asarray(clf.intercept_).reshape(-1)[0])
    classes = [int(x) for x in getattr(clf, "classes_", [0, 1])]
    if len(names) != coef.size:
        raise ValueError(f"feature_coef_dim_mismatch:{len(names)}!={coef.size}")
    if classes != [0, 1]:
        raise ValueError(f"unexpected_class_order:{classes}")
    order = np.argsort(coef)
    neg_idx = order[:top_k]
    pos_idx = order[::-1][:top_k]

    def rows(idxs, direction: str) -> list[dict]:
        out = []
        for rank, i in enumerate(idxs, start=1):
            feat = str(names[int(i)])
            out.append(
                {
                    "rank": rank,
                    "direction": direction,
                    "feature_raw_present": True,
                    "feature_safe": safe_feature_label(feat),
                    "feature_sensitive_flag": flag_sensitive_feature(feat),
                    "coefficient": float(coef[int(i)]),
                    "abs_coefficient": float(abs(coef[int(i)])),
                }
            )
        return out

    return {
        "model_id": model_id,
        "protocol": protocol,
        "n_features": int(coef.size),
        "vocabulary_size": int(len(names)),
        "classes": classes,
        "positive_score_direction": "phishing(label=1)",
        "intercept": intercept,
        "top_positive": rows(pos_idx, "positive_phishing"),
        "top_negative": rows(neg_idx, "negative_legitimate"),
        "note": "Global |coef| ranking is association, not causal explanation.",
    }


def local_linear_contributions(
    pipe,
    text: str,
    *,
    model_id: str,
    protocol: str,
    condition_id: str,
    local_ref: str,
    y_true: int,
    y_pred: int,
    error_or_transition: str,
    top_k: int = TOP_K_LOCAL,
) -> LocalContributionResult:
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    names = list(vec.get_feature_names_out())
    coef = np.asarray(clf.coef_, dtype=float).reshape(-1)
    intercept = float(np.asarray(clf.intercept_).reshape(-1)[0])
    X = vec.transform([text])
    score = float(np.asarray(clf.decision_function(X)).reshape(-1)[0])
    coo = X.tocoo()
    contribs: list[tuple[str, float, float, float]] = []
    for col, val in zip(coo.col.tolist(), coo.data.tolist()):
        c = float(coef[int(col)])
        v = float(val)
        contribs.append((str(names[int(col)]), v, c, v * c))
    recon = intercept + sum(t[3] for t in contribs)
    residual = score - recon
    pos = sorted([t for t in contribs if t[3] > 0], key=lambda t: -t[3])[:top_k]
    neg = sorted([t for t in contribs if t[3] < 0], key=lambda t: t[3])[:top_k]

    def pack(items: list[tuple[str, float, float, float]], direction: str) -> list[dict]:
        out = []
        for feat, tfidf, c, contrib in items:
            out.append(
                {
                    "direction": direction,
                    "feature_safe": safe_feature_label(feat),
                    "feature_sensitive_flag": flag_sensitive_feature(feat),
                    "tfidf": tfidf,
                    "coefficient": c,
                    "contribution": contrib,
                }
            )
        return out

    return LocalContributionResult(
        model_id=model_id,
        protocol=protocol,
        condition_id=condition_id,
        local_ref=local_ref,
        y_true=int(y_true),
        y_pred=int(y_pred),
        decision_score=score,
        intercept=intercept,
        reconstructed_score=float(recon),
        residual=float(residual),
        positive_features=pack(pos, "supports_phishing"),
        negative_features=pack(neg, "supports_legitimate"),
        error_or_transition=error_or_transition,
        n_nonzero_features=len(contribs),
    )


def tokenize_stats(tokenizer, texts: list[str], *, max_length: int = MAX_SEQ_LEN) -> dict:
    """Population tokenizer stats without model forward (CPU).

    Definitions
    -----------
    content_tokens:
        ``tokenizer.encode(text, add_special_tokens=False, truncation=False)``.
        Includes UNK. Excludes automatically-added CLS/SEP and padding.
    sequence_tokens_before_truncation:
        ``encode(..., add_special_tokens=True, truncation=False)`` length
        (structural CLS/SEP included; no padding).
    non_padding_tokens_after_production_encode:
        attention_mask sum under production settings (max_length pad+trunc).
    UNK count / rate:
        Counted on content_tokens **before** any filter that removes special IDs.
        Denominator = total content_tokens (not an approximate n-2).
    Fragmentation:
        content_tokens / max(1, whitespace-separated words).
    Truncation:
        sequence_tokens_before_truncation > max_length.

    Note: ``unk_token_id`` may appear in ``all_special_ids``. Filtering specials
    before UNK counting incorrectly zeros UNK (R12-F01).
    """
    unk_id = tokenizer.unk_token_id
    pad_id = getattr(tokenizer, "pad_token_id", None)
    # Structural specials for documentation / optional diagnostics only.
    # UNK is intentionally NOT removed from content via this set.
    structural_special_ids = set(tokenizer.all_special_ids)
    if unk_id is not None:
        structural_special_ids.discard(unk_id)
    if pad_id is not None:
        structural_special_ids.add(pad_id)

    n = len(texts)
    tok_before: list[int] = []
    tok_after_nonpad: list[int] = []
    content_lens: list[int] = []
    frag: list[float] = []
    unk_counts: list[int] = []
    structural_in_with_special: list[int] = []
    trunc = 0
    for t in texts:
        # Content path: no auto specials — UNK counted here first.
        content_ids = list(
            tokenizer.encode(t, add_special_tokens=False, truncation=False)
        )
        unk_n = sum(1 for i in content_ids if i == unk_id)
        unk_counts.append(int(unk_n))
        content_lens.append(len(content_ids))

        ids_with_special = list(
            tokenizer.encode(t, add_special_tokens=True, truncation=False)
        )
        n_before = len(ids_with_special)
        tok_before.append(n_before)
        structural_in_with_special.append(
            sum(1 for i in ids_with_special if i in structural_special_ids)
        )

        enc = tokenizer(
            t,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_attention_mask=True,
        )
        mask = list(enc["attention_mask"])
        n_nonpad = int(sum(mask))
        tok_after_nonpad.append(n_nonpad)

        words = max(1, len((t or "").split()))
        frag.append(len(content_ids) / words)

        if n_before > max_length:
            trunc += 1

    unk_total = int(sum(unk_counts))
    content_token_total = int(sum(content_lens))
    return {
        "n_texts": n,
        "max_seq_length": max_length,
        "mean_tokens_before_truncation": float(np.mean(tok_before)) if n else None,
        "mean_non_padding_tokens_after_production_encode": (
            float(np.mean(tok_after_nonpad)) if n else None
        ),
        # Back-compat alias used by prior R12 tables/figures.
        "mean_tokens_after_truncation_incl_special_pad_mask": (
            float(np.mean(tok_after_nonpad)) if n else None
        ),
        "mean_content_tokens_no_auto_specials": (
            float(np.mean(content_lens)) if n else None
        ),
        "mean_subword_fragmentation_content_tokens_per_whitespace_word": (
            float(np.mean(frag)) if n else None
        ),
        "unk_token_count_total_content_before_trunc": unk_total,
        "unk_rate_per_content_token": (
            unk_total / content_token_total if content_token_total else 0.0
        ),
        # Back-compat key.
        "unk_rate_per_content_token_approx": (
            unk_total / content_token_total if content_token_total else 0.0
        ),
        "unk_rate_denominator": (
            "content_tokens=encode(add_special_tokens=False,truncation=False); "
            "UNK counted before any special-id filtering"
        ),
        "content_token_total": content_token_total,
        "truncation_count": int(trunc),
        "truncation_rate": (trunc / n) if n else 0.0,
        "truncation_rate_denominator": "n_texts",
        "padding_excluded_from_content_unk": True,
        "auto_specials_excluded_from_content_path": True,
        "unk_not_filtered_via_all_special_ids": True,
        "mean_structural_special_tokens_in_with_special_encode": (
            float(np.mean(structural_in_with_special)) if n else None
        ),
        "definition_note": (
            "content_tokens exclude auto CLS/SEP/pad; include UNK. "
            "sequence length before trunc includes auto specials, excludes pad."
        ),
    }


def transition_counts(y_true: list[int], pred_a: list[int], pred_b: list[int]) -> dict:
    """Paired transitions between two prediction vectors on the same population."""
    n = len(y_true)
    assert n == len(pred_a) == len(pred_b)
    keys = {
        "correct_to_correct": 0,
        "correct_to_wrong": 0,
        "wrong_to_correct": 0,
        "wrong_to_wrong": 0,
        "clean_correct_to_perturbed_wrong": 0,  # alias used when a=clean b=pert
        "perturbed_wrong_to_normalized_correct": 0,
        "perturbed_correct_to_normalized_wrong": 0,
        "persistent_wrong": 0,
        "false_positives_b": 0,
        "false_negatives_b": 0,
    }
    for yt, a, b in zip(y_true, pred_a, pred_b):
        ca = a == yt
        cb = b == yt
        if ca and cb:
            keys["correct_to_correct"] += 1
        elif ca and not cb:
            keys["correct_to_wrong"] += 1
            keys["clean_correct_to_perturbed_wrong"] += 1
        elif (not ca) and cb:
            keys["wrong_to_correct"] += 1
            keys["perturbed_wrong_to_normalized_correct"] += 1
        else:
            keys["wrong_to_wrong"] += 1
            keys["persistent_wrong"] += 1
        if (not ca) and cb:
            pass
        if ca and not cb:
            # also track harm when interpreting a=pert b=norm
            keys["perturbed_correct_to_normalized_wrong"] += 0  # filled by dedicated call
        if b == 1 and yt == 0:
            keys["false_positives_b"] += 1
        if b == 0 and yt == 1:
            keys["false_negatives_b"] += 1
    # Fix dedicated aliases: callers should use specialized wrappers.
    keys["perturbed_correct_to_normalized_wrong"] = keys["correct_to_wrong"]
    keys["n"] = n
    # conservation
    s = (
        keys["correct_to_correct"]
        + keys["correct_to_wrong"]
        + keys["wrong_to_correct"]
        + keys["wrong_to_wrong"]
    )
    keys["conservation_ok"] = s == n
    return keys


def error_summary_from_preds(y_true: list[int], y_pred: list[int]) -> dict:
    tp = fp = tn = fn = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            tp += 1
        elif yt == 0 and yp == 1:
            fp += 1
        elif yt == 0 and yp == 0:
            tn += 1
        else:
            fn += 1
    return {
        "n": len(y_true),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": (tp + tn) / len(y_true) if y_true else 0.0,
    }


def deterministic_sample_indices(
    eligible: list[int],
    *,
    k: int,
    seed: int,
    salt: str,
) -> list[int]:
    """Sample without replacement; order sorted for reproducibility of output."""
    if k <= 0 or not eligible:
        return []
    rng = np.random.default_rng(abs(int(sha256_bytes(f"{seed}:{salt}".encode()), 16) % (2**32)))
    elig = sorted(eligible)
    take = min(k, len(elig))
    chosen = rng.choice(elig, size=take, replace=False)
    return sorted(int(x) for x in chosen)

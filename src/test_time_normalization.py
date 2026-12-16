#!/usr/bin/env python3
"""R11-V test-time normalization candidates (validation selection only).

Locked BEFORE seeing candidate scores. Distinct from H4-SAFE and duplicate-audit
normalization. Does not assume lossless Turkish diacritic restore.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Callable

# ---------------------------------------------------------------------------
# LOCKED CANDIDATE REGISTRY (do not reorder after scoring begins)
# ---------------------------------------------------------------------------
# Selection rule (locked a priori, per model × protocol):
# 1. Maximize mean Macro-F1 over all 15 perturbed conditions under
#    perturbed+normalization.
# 2. Reject any candidate whose clean Macro-F1 drops by more than 1.0
#    percentage points vs identity clean Macro-F1.
# 3. Tie-break: higher clean Macro-F1; then prefer candidate_id "identity";
#    then lexicographically smaller candidate_id.
# Shared/common policy (reporting only): mode of per-model-protocol winners;
# does not override per-model-protocol selection used for closeout.

DIACRITIC_MAP = {
    "ç": "c",
    "Ç": "C",
    "ğ": "g",
    "Ğ": "G",
    "ı": "i",
    "İ": "I",
    "ö": "o",
    "Ö": "O",
    "ş": "s",
    "Ş": "S",
    "ü": "u",
    "Ü": "U",
}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def norm_identity(text: str) -> str:
    return text


def norm_nfc(text: str) -> str:
    return _nfc(text)


def norm_collapse_whitespace(text: str) -> str:
    t = _nfc(text)
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip(" ")


def norm_turkish_ascii_fold(text: str) -> str:
    """Fold Turkish diacritics to ASCII. NOT assumed invertible."""
    t = _nfc(text)
    return "".join(DIACRITIC_MAP.get(ch, ch) for ch in t)


def norm_strip_edge_punct(text: str) -> str:
    t = _nfc(text)
    return t.strip(" \t\n.,!?;:\"'()[]{}")


def _tr_lower(ch: str) -> str:
    if ch == "I":
        return "ı"
    if ch == "İ":
        return "i"
    return ch.lower()


def norm_turkish_lower(text: str) -> str:
    t = _nfc(text)
    return "".join(_tr_lower(c) for c in t)


CANDIDATES: list[dict] = [
    {
        "candidate_id": "identity",
        "ops": ["identity"],
        "params": {},
        "description": "No normalization (required baseline).",
        "assumes_lossless_turkish_restore": False,
    },
    {
        "candidate_id": "nfc",
        "ops": ["unicode_nfc"],
        "params": {},
        "description": "Unicode NFC normalization only.",
        "assumes_lossless_turkish_restore": False,
    },
    {
        "candidate_id": "collapse_whitespace",
        "ops": ["unicode_nfc", "collapse_internal_whitespace", "strip_spaces"],
        "params": {"newline_collapse_max": 2},
        "description": "NFC + collapse runs of spaces/tabs; limit blank lines.",
        "assumes_lossless_turkish_restore": False,
    },
    {
        "candidate_id": "turkish_ascii_fold",
        "ops": ["unicode_nfc", "turkish_diacritic_to_ascii"],
        "params": {"mapping": "locked_r6_diacritic_table"},
        "description": "Fold Turkish diacritics to ASCII; restore NOT assumed lossless.",
        "assumes_lossless_turkish_restore": False,
    },
    {
        "candidate_id": "strip_edge_punct",
        "ops": ["unicode_nfc", "strip_edge_punctuation"],
        "params": {"charset": ".,!?;:\"'()[]{}"},
        "description": "Strip leading/trailing punctuation and spaces.",
        "assumes_lossless_turkish_restore": False,
    },
    {
        "candidate_id": "turkish_lower",
        "ops": ["unicode_nfc", "turkish_aware_lower"],
        "params": {"I->ı": True, "İ->i": True},
        "description": "Turkish-aware lowercase.",
        "assumes_lossless_turkish_restore": False,
    },
]

_FUNCS: dict[str, Callable[[str], str]] = {
    "identity": norm_identity,
    "nfc": norm_nfc,
    "collapse_whitespace": norm_collapse_whitespace,
    "turkish_ascii_fold": norm_turkish_ascii_fold,
    "strip_edge_punct": norm_strip_edge_punct,
    "turkish_lower": norm_turkish_lower,
}


SELECTION_RULE = {
    "scope": "VALIDATION",
    "unit": "per_model_protocol",
    "primary": "mean_macro_f1_over_15_perturbed_plus_norm_conditions",
    "clean_guard_max_drop_pp": 1.0,
    "tie_breakers": [
        "higher_clean_macro_f1",
        "prefer_identity",
        "lexicographic_candidate_id",
    ],
    "labels_as_normalization_input": False,
    "shared_policy_reporting": "mode_of_per_model_protocol_winners",
}


def apply_candidate(candidate_id: str, text: str) -> str:
    if candidate_id not in _FUNCS:
        raise ValueError(f"unknown_candidate:{candidate_id}")
    # Never take class labels as input — signature is text-only.
    return _FUNCS[candidate_id](text)


def apply_to_texts(candidate_id: str, texts: list[str]) -> list[str]:
    return [apply_candidate(candidate_id, t) for t in texts]


def candidates_fingerprint() -> str:
    blob = json.dumps(
        {"candidates": CANDIDATES, "selection_rule": SELECTION_RULE},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def locked_registry() -> dict:
    return {
        "locked_before_scoring": True,
        "candidates": CANDIDATES,
        "selection_rule": SELECTION_RULE,
        "registry_sha256": candidates_fingerprint(),
        "distinctions": {
            "h4_safe": "training-time input policy; not applied here",
            "duplicate_audit_normalization": "R4 leakage audit; not applied here",
            "test_time_normalization": "this module",
        },
        "do_not_assume_lossless_turkish_restore": True,
    }


def select_winner(
    *,
    candidate_ids: list[str],
    mean_perturbed_norm_macro_f1: dict[str, float],
    clean_macro_f1: dict[str, float],
    identity_clean_macro_f1: float,
) -> dict:
    guard = float(SELECTION_RULE["clean_guard_max_drop_pp"])
    eligible = []
    rejected = []
    for cid in candidate_ids:
        clean = float(clean_macro_f1[cid])
        drop_pp = 100.0 * (identity_clean_macro_f1 - clean)
        if drop_pp > guard + 1e-12:
            rejected.append({"candidate_id": cid, "clean_drop_pp": drop_pp, "reason": "clean_guard"})
            continue
        eligible.append(cid)
    if not eligible:
        # fail-closed to identity if everything violates guard
        return {
            "winner": "identity",
            "eligible": [],
            "rejected": rejected,
            "note": "all_rejected_fallback_identity",
        }

    def sort_key(cid: str) -> tuple:
        return (
            -float(mean_perturbed_norm_macro_f1[cid]),
            -float(clean_macro_f1[cid]),
            0 if cid == "identity" else 1,
            cid,
        )

    winner = sorted(eligible, key=sort_key)[0]
    return {
        "winner": winner,
        "eligible": eligible,
        "rejected": rejected,
        "sort_key_winner": {
            "mean_perturbed_norm_macro_f1": mean_perturbed_norm_macro_f1[winner],
            "clean_macro_f1": clean_macro_f1[winner],
        },
    }

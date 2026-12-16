#!/usr/bin/env python3
"""Isolated corrected candidate perturbation engine (A4-08 / targeted reevaluation).

Does NOT replace src/perturbation_engine.py. Locked R6 rates/seeds unchanged.
Historical results remain authoritative until approved reevaluation completes.
"""

from __future__ import annotations

import math
import random
from typing import Any

import perturbation_engine as pe

ENGINE_VERSION = "corrected_candidate_v2"

# Letters-only TR-Q map: copy historical map with ç punctuation removed.
TR_Q_NEIGHBORS_CORRECTED: dict[str, str] = dict(pe.TR_Q_NEIGHBORS)
TR_Q_NEIGHBORS_CORRECTED["ç"] = "ö"  # was "ö." — drop punctuation


def apply_case_change_corrected(
    text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    """Preserve RNG draw order; apply replacements using original spans (end→start)."""
    cfg = design["methods"]["case_change"]["severities"][severity]
    rate = float(cfg["rate"])
    mode = cfg["mode"]
    text_nfc = pe._nfc(text)
    spans = pe._alpha_token_spans(text_nfc)
    eligible = [(a, b, tok) for a, b, tok in spans if not pe._is_digits_only_token(tok)]
    if not eligible:
        return text_nfc, {
            "n_candidates": 0,
            "n_changed": 0,
            "n_unchanged": 1,
            "realized_edit_rate": 0.0,
            "skipped_edits": 0,
            "changed": False,
            "n_edits_applied": 0,
            "n_edits_selected": 0,
            "engine_version": ENGINE_VERSION,
        }
    pick = pe._choose_k(rng, len(eligible), rate)
    planned: list[tuple[int, int, str, str]] = []
    skipped = 0
    for pi in pick:
        a, b, tok = eligible[pi]
        if len(tok) == 1 and not tok.isalpha():
            skipped += 1
            continue
        new_tok = pe._transform_token(tok, mode, rng)
        if new_tok == tok:
            skipped += 1
            continue
        planned.append((a, b, tok, new_tok))
    chars = list(text_nfc)
    applied = 0
    for a, b, tok, new_tok in sorted(planned, key=lambda x: x[0], reverse=True):
        chars[a:b] = list(new_tok)
        applied += 1
    out = "".join(chars)
    changed = out != text_nfc
    n_selected = len(pick)
    return out, {
        "n_candidates": len(eligible),
        "n_changed": int(changed),
        "n_unchanged": int(not changed),
        "realized_edit_rate": (applied / len(eligible)) if eligible else 0.0,
        "skipped_edits": skipped,
        "changed": changed,
        "n_edits_applied": applied,
        "n_edits_selected": n_selected,
        "engine_version": ENGINE_VERSION,
    }


def apply_controlled_typos_corrected(
    text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    """Letters-only neighbors; max one edit/original token (low/med); evolving delete guard."""
    cfg = design["methods"]["controlled_typos"]["severities"][severity]
    rate = float(cfg["rate"])
    ops = list(cfg["ops"])
    text_nfc = pe._nfc(text)
    alpha_idxs = [i for i, ch in enumerate(text_nfc) if ch.isalpha()]
    n_alpha = len(alpha_idxs)
    if n_alpha == 0:
        return text_nfc, {
            "n_candidates": 0,
            "n_changed": 0,
            "n_unchanged": 1,
            "realized_edit_rate": 0.0,
            "skipped_edits": 0,
            "changed": False,
            "n_edits_applied": 0,
            "n_edits_selected": 0,
            "engine_version": ENGINE_VERSION,
        }
    n_edits = int(math.floor((n_alpha / 100.0) * rate + 1e-12))
    spans = pe._alpha_token_spans(text_nfc)
    char_to_orig_tok: dict[int, int] = {}
    remaining_len: dict[int, int] = {}
    for ti, (a, b, _) in enumerate(spans):
        remaining_len[ti] = b - a
        for k in range(a, b):
            char_to_orig_tok[k] = ti
    max_per_tok = 1 if severity in ("low", "medium") else 10**9
    skipped = 0
    applied = 0
    selected = 0
    edits_per_orig_tok: dict[int, int] = {}
    candidates = list(alpha_idxs)
    rng.shuffle(candidates)
    # Plans include evolving-length-checked deletes.
    plans: list[tuple[str, int, str, int]] = []
    for _ in range(n_edits):
        if not candidates:
            break
        pos = candidates.pop()
        selected += 1
        ti = char_to_orig_tok.get(pos)
        if ti is None:
            skipped += 1
            continue
        if edits_per_orig_tok.get(ti, 0) >= max_per_tok:
            skipped += 1
            continue
        a, b, tok = spans[ti]
        op = ops[rng.randrange(len(ops))]
        ch = text_nfc[pos]
        if ch == "I":
            low = "ı"
        elif ch == "İ":
            low = "i"
        else:
            low = ch.lower()
        neighbors = TR_Q_NEIGHBORS_CORRECTED.get(low, "")
        if op == "substitute":
            if not neighbors:
                skipped += 1
                continue
            repl = neighbors[rng.randrange(len(neighbors))]
            if not repl.isalpha():
                skipped += 1
                continue
            if ch.isupper() or ch in "İI":
                repl = pe._turkish_upper_char(repl)
            plans.append(("substitute", pos, repl, ti))
            edits_per_orig_tok[ti] = edits_per_orig_tok.get(ti, 0) + 1
        elif op == "delete":
            # Guard against evolving length (not only original length).
            eff = remaining_len.get(ti, 0)
            if eff < 3:
                skipped += 1
                continue
            # Deleting must not empty the original alphabetic token.
            if eff - 1 < 1:
                skipped += 1
                continue
            plans.append(("delete", pos, "", ti))
            remaining_len[ti] = eff - 1
            edits_per_orig_tok[ti] = edits_per_orig_tok.get(ti, 0) + 1
        elif op == "insert_neighbor":
            if not neighbors:
                skipped += 1
                continue
            ins = neighbors[rng.randrange(len(neighbors))]
            if not ins.isalpha():
                skipped += 1
                continue
            if ch.isupper() or ch in "İI":
                ins = pe._turkish_upper_char(ins)
            plans.append(("insert_neighbor", pos, ins, ti))
            remaining_len[ti] = remaining_len.get(ti, 0) + 1
            edits_per_orig_tok[ti] = edits_per_orig_tok.get(ti, 0) + 1
        else:
            skipped += 1

    chars = list(text_nfc)
    for op, pos, payload, _ti in sorted(plans, key=lambda x: x[1], reverse=True):
        if op == "substitute":
            chars[pos] = payload
            applied += 1
        elif op == "delete":
            del chars[pos]
            applied += 1
        elif op == "insert_neighbor":
            chars.insert(pos + 1, payload)
            applied += 1
    out = "".join(chars)
    # Final safety: never emit empty alphabetic tokens.
    if any(len(tok) == 0 for _, _, tok in pe._alpha_token_spans(out)):
        out = text_nfc
        applied = 0
        skipped += 1
    changed = out != text_nfc
    realized = applied / max(1.0, n_alpha / 100.0)
    return out, {
        "n_candidates": n_alpha,
        "n_changed": int(changed),
        "n_unchanged": int(not changed),
        "realized_edit_rate": realized,
        "skipped_edits": skipped,
        "changed": changed,
        "n_edits_applied": applied,
        "n_edits_selected": selected,
        "engine_version": ENGINE_VERSION,
    }


def apply_controlled_typos_corrected_forced(
    text: str,
    *,
    positions: list[int],
    ops: list[str],
) -> tuple[str, dict]:
    """Deterministic synthetic probe helper (no RNG): apply forced ops with evolving guards."""
    text_nfc = pe._nfc(text)
    spans = pe._alpha_token_spans(text_nfc)
    char_to_orig_tok: dict[int, int] = {}
    remaining_len: dict[int, int] = {}
    for ti, (a, b, _) in enumerate(spans):
        remaining_len[ti] = b - a
        for k in range(a, b):
            char_to_orig_tok[k] = ti
    plans: list[tuple[str, int, str, int]] = []
    skipped = 0
    for pos, op in zip(positions, ops):
        ti = char_to_orig_tok.get(pos)
        if ti is None:
            skipped += 1
            continue
        if op == "delete":
            eff = remaining_len.get(ti, 0)
            if eff < 3 or eff - 1 < 1:
                skipped += 1
                continue
            plans.append(("delete", pos, "", ti))
            remaining_len[ti] = eff - 1
        else:
            raise ValueError(op)
    chars = list(text_nfc)
    applied = 0
    for op, pos, payload, _ti in sorted(plans, key=lambda x: x[1], reverse=True):
        if op == "delete":
            del chars[pos]
            applied += 1
    out = "".join(chars)
    return out, {
        "n_edits_applied": applied,
        "skipped_edits": skipped,
        "remaining_len": dict(remaining_len),
        "changed": out != text_nfc,
        "engine_version": ENGINE_VERSION,
    }


def apply_method_corrected(
    method_id: str, text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    if method_id == "case_change":
        return apply_case_change_corrected(text, severity, rng, design)
    if method_id == "controlled_typos":
        return apply_controlled_typos_corrected(text, severity, rng, design)
    return pe.APPLIERS[method_id](text, severity, rng, design)


def perturb_record_corrected(
    *,
    protocol: str,
    method_id: str,
    severity: str,
    record_id: int,
    text: str,
    design: dict,
) -> tuple[str, dict]:
    _material, _digest, rng = pe.seed_material(
        protocol, method_id, severity, record_id, global_seed=pe.GLOBAL_SEED
    )
    return apply_method_corrected(method_id, text, severity, rng, design)

#!/usr/bin/env python3
"""R10-V locked perturbation engine (validation development partition).

Authority: results/r6/r6_perturbation_design.json
Model-independent; deterministic per (protocol, method, severity, record_id, seed=42).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import unicodedata
from pathlib import Path
from typing import Any

GLOBAL_SEED = 42
METHOD_IDS = (
    "turkish_diacritic_simplification",
    "case_change",
    "whitespace_perturbation",
    "punctuation_perturbation",
    "controlled_typos",
)
SEVERITIES = ("low", "medium", "high")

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

# TR-Q adjacent neighbors (letters only). Unmapped chars skipped.
TR_Q_NEIGHBORS: dict[str, str] = {
    "q": "wa",
    "w": "qeas",
    "e": "wrsd",
    "r": "etdf",
    "t": "ryfg",
    "y": "tugh",
    "u": "yıihj",
    "ı": "uiojk",
    "i": "ıopşü",
    "o": "ipğü",
    "p": "oğü",
    "ğ": "pü",
    "ü": "ği",
    "a": "qwsz",
    "s": "awedxz",
    "d": "serfcx",
    "f": "drtgvc",
    "g": "ftyhbv",
    "h": "gyujbn",
    "j": "huıknm",
    "k": "jıiolm",
    "l": "köş",
    "ş": "li",
    "z": "asx",
    "x": "zsdc",
    "c": "xdfv",
    "v": "cfgb",
    "b": "vghn",
    "n": "bhjm",
    "m": "njkö",
    "ö": "mç",
    "ç": "ö.",
}
PUNCT_CHARS = set(".,!?;:")


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_design(root: Path | None = None) -> dict:
    root = root or project_root()
    path = root / "results" / "r6" / "r6_perturbation_design.json"
    return json.loads(path.read_text(encoding="utf-8"))


def seed_material(
    protocol: str,
    method_id: str,
    severity: str,
    record_id: int,
    *,
    global_seed: int = GLOBAL_SEED,
) -> tuple[str, str, random.Random]:
    material = f"{protocol}|{method_id}|{severity}|{record_id}|{global_seed}"
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    seed_int = int(digest[:16], 16) % (2**32)
    return material, digest, random.Random(seed_int)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _is_digits_only_token(tok: str) -> bool:
    return bool(tok) and all(ch.isdigit() for ch in tok)


def _alpha_token_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isalpha():
            j = i + 1
            while j < n and text[j].isalpha():
                j += 1
            spans.append((i, j, text[i:j]))
            i = j
        else:
            i += 1
    return spans


def _choose_k(rng: random.Random, n: int, rate: float) -> list[int]:
    if n <= 0 or rate <= 0:
        return []
    k = int(math.floor(n * rate + 1e-12))
    # At least one when rate>0 and n>0? Design uses fraction — floor can be 0.
    idxs = list(range(n))
    rng.shuffle(idxs)
    return sorted(idxs[:k])


def _choose_count(rng: random.Random, n_ops: int) -> list[int]:
    """Return n_ops distinct positions from a large virtual pool handled by caller."""
    return list(range(n_ops))


def apply_turkish_diacritic_simplification(
    text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    cfg = design["methods"]["turkish_diacritic_simplification"]["severities"][severity]
    rate = float(cfg["rate"])
    text_nfc = _nfc(text)
    chars = list(text_nfc)
    eligible = [i for i, ch in enumerate(chars) if ch in DIACRITIC_MAP]
    # digits-only tokens: do not alter diacritics inside them (none expected) —
    # also skip entire text edits that would only hit digit tokens (N/A).
    # Guard: skip eligible indices that fall inside digits-only tokens.
    spans = _alpha_token_spans(text_nfc)
    digit_spans = []
    # rebuild digit token spans
    i = 0
    n = len(text_nfc)
    while i < n:
        if text_nfc[i].isdigit():
            j = i + 1
            while j < n and text_nfc[j].isdigit():
                j += 1
            digit_spans.append((i, j))
            i = j
        else:
            i += 1

    def in_digit(idx: int) -> bool:
        return any(a <= idx < b for a, b in digit_spans)

    eligible = [i for i in eligible if not in_digit(i)]
    skipped = 0
    if not eligible:
        return text_nfc, {
            "n_candidates": 0,
            "n_changed": 0,
            "n_unchanged": 1,
            "realized_edit_rate": 0.0,
            "skipped_edits": 0,
            "changed": False,
        }
    pick = _choose_k(rng, len(eligible), rate)
    for pi in pick:
        idx = eligible[pi]
        chars[idx] = DIACRITIC_MAP[chars[idx]]
    out = "".join(chars)
    n_changed_chars = sum(1 for a, b in zip(text_nfc, out) if a != b) + abs(len(out) - len(text_nfc))
    changed = out != text_nfc
    return out, {
        "n_candidates": len(eligible),
        "n_changed": int(changed),
        "n_unchanged": int(not changed),
        "realized_edit_rate": (len(pick) / len(eligible)) if eligible else 0.0,
        "skipped_edits": skipped,
        "changed": changed,
        "n_edits_applied": len(pick),
    }


def _turkish_lower_char(ch: str) -> str:
    if ch == "I":
        return "ı"
    if ch == "İ":
        return "i"
    return ch.lower()


def _turkish_upper_char(ch: str) -> str:
    if ch == "i":
        return "İ"
    if ch == "ı":
        return "I"
    return ch.upper()


def _transform_token(tok: str, mode: str, rng: random.Random) -> str:
    if mode == "lower":
        return "".join(_turkish_lower_char(c) for c in tok)
    if mode == "swap_or_upper":
        if rng.random() < 0.5:
            return "".join(_turkish_upper_char(c) for c in tok)
        # swap case per char
        out = []
        for c in tok:
            if c.isupper() or c in "İI":
                out.append(_turkish_lower_char(c))
            else:
                out.append(_turkish_upper_char(c))
        return "".join(out)
    if mode == "random_lower_upper":
        out = []
        for c in tok:
            if rng.random() < 0.5:
                out.append(_turkish_lower_char(c))
            else:
                out.append(_turkish_upper_char(c))
        return "".join(out)
    raise ValueError(mode)


def apply_case_change(
    text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    cfg = design["methods"]["case_change"]["severities"][severity]
    rate = float(cfg["rate"])
    mode = cfg["mode"]
    text_nfc = _nfc(text)
    spans = _alpha_token_spans(text_nfc)
    # Preserve standalone single-char non-letters already excluded; single-char letters OK
    eligible = [(a, b, tok) for a, b, tok in spans if not _is_digits_only_token(tok)]
    if not eligible:
        return text_nfc, {
            "n_candidates": 0,
            "n_changed": 0,
            "n_unchanged": 1,
            "realized_edit_rate": 0.0,
            "skipped_edits": 0,
            "changed": False,
        }
    pick = _choose_k(rng, len(eligible), rate)
    chars = list(text_nfc)
    skipped = 0
    for pi in pick:
        a, b, tok = eligible[pi]
        if len(tok) == 1 and not tok.isalpha():
            skipped += 1
            continue
        new_tok = _transform_token(tok, mode, rng)
        if new_tok == tok:
            skipped += 1
            continue
        chars[a:b] = list(new_tok)
    out = "".join(chars)
    changed = out != text_nfc
    return out, {
        "n_candidates": len(eligible),
        "n_changed": int(changed),
        "n_unchanged": int(not changed),
        "realized_edit_rate": (len(pick) / len(eligible)) if eligible else 0.0,
        "skipped_edits": skipped,
        "changed": changed,
        "n_edits_applied": len(pick) - skipped,
    }


def apply_whitespace_perturbation(
    text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    cfg = design["methods"]["whitespace_perturbation"]["severities"][severity]
    rate = float(cfg["rate"])  # edits per 100 chars
    ops = list(cfg["ops"])
    text_nfc = _nfc(text)
    n = len(text_nfc)
    if n == 0:
        return text_nfc, {
            "n_candidates": 0,
            "n_changed": 0,
            "n_unchanged": 1,
            "realized_edit_rate": 0.0,
            "skipped_edits": 0,
            "changed": False,
        }
    # whitespace run starts
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if text_nfc[i] in (" ", "\n"):
            j = i + 1
            while j < n and text_nfc[j] in (" ", "\n"):
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return text_nfc, {
            "n_candidates": 0,
            "n_changed": 0,
            "n_unchanged": 1,
            "realized_edit_rate": 0.0,
            "skipped_edits": 0,
            "changed": False,
        }
    n_edits = int(math.floor((n / 100.0) * rate + 1e-12))
    skipped = 0
    chars = list(text_nfc)
    applied = 0
    for _ in range(n_edits):
        op = ops[rng.randrange(len(ops))]
        run_i = rng.randrange(len(runs))
        a, b = runs[run_i]
        if op == "duplicate_space":
            # duplicate first whitespace in run
            chars.insert(a, chars[a] if a < len(chars) else " ")
            # rebuild runs after mutation — approximate by shifting
            runs = [(x + 1 if x >= a else x, y + 1 if y > a else y) for x, y in runs]
            applied += 1
        elif op == "insert_space":
            pos = rng.randrange(a, b + 1)
            chars.insert(pos, " ")
            runs = [(x + 1 if x >= pos else x, y + 1 if y > pos else y) for x, y in runs]
            applied += 1
        elif op == "newline_for_space":
            # replace one space in run with newline
            space_idxs = [k for k in range(a, min(b, len(chars))) if chars[k] == " "]
            if not space_idxs:
                skipped += 1
                continue
            chars[rng.choice(space_idxs)] = "\n"
            applied += 1
        elif op == "delete_space_in_run":
            # never delete last non-whitespace — only delete inside a run with len>1
            # or if other whitespace remains in text
            run_len = b - a
            if run_len <= 1:
                # check other non-ws remains
                non_ws = sum(1 for c in chars if c not in (" ", "\n"))
                if non_ws == 0:
                    skipped += 1
                    continue
            if a >= len(chars):
                skipped += 1
                continue
            del chars[a]
            runs = [(x - 1 if x > a else x, y - 1 if y > a else y) for x, y in runs if not (x == a and y == a + 1)]
            # filter invalid
            runs = [(x, y) for x, y in runs if 0 <= x < y <= len(chars)]
            if not runs:
                # rebuild
                tmp = "".join(chars)
                runs = []
                ii = 0
                while ii < len(tmp):
                    if tmp[ii] in (" ", "\n"):
                        jj = ii + 1
                        while jj < len(tmp) and tmp[jj] in (" ", "\n"):
                            jj += 1
                        runs.append((ii, jj))
                        ii = jj
                    else:
                        ii += 1
            applied += 1
        else:
            skipped += 1
        if not runs:
            break
    out = "".join(chars)
    # never empty entire string if original had content
    if text_nfc.strip() and not out.strip():
        out = text_nfc
        skipped += 1
        applied = 0
    changed = out != text_nfc
    realized = (applied / max(1.0, n / 100.0))
    return out, {
        "n_candidates": len(runs),
        "n_changed": int(changed),
        "n_unchanged": int(not changed),
        "realized_edit_rate": realized,
        "skipped_edits": skipped,
        "changed": changed,
        "n_edits_applied": applied,
    }


def apply_punctuation_perturbation(
    text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    cfg = design["methods"]["punctuation_perturbation"]["severities"][severity]
    rate = float(cfg["rate"])
    ops = list(cfg["ops"])
    text_nfc = _nfc(text)
    idxs = [i for i, ch in enumerate(text_nfc) if ch in PUNCT_CHARS]
    if not idxs:
        return text_nfc, {
            "n_candidates": 0,
            "n_changed": 0,
            "n_unchanged": 1,
            "realized_edit_rate": 0.0,
            "skipped_edits": 0,
            "changed": False,
        }
    pick = _choose_k(rng, len(idxs), rate)
    chars = list(text_nfc)
    skipped = 0
    # apply from right to left for index stability on insert/delete
    for pi in sorted(pick, reverse=True):
        pos = idxs[pi]
        if pos >= len(chars) or chars[pos] not in PUNCT_CHARS:
            skipped += 1
            continue
        op = ops[rng.randrange(len(ops))]
        if op == "duplicate":
            chars.insert(pos, chars[pos])
        elif op == "delete":
            del chars[pos]
        elif op == "swap_neighbor_punct":
            # swap with nearest other punct within ±2 if any
            neigh = [
                j
                for j in range(max(0, pos - 2), min(len(chars), pos + 3))
                if j != pos and chars[j] in PUNCT_CHARS
            ]
            if not neigh:
                skipped += 1
                continue
            j = rng.choice(neigh)
            chars[pos], chars[j] = chars[j], chars[pos]
        else:
            skipped += 1
    out = "".join(chars)
    changed = out != text_nfc
    return out, {
        "n_candidates": len(idxs),
        "n_changed": int(changed),
        "n_unchanged": int(not changed),
        "realized_edit_rate": (len(pick) / len(idxs)) if idxs else 0.0,
        "skipped_edits": skipped,
        "changed": changed,
        "n_edits_applied": len(pick) - skipped,
    }


def apply_controlled_typos(
    text: str, severity: str, rng: random.Random, design: dict
) -> tuple[str, dict]:
    cfg = design["methods"]["controlled_typos"]["severities"][severity]
    rate = float(cfg["rate"])  # edits per 100 alpha chars
    ops = list(cfg["ops"])
    text_nfc = _nfc(text)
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
        }
    n_edits = int(math.floor((n_alpha / 100.0) * rate + 1e-12))
    spans = _alpha_token_spans(text_nfc)
    # map char index -> token span idx
    char_to_tok: dict[int, int] = {}
    for ti, (a, b, _) in enumerate(spans):
        for k in range(a, b):
            char_to_tok[k] = ti
    edits_per_tok: dict[int, int] = {}
    max_per_tok = 1 if severity in ("low", "medium") else 10**9
    chars = list(text_nfc)
    skipped = 0
    applied = 0
    # work on stable alpha positions from original; adjust carefully
    candidates = list(alpha_idxs)
    rng.shuffle(candidates)
    for _ in range(n_edits):
        if not candidates:
            break
        pos = candidates.pop()
        # map through current length shifts is hard; recompute from current text each time
        cur = "".join(chars)
        cur_alpha = [i for i, ch in enumerate(cur) if ch.isalpha()]
        if not cur_alpha:
            skipped += 1
            break
        pos = rng.choice(cur_alpha)
        spans_cur = _alpha_token_spans(cur)
        char_to_tok = {}
        for ti, (a, b, tok) in enumerate(spans_cur):
            for k in range(a, b):
                char_to_tok[k] = ti
        ti = char_to_tok.get(pos)
        if ti is None:
            skipped += 1
            continue
        a, b, tok = spans_cur[ti]
        if edits_per_tok.get(ti, 0) >= max_per_tok:
            skipped += 1
            continue
        op = ops[rng.randrange(len(ops))]
        ch = chars[pos]
        low = ch.lower()
        # Turkish lower for neighbor lookup
        if ch == "I":
            low = "ı"
        elif ch == "İ":
            low = "i"
        else:
            low = ch.lower()
        neighbors = TR_Q_NEIGHBORS.get(low, "")
        if op == "substitute":
            if not neighbors:
                skipped += 1
                continue
            repl = neighbors[rng.randrange(len(neighbors))]
            # preserve case roughly
            if ch.isupper() or ch in "İI":
                repl = _turkish_upper_char(repl)
            chars[pos] = repl
            applied += 1
            edits_per_tok[ti] = edits_per_tok.get(ti, 0) + 1
        elif op == "delete":
            if len(tok) < 3:
                skipped += 1
                continue
            if b - a <= 1:
                skipped += 1
                continue
            del chars[pos]
            applied += 1
            edits_per_tok[ti] = edits_per_tok.get(ti, 0) + 1
        elif op == "insert_neighbor":
            if not neighbors:
                skipped += 1
                continue
            ins = neighbors[rng.randrange(len(neighbors))]
            if ch.isupper() or ch in "İI":
                ins = _turkish_upper_char(ins)
            chars.insert(pos + 1, ins)
            applied += 1
            edits_per_tok[ti] = edits_per_tok.get(ti, 0) + 1
        else:
            skipped += 1
    out = "".join(chars)
    # reject empty tokens — collapse already prevented by guards
    if any(len(tok) == 0 for _, _, tok in _alpha_token_spans(out)):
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
    }


APPLIERS = {
    "turkish_diacritic_simplification": apply_turkish_diacritic_simplification,
    "case_change": apply_case_change,
    "whitespace_perturbation": apply_whitespace_perturbation,
    "punctuation_perturbation": apply_punctuation_perturbation,
    "controlled_typos": apply_controlled_typos,
}


def perturb_one(
    text: str,
    *,
    protocol: str,
    method_id: str,
    severity: str,
    record_id: int,
    design: dict | None = None,
    global_seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    if method_id not in APPLIERS:
        raise ValueError(f"unknown_method:{method_id}")
    if severity not in SEVERITIES:
        raise ValueError(f"unknown_severity:{severity}")
    design = design or load_design()
    material, fp, rng = seed_material(
        protocol, method_id, severity, record_id, global_seed=global_seed
    )
    original = text
    out_text, acct = APPLIERS[method_id](text, severity, rng, design)
    return {
        "record_id": record_id,
        "protocol": protocol,
        "method_id": method_id,
        "severity": severity,
        "original_text": original,
        "perturbed_text": out_text,
        "label_preserved": True,  # labels never modified by this engine
        "n_candidates": acct["n_candidates"],
        "n_changed": acct["n_changed"],
        "n_unchanged": acct["n_unchanged"],
        "realized_edit_rate": acct["realized_edit_rate"],
        "skipped_edits": acct.get("skipped_edits", 0),
        "seed_material": material,
        "seed_material_fingerprint": fp,
        "changed": bool(acct.get("changed")),
    }


def perturb_partition(
    examples: list[Any],
    *,
    protocol: str,
    method_id: str,
    severity: str,
    design: dict | None = None,
    global_seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Perturb a validation partition. examples have .record_id .text .label_id."""
    design = design or load_design()
    rows = []
    n_changed = 0
    n_unchanged = 0
    skipped_edits = 0
    rates = []
    candidates = 0
    for ex in examples:
        rid = int(ex.record_id)
        text = ex.text
        row = perturb_one(
            text,
            protocol=protocol,
            method_id=method_id,
            severity=severity,
            record_id=rid,
            design=design,
            global_seed=global_seed,
        )
        # attach label for downstream metrics (unchanged)
        row["label_id"] = int(ex.label_id)
        rows.append(row)
        n_changed += int(row["n_changed"])
        n_unchanged += int(row["n_unchanged"])
        skipped_edits += int(row["skipped_edits"])
        candidates += int(row["n_candidates"])
        rates.append(float(row["realized_edit_rate"]))
    texts = [r["perturbed_text"] for r in rows]
    labels = [r["label_id"] for r in rows]
    input_fp = hashlib.sha256(
        "\n".join(texts).encode("utf-8")
    ).hexdigest()
    return {
        "protocol": protocol,
        "method_id": method_id,
        "severity": severity,
        "global_seed": global_seed,
        "n": len(rows),
        "n_candidates_sum": candidates,
        "n_changed": n_changed,
        "n_unchanged": n_unchanged,
        "skipped_edits_sum": skipped_edits,
        "mean_realized_edit_rate": (sum(rates) / len(rates)) if rates else 0.0,
        "input_fingerprint": input_fp,
        "seed_mechanism": "sha256(protocol|method|severity|record_id|global_seed)",
        "rows": rows,
        "texts": texts,
        "labels": labels,
        # compact accounting without full texts for reports
        "accounting_rows": [
            {
                "record_id": r["record_id"],
                "n_candidates": r["n_candidates"],
                "n_changed": r["n_changed"],
                "n_unchanged": r["n_unchanged"],
                "realized_edit_rate": r["realized_edit_rate"],
                "skipped_edits": r["skipped_edits"],
                "seed_material_fingerprint": r["seed_material_fingerprint"],
                "changed": r["changed"],
            }
            for r in rows
        ],
    }

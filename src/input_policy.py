#!/usr/bin/env python3
"""Model input field controls and H4-SAFE candidate hygiene scaffolding.

Detector semantics are separate from transform semantics.
Does not finalize D002 / input policy. Standard library only.
Never prints raw email bodies or URLs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


ALLOWED_MODEL_TEXT_FIELD = "email_without_url"
FORBIDDEN_MODEL_FEATURE_FIELDS = frozenset(
    {
        "sector",
        "category",
        "tone",
        "grammar_level",
        "length_level",
        "cialdini",
        "credibility",
        "url",
        "email_with_url",
        "label",
        "source_file",
        "row_index",
        "global_idx",
    }
)

# TLD must not be a prefix of a longer label (blocks example.comxyz → com|xyz).
_TLD = r"(?:com|org|net|edu|gov|tr|io|co)(?:\.[a-z]{2})?(?![a-z0-9-])"
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_DOMAIN = rf"(?:{_LABEL}\.)+{_TLD}"
# Port + optional path + query + fragment (query/fragment allowed without path).
_URL_TAIL = (
    r"(?::\d{1,5})?"
    r"(?:/[^\s<>\"')\]]*)?"
    r"(?:\?[^\s<>\"')\]]*)?"
    r"(?:#[^\s<>\"')\]]*)?"
)

# Trailing chars that belong to surrounding prose, not the URL.
_URL_TRAIL_PUNCT = ".,;:!?)]}\"'"

HTTP_URL_RE = re.compile(rf"(?i)\bhttps?://(?:{_DOMAIN}){_URL_TAIL}")
WWW_URL_RE = re.compile(
    rf"(?i)(?<![A-Za-z0-9])www\.(?:{_DOMAIN}){_URL_TAIL}"
)
# Domain + path including root slash (example.com/). Not http:// and not www.* hosts.
DOMAIN_PATH_RE = re.compile(
    rf"(?i)(?<![@\w/.])(?!www\.)(?:{_DOMAIN})/"
    r"(?:[^\s\]\)<>\"']*)?"
    r"(?:\?[^\s\]\)<>\"']*)?"
    r"(?:#[^\s\]\)<>\"']*)?"
)

PLACEHOLDER_STRICT_RE = re.compile(
    r"(?i)(?:"
    r"\[\s*url\s*\]|"
    r"\{\s*url\s*\}|"
    r"<\s*url\s*>|"
    r"\bURL_PLACEHOLDER\b|"
    r"\bLINK_PLACEHOLDER\b"
    r")"
)

PLACEHOLDER_EXTENDED_RE = re.compile(
    r"(?i)(?:"
    r"\[\s*url\s*\]|"
    r"\{\s*url\s*\}|"
    r"<\s*url\s*>|"
    r"\[\s*link\s*\]|"
    r"\{\s*link\s*\}|"
    r"<\s*link\s*>|"
    r"\bURL_PLACEHOLDER\b|"
    r"\bLINK_PLACEHOLDER\b|"
    r"\burl_link\b|"
    r"\blink_url\b|"
    r"\blink_here\b"
    r")"
)

PLACEHOLDER_RE = PLACEHOLDER_EXTENDED_RE

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HTML_RE = re.compile(r"(?i)</?[a-z][^>]{0,40}>")
NATURAL_URL_WORD_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])url(?![A-Za-z0-9_])")

CORE_URL_CATEGORIES = ("definite_url", "www", "domain_path", "placeholder_extended")

_MAX_H4_PASSES = 8


@dataclass(frozen=True)
class HygieneOption:
    option_id: str
    title: str
    summary: str
    risk_notes: str


HYGIENE_OPTIONS: tuple[HygieneOption, ...] = (
    HygieneOption(
        option_id="H0_NONE",
        title="No text alteration before modeling",
        summary="Use email_without_url as-is after empty-text rejection.",
        risk_notes="Residues remain as surface cues.",
    ),
    HygieneOption(
        option_id="H4_SAFE",
        title="H4-SAFE finalized input hygiene (D008 / R6)",
        summary=(
            "Remove verified http(s)/www/domain-path URLs (port/query/fragment/root path) "
            "and explicit placeholders. Preserve emails (including placeholder-local parts), "
            "ambiguous www/domain tokens, natural 'URL' word, and non-URL punctuation/"
            "whitespace. No replacement tokens. Idempotent multi-pass. Applied equally to "
            "all models and both experiment protocols."
        ),
        risk_notes="Locked in R6 (D008). Raw CSV remains immutable.",
    ),
)


def assert_model_features_text_only(feature_field_names: list[str]) -> dict:
    forbidden = [n for n in feature_field_names if n in FORBIDDEN_MODEL_FEATURE_FIELDS]
    allowed_ok = (
        len(feature_field_names) == 1
        and feature_field_names[0] == ALLOWED_MODEL_TEXT_FIELD
    )
    return {
        "ok": allowed_ok and not forbidden,
        "allowed_field": ALLOWED_MODEL_TEXT_FIELD,
        "observed_fields": list(feature_field_names),
        "forbidden_present": forbidden,
        "note": "Metadata must not become model features.",
    }


def classify_residue_flags(text: str) -> dict[str, bool]:
    return {
        "definite_url": bool(HTTP_URL_RE.search(text)),
        "www": bool(WWW_URL_RE.search(text)),
        "domain_path": bool(DOMAIN_PATH_RE.search(text)),
        "placeholder_strict": bool(PLACEHOLDER_STRICT_RE.search(text)),
        "placeholder_extended": bool(PLACEHOLDER_EXTENDED_RE.search(text)),
        "placeholder": bool(PLACEHOLDER_EXTENDED_RE.search(text)),
        "natural_url_word": bool(NATURAL_URL_WORD_RE.search(text)),
        "email_like": bool(EMAIL_RE.search(text)),
        "html_residue": bool(HTML_RE.search(text)),
    }


def _occurrence_count(pattern: re.Pattern[str], text: str) -> int:
    return sum(1 for _ in pattern.finditer(text))


def aggregate_residue_counts(texts: list[str]) -> dict:
    categories = [
        "definite_url",
        "www",
        "domain_path",
        "placeholder_strict",
        "placeholder_extended",
        "natural_url_word",
        "email_like",
        "html_residue",
    ]
    patterns = {
        "definite_url": HTTP_URL_RE,
        "www": WWW_URL_RE,
        "domain_path": DOMAIN_PATH_RE,
        "placeholder_strict": PLACEHOLDER_STRICT_RE,
        "placeholder_extended": PLACEHOLDER_EXTENDED_RE,
        "natural_url_word": NATURAL_URL_WORD_RE,
        "email_like": EMAIL_RE,
        "html_residue": HTML_RE,
    }
    occurrence = {c: 0 for c in categories}
    unique = {c: 0 for c in categories}
    multi = 0
    core_union = 0
    for text in texts:
        flags = classify_residue_flags(text)
        active = [c for c in categories if flags.get(c)]
        if len(active) >= 2:
            multi += 1
        if any(flags[c] for c in CORE_URL_CATEGORIES):
            core_union += 1
        for c in categories:
            n = _occurrence_count(patterns[c], text)
            occurrence[c] += n
            if n > 0:
                unique[c] += 1
    return {
        "record_count": len(texts),
        "pattern_occurrence_counts": occurrence,
        "unique_affected_record_counts": unique,
        "records_matching_multiple_categories": multi,
        "core_url_union_record_count": core_union,
        "core_url_categories": list(CORE_URL_CATEGORIES),
        "policy_status": "H4_SAFE_FINALIZED_D008_R6",
        "options": [
            {
                "option_id": o.option_id,
                "title": o.title,
                "summary": o.summary,
                "risk_notes": o.risk_notes,
            }
            for o in HYGIENE_OPTIONS
        ],
    }


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    spans = sorted(spans)
    merged: list[tuple[int, int]] = [spans[0]]
    for start, end in spans[1:]:
        ps, pe = merged[-1]
        if start <= pe:
            merged[-1] = (ps, max(pe, end))
        else:
            merged.append((start, end))
    return merged


def _trim_url_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Drop trailing prose punctuation from a URL span; drop empty results."""
    while end > start and text[end - 1] in _URL_TRAIL_PUNCT:
        end -= 1
    if end <= start:
        return None
    return start, end


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return not (a[1] <= b[0] or a[0] >= b[1])


def find_h4_safe_removal_spans(text: str) -> list[tuple[int, int]]:
    """Return mergeable character spans for H4-SAFE removal (transform semantics)."""
    email_spans = [(m.start(), m.end()) for m in EMAIL_RE.finditer(text)]
    spans: list[tuple[int, int]] = []
    for pattern in (HTTP_URL_RE, WWW_URL_RE, DOMAIN_PATH_RE):
        for m in pattern.finditer(text):
            trimmed = _trim_url_span(text, m.start(), m.end())
            if trimmed is None:
                continue
            if any(_overlaps(trimmed, es) for es in email_spans):
                continue
            spans.append(trimmed)
    for m in PLACEHOLDER_EXTENDED_RE.finditer(text):
        ph = (m.start(), m.end())
        # Placeholders that sit inside an email local-part must not be stripped.
        if any(_overlaps(ph, es) for es in email_spans):
            continue
        spans.append(ph)
    return _merge_spans(spans)


def _apply_h4_safe_once(text: str) -> str:
    spans = find_h4_safe_removal_spans(text)
    if not spans:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end in spans:
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def apply_h4_safe(text: str) -> str:
    """H4-SAFE preferred-candidate transform. Deterministic; class/sector-agnostic.

    Deletes verified URL/placeholder spans only. Does not insert tokens,
    does not rewrite non-URL whitespace/punctuation, preserves emails.
    Multi-pass until fixed point so placeholder splicing cannot leave a residual URL.
    """
    if text is None:
        return ""
    current = text
    for _ in range(_MAX_H4_PASSES):
        nxt = _apply_h4_safe_once(current)
        if nxt == current:
            return current
        current = nxt
    return current


def apply_h4_safe_idempotent(text: str) -> str:
    once = apply_h4_safe(text)
    twice = apply_h4_safe(once)
    return twice

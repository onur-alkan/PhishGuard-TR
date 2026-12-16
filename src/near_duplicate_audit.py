#!/usr/bin/env python3
"""R4-C exploratory near-duplicate audit for OLTA-TR.

Standard library only. Does not modify raw data or prior R3/R4-A/B artifacts.
Does not publish email bodies, URLs, addresses, record IDs, or text hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple


EXPECTED_FILES = {
    "legitimate.csv": {
        "size": 8648748,
        "md5": "7f8ae5b70a8cdaaa06838d39bdd9c663",
        "rows": 7223,
        "label": "legitimate",
        "header": [
            "sector",
            "category",
            "tone",
            "grammar_level",
            "length_level",
            "email_with_url",
            "email_without_url",
            "url",
        ],
    },
    "phishing.csv": {
        "size": 13152335,
        "md5": "422006159092ef69d129d1f3c9ec0032",
        "rows": 11082,
        "label": "phishing",
        "header": [
            "sector",
            "category",
            "tone",
            "cialdini",
            "credibility",
            "grammar_level",
            "length_level",
            "email_with_url",
            "email_without_url",
            "url",
        ],
    },
}

ENCODING = "utf-8-sig"
DELIMITER = ","
WHITESPACE_RE = re.compile(r"\s+")

WORD_THRESHOLDS = [0.70, 0.80, 0.85, 0.90, 0.95]
CHAR_THRESHOLDS = [0.80, 0.85, 0.90, 0.95]
COMMON_THRESHOLDS = [0.80, 0.85, 0.90, 0.95]


@dataclass(frozen=True)
class Item:
    idx: int
    label: str
    sector: str | None
    normalized_text: str
    exact_text: str


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def md5_hex(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_integrity(path: Path, expected_size: int, expected_md5: str) -> dict:
    size = path.stat().st_size
    digest = md5_hex(path)
    return {
        "file_name": path.name,
        "byte_size": size,
        "expected_byte_size": expected_size,
        "md5": digest,
        "expected_md5": expected_md5.lower(),
        "match": size == expected_size and digest == expected_md5.lower(),
    }


def normalize_for_audit(text: str) -> str:
    """Same conservative audit normalization as R4-A (not model preprocessing)."""
    nfc = unicodedata.normalize("NFC", text)
    collapsed = WHITESPACE_RE.sub(" ", nfc)
    return collapsed.strip()


def is_empty_or_whitespace(text: str) -> bool:
    return text.strip() == ""


def word_tokens(normalized_text: str) -> list[str]:
    if normalized_text == "":
        return []
    return normalized_text.split(" ")


def word_3grams(normalized_text: str) -> frozenset[str]:
    tokens = word_tokens(normalized_text)
    if len(tokens) < 3:
        return frozenset()
    return frozenset(
        f"{tokens[i]}\u0001{tokens[i + 1]}\u0001{tokens[i + 2]}"
        for i in range(len(tokens) - 2)
    )


def char_5grams(normalized_text: str) -> frozenset[str]:
    if len(normalized_text) < 5:
        return frozenset()
    return frozenset(
        normalized_text[i : i + 5] for i in range(len(normalized_text) - 4)
    )


class ThresholdRational(NamedTuple):
    """Exact threshold t = p/q with 0 < p <= q."""

    p: int
    q: int

    @property
    def as_fraction(self) -> Fraction:
        return Fraction(self.p, self.q)


def ceil_div(a: int, b: int) -> int:
    """Integer ceil(a/b) for positive a and b."""
    if b <= 0:
        raise ValueError(f"ceil_div denominator must be positive, got {b}")
    if a < 0:
        raise ValueError(f"ceil_div numerator must be non-negative, got {a}")
    return (a + b - 1) // b


def threshold_rational(threshold: float | int | str | Fraction) -> ThresholdRational:
    """Convert a Jaccard threshold to an exact rational p/q.

    Uses Fraction(str(...)) for floats so decimal literals keep their
    decimal meaning (e.g. 0.80 -> 4/5, not the binary float expansion).
    """
    if isinstance(threshold, bool):
        raise ValueError("Boolean thresholds are not allowed")
    if isinstance(threshold, Fraction):
        frac = Fraction(threshold)
    elif isinstance(threshold, int):
        frac = Fraction(threshold, 1)
    elif isinstance(threshold, float):
        if not math.isfinite(threshold):
            raise ValueError(f"Threshold must be finite, got {threshold!r}")
        frac = Fraction(str(threshold))
    elif isinstance(threshold, str):
        frac = Fraction(threshold)
    else:
        raise TypeError(f"Unsupported threshold type: {type(threshold)!r}")

    if frac <= 0 or frac > 1:
        raise ValueError(
            f"Threshold must satisfy 0 < t <= 1, got {threshold!r} (= {frac})"
        )
    return ThresholdRational(frac.numerator, frac.denominator)


def meets_jaccard_threshold(intersection: int, union: int, thr: ThresholdRational) -> bool:
    """Exact Jaccard >= p/q via integer compare: inter*q >= union*p."""
    if union <= 0 or intersection < 0:
        return False
    return intersection * thr.q >= union * thr.p


def jaccard_counts(
    a: frozenset[str], b: frozenset[str]
) -> tuple[int, int] | None:
    """Return (intersection, union), or None if either set is empty."""
    if not a or not b:
        return None
    inter = len(a & b)
    union = len(a) + len(b) - inter
    if union <= 0:
        return None
    return inter, union


def jaccard(a: frozenset[str], b: frozenset[str]) -> float | None:
    """Return floating Jaccard for reporting only, or None if out of scope.

    Two empty sets are NOT treated as similar. Threshold decisions must use
    meets_jaccard_threshold / jaccard_counts, not this float value.
    """
    counts = jaccard_counts(a, b)
    if counts is None:
        return None
    inter, union = counts
    return inter / union


def prefix_length(
    set_size: int,
    threshold: float | ThresholdRational,
) -> int:
    """Prefix length |S| - ceil(t*|S|) + 1 using exact rational arithmetic."""
    if set_size <= 0:
        return 0
    thr = (
        threshold
        if isinstance(threshold, ThresholdRational)
        else threshold_rational(threshold)
    )
    return set_size - ceil_div(thr.p * set_size, thr.q) + 1


def max_size_for_threshold(
    set_size: int,
    threshold: float | ThresholdRational,
) -> int:
    """If |A| <= |B|, Jaccard <= |A|/|B|. Require |B| <= floor(|A| / t)."""
    thr = (
        threshold
        if isinstance(threshold, ThresholdRational)
        else threshold_rational(threshold)
    )
    # floor(|S| / (p/q)) = floor(|S| * q / p) = (|S| * q) // p
    return (set_size * thr.q) // thr.p


def min_overlap(
    sa: int,
    sb: int,
    threshold: float | ThresholdRational,
) -> int:
    """Minimum intersection size needed for Jaccard >= threshold.

    For t = p/q: i >= ceil(p*(sa+sb)/(p+q)).
    """
    thr = (
        threshold
        if isinstance(threshold, ThresholdRational)
        else threshold_rational(threshold)
    )
    return ceil_div(thr.p * (sa + sb), thr.p + thr.q)


def ordered_tokens(ngrams: frozenset[str], token_order: dict[str, int]) -> list[str]:
    return sorted(ngrams, key=lambda tok: (token_order[tok], tok))


def build_token_order(ngram_sets: list[frozenset[str]]) -> dict[str, int]:
    df: dict[str, int] = defaultdict(int)
    for s in ngram_sets:
        for tok in s:
            df[tok] += 1
    # Rare tokens first (ascending df), then lexicographic for determinism.
    ranked = sorted(df.keys(), key=lambda tok: (df[tok], tok))
    return {tok: i for i, tok in enumerate(ranked)}


def find_pairs_exact(
    ngram_sets: list[frozenset[str]],
    threshold: float,
) -> tuple[list[tuple[int, int, float]], dict]:
    """Exact candidate filtering for Jaccard >= threshold.

    Method:
    - size filtering: for sa <= sb require sb <= floor(sa / t)
    - prefix filtering on tokens ordered by ascending document frequency
    - inverted index over prefixes
    - verify with exact rational Jaccard (inter*q >= union*p)

    Completeness: for the selected threshold, no qualifying pair is missed.
    This is exact filtering, not approximate candidate generation.
    Floating similarity scores are returned only for reporting.
    """
    thr = threshold_rational(threshold)
    n = len(ngram_sets)
    sizes = [len(s) for s in ngram_sets]
    eligible = [i for i, sz in enumerate(sizes) if sz > 0]
    out_of_scope = n - len(eligible)

    token_order = build_token_order([ngram_sets[i] for i in eligible])
    prefixes: list[list[str]] = [[] for _ in range(n)]
    for i in eligible:
        ordered = ordered_tokens(ngram_sets[i], token_order)
        pref_len = min(len(ordered), prefix_length(sizes[i], thr))
        prefixes[i] = ordered[:pref_len]

    # Increasing size order: inverted holds only smaller/equal-size records.
    order = sorted(eligible, key=lambda i: (sizes[i], i))
    inverted: dict[str, list[int]] = defaultdict(list)
    pairs: list[tuple[int, int, float]] = []
    # Exact (intersection, union) retained for higher-threshold refiltering.
    pair_exact: dict[tuple[int, int], tuple[int, int]] = {}
    candidate_pairs = 0
    evaluated_pairs = 0

    for i in order:
        sa = sizes[i]
        cand_counts: dict[int, int] = defaultdict(int)
        for tok in prefixes[i]:
            for j in inverted[tok]:
                sb = sizes[j]
                # sb <= sa by insertion order; pivot smaller=j, larger=i
                if sa > max_size_for_threshold(sb, thr):
                    continue
                cand_counts[j] += 1

        for j in cand_counts:
            candidate_pairs += 1
            sb = sizes[j]
            need = min_overlap(sb, sa, thr)
            # |A ∩ B| <= min(|A|, |B|) = sb (since sb <= sa here)
            if sb < need:
                continue
            evaluated_pairs += 1
            counts = jaccard_counts(ngram_sets[j], ngram_sets[i])
            if counts is None:
                continue
            inter, union = counts
            if meets_jaccard_threshold(inter, union, thr):
                a, b = (j, i) if j < i else (i, j)
                sim = inter / union  # reporting only
                pairs.append((a, b, float(sim)))
                pair_exact[(a, b)] = (inter, union)

        for tok in prefixes[i]:
            inverted[tok].append(i)

    meta = {
        "threshold_used_for_candidate_generation": threshold,
        "threshold_rational": f"{thr.p}/{thr.q}",
        "records_total": n,
        "records_with_non_empty_ngrams": len(eligible),
        "out_of_scope_empty_ngram_sets": out_of_scope,
        "candidate_pair_count": candidate_pairs,
        "evaluated_pair_count": evaluated_pairs,
        "qualifying_pair_count": len(pairs),
        "filtering": (
            "exact rational (size filter + DF-ordered prefix filter + "
            "inter*q >= union*p verify)"
        ),
        "completeness_claim": (
            "Exact for the selected threshold: qualifying pairs are not missed. "
            "Not an approximate blocking method."
        ),
        "_pair_exact_counts": pair_exact,  # stripped before persisted outputs
    }
    return pairs, meta


def brute_force_pairs(
    ngram_sets: list[frozenset[str]],
    threshold: float,
) -> list[tuple[int, int, float]]:
    """All-pairs exact Jaccard filter using the same rational semantics."""
    thr = threshold_rational(threshold)
    pairs: list[tuple[int, int, float]] = []
    n = len(ngram_sets)
    for i in range(n):
        if not ngram_sets[i]:
            continue
        for j in range(i + 1, n):
            if not ngram_sets[j]:
                continue
            counts = jaccard_counts(ngram_sets[i], ngram_sets[j])
            if counts is None:
                continue
            inter, union = counts
            if meets_jaccard_threshold(inter, union, thr):
                pairs.append((i, j, float(inter / union)))
    return pairs


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def summarize_pairs(
    pairs: list[tuple[int, int, float]],
    items: list[Item],
    normalized_dup_pair_set: set[tuple[int, int]],
) -> dict:
    records = set()
    ll = pp = lp = 0
    same_sector = diff_sector = missing_sector = 0
    extra_beyond_norm = 0
    for i, j, _sim in pairs:
        records.add(i)
        records.add(j)
        li, lj = items[i].label, items[j].label
        if li == "legitimate" and lj == "legitimate":
            ll += 1
        elif li == "phishing" and lj == "phishing":
            pp += 1
        else:
            lp += 1
        si, sj = items[i].sector, items[j].sector
        if si is None or sj is None:
            missing_sector += 1
        elif si == sj:
            same_sector += 1
        else:
            diff_sector += 1
        key = (i, j) if i < j else (j, i)
        if key not in normalized_dup_pair_set:
            extra_beyond_norm += 1

    return {
        "matching_unique_pair_count": len(pairs),
        "unique_records_in_matches": len(records),
        "legitimate_legitimate_pairs": ll,
        "phishing_phishing_pairs": pp,
        "legitimate_phishing_pairs": lp,
        "same_sector_pairs": same_sector,
        "different_sector_pairs": diff_sector,
        "missing_sector_pairs": missing_sector,
        "pairs_beyond_normalized_duplicates": extra_beyond_norm,
    }


def connected_components(
    pairs: list[tuple[int, int, float]],
    items: list[Item],
    n: int,
) -> dict:
    """Exploratory connected components over undirected similarity edges.

    Note: A-B and B-C above threshold does NOT imply A-C above threshold.
    Component membership is therefore not equivalent to pairwise duplication.
    """
    uf = UnionFind(n)
    involved = set()
    for i, j, _ in pairs:
        uf.union(i, j)
        involved.add(i)
        involved.add(j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in involved:
        comps[uf.find(i)].append(i)

    multi = [members for members in comps.values() if len(members) >= 2]
    multi_class = 0
    multi_sector = 0
    for members in multi:
        labels = {items[i].label for i in members}
        sectors = {items[i].sector for i in members if items[i].sector is not None}
        if len(labels) >= 2:
            multi_class += 1
        if len(sectors) >= 2:
            multi_sector += 1

    return {
        "multi_record_group_count": len(multi),
        "records_in_multi_record_groups": sum(len(m) for m in multi),
        "max_group_size": max((len(m) for m in multi), default=0),
        "multi_class_group_count": multi_class,
        "multi_sector_group_count": multi_sector,
        "caveat": (
            "Connected components chain pairwise edges. A-B and B-C similarity does "
            "not imply A-C meets the same threshold. Groups are exploratory risk "
            "signals, not direct duplicate declarations."
        ),
    }


def filter_pairs_by_threshold(
    pairs: list[tuple[int, int, float]],
    threshold: float,
    *,
    exact_counts: dict[tuple[int, int], tuple[int, int]] | None = None,
    ngram_sets: list[frozenset[str]] | None = None,
) -> list[tuple[int, int, float]]:
    """Keep pairs that meet threshold under exact rational Jaccard semantics.

    Prefer ``exact_counts`` captured during candidate generation. If absent,
    recompute intersection/union from ``ngram_sets``. Floating scores alone are
    never used for acceptance.
    """
    thr = threshold_rational(threshold)
    out: list[tuple[int, int, float]] = []
    for i, j, _sim in pairs:
        key = (i, j) if i < j else (j, i)
        counts = None
        if exact_counts is not None:
            counts = exact_counts.get(key)
        if counts is None:
            if ngram_sets is None:
                raise ValueError(
                    "filter_pairs_by_threshold requires exact_counts or ngram_sets "
                    "for rational threshold decisions"
                )
            counts = jaccard_counts(ngram_sets[i], ngram_sets[j])
        if counts is None:
            continue
        inter, union = counts
        if meets_jaccard_threshold(inter, union, thr):
            out.append((i, j, float(inter / union)))
    return out


def assert_monotone(counts_by_threshold: list[tuple[float, int]]) -> bool:
    prev = None
    for _t, count in sorted(counts_by_threshold, key=lambda x: x[0]):
        if prev is not None and count > prev:
            return False
        prev = count
    return True


def load_items(root: Path) -> tuple[list[Item], dict]:
    raw_dir = root / "data" / "raw"
    items: list[Item] = []
    empty_count = 0
    per_file_counts: dict[str, int] = {}

    for name, expected in EXPECTED_FILES.items():
        path = raw_dir / name
        with path.open("r", encoding=ENCODING, newline="") as handle:
            reader = csv.reader(handle, delimiter=DELIMITER, strict=True)
            try:
                header = [c.strip("\ufeff") for c in next(reader)]
            except csv.Error as exc:
                raise RuntimeError(f"{name}: header parse error") from exc
            if header != expected["header"]:
                raise RuntimeError(f"{name}: unexpected header")
            text_idx = header.index("email_without_url")
            sector_idx = header.index("sector")
            n_fields = len(header)
            count = 0
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    raise RuntimeError(
                        f"{name}: CSV parse error after data row {count}"
                    ) from exc
                count += 1
                if len(row) != n_fields:
                    raise RuntimeError(
                        f"{name}: field count mismatch at row {count}"
                    )
                text = row[text_idx]
                sector_raw = row[sector_idx]
                sector = None if is_empty_or_whitespace(sector_raw) else sector_raw
                if is_empty_or_whitespace(text):
                    empty_count += 1
                    continue
                norm = normalize_for_audit(text)
                items.append(
                    Item(
                        idx=len(items),
                        label=expected["label"],
                        sector=sector,
                        normalized_text=norm,
                        exact_text=text,
                    )
                )
            if count != expected["rows"]:
                raise RuntimeError(
                    f"{name}: row count expected {expected['rows']}, got {count}"
                )
            per_file_counts[name] = count

    meta = {
        "loaded_non_empty_records": len(items),
        "empty_or_whitespace_skipped": empty_count,
        "per_file_row_counts": per_file_counts,
        "expected_total_rows": 18305,
        "observed_total_rows": sum(per_file_counts.values()),
    }
    return items, meta


def normalized_duplicate_pairs(items: list[Item]) -> set[tuple[int, int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for it in items:
        groups[it.normalized_text].append(it.idx)
    pairs: set[tuple[int, int]] = set()
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        idxs = sorted(idxs)
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                pairs.add((idxs[a_i], idxs[b_i]))
    return pairs


def analyze_method(
    name: str,
    ngram_sets: list[frozenset[str]],
    items: list[Item],
    thresholds: list[float],
    normalized_dup_pairs: set[tuple[int, int]],
) -> dict:
    min_t = min(thresholds)
    t0 = time.perf_counter()
    base_pairs, meta = find_pairs_exact(ngram_sets, min_t)
    elapsed = time.perf_counter() - t0

    exact_counts: dict[tuple[int, int], tuple[int, int]] = dict(
        meta.pop("_pair_exact_counts", {})
    )

    # Deduplicate pair keys if any; keep exact counts aligned.
    best: dict[tuple[int, int], float] = {}
    for i, j, sim in base_pairs:
        key = (i, j) if i < j else (j, i)
        prev = best.get(key)
        if prev is None or sim > prev:
            best[key] = sim
    base_pairs = [(i, j, sim) for (i, j), sim in best.items()]
    exact_counts = {k: exact_counts[k] for k in best if k in exact_counts}

    out_of_scope_reasons = {
        "empty_ngram_set": meta["out_of_scope_empty_ngram_sets"],
        "reason": (
            "Records whose n-gram set is empty after audit normalization cannot "
            "receive a Jaccard score (division by empty set avoided; two empty "
            "sets are not treated as similar)."
        ),
    }

    by_threshold = {}
    monotone_series = []
    for t in thresholds:
        pairs_t = filter_pairs_by_threshold(
            base_pairs, t, exact_counts=exact_counts, ngram_sets=ngram_sets
        )
        summary = summarize_pairs(pairs_t, items, normalized_dup_pairs)
        comps = connected_components(pairs_t, items, len(items))
        by_threshold[f"{t:.2f}"] = {
            "threshold": t,
            "pair_summary": summary,
            "connected_components": comps,
        }
        monotone_series.append((t, summary["matching_unique_pair_count"]))

    return {
        "method_name": name,
        "runtime_seconds": elapsed,
        "candidate_generation": meta,
        "out_of_scope": out_of_scope_reasons,
        "monotone_pair_counts_as_threshold_increases": assert_monotone(monotone_series),
        "thresholds": by_threshold,
        "base_pairs_at_min_threshold_count": len(base_pairs),
        "_base_pairs_for_overlap": {
            key: {"sim": best[key], "inter": exact_counts[key][0], "union": exact_counts[key][1]}
            for key in best
            if key in exact_counts
        },  # internal; stripped before save
    }


def method_overlap(
    word_result: dict,
    char_result: dict,
    thresholds: list[float],
) -> dict:
    out = {}
    word_pairs = word_result["_base_pairs_for_overlap"]
    char_pairs = char_result["_base_pairs_for_overlap"]
    for t in thresholds:
        thr = threshold_rational(t)

        def _keys(store: dict) -> set[tuple[int, int]]:
            kept: set[tuple[int, int]] = set()
            for key, info in store.items():
                if meets_jaccard_threshold(info["inter"], info["union"], thr):
                    kept.add(key)
            return kept

        wset = _keys(word_pairs)
        cset = _keys(char_pairs)
        inter = wset & cset
        out[f"{t:.2f}"] = {
            "threshold": t,
            "word_only_pairs": len(wset - cset),
            "char_only_pairs": len(cset - wset),
            "common_pairs": len(inter),
            "union_pairs_no_double_count": len(wset | cset),
        }
    return out


def strip_internal(result: dict) -> dict:
    cleaned = dict(result)
    cleaned.pop("_base_pairs_for_overlap", None)
    cg = cleaned.get("candidate_generation")
    if isinstance(cg, dict):
        cg = dict(cg)
        cg.pop("_pair_exact_counts", None)
        cleaned["candidate_generation"] = cg
    return cleaned


def verify_prior_r4ab(root: Path) -> dict:
    path = root / "results" / "data_audit" / "r4_exact_duplicate_audit.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    audit = data["audit"]
    expected = {
        "legitimate_total": 7223,
        "phishing_total": 11082,
        "overall_total": 18305,
        "empty": 0,
        "exact_unique": 18303,
        "exact_groups": 2,
        "exact_in_groups": 4,
        "exact_excess": 2,
        "exact_conflict": 0,
        "norm_unique": 18302,
        "norm_groups": 3,
        "norm_in_groups": 6,
        "norm_excess": 3,
        "norm_conflict": 0,
    }
    checks = {
        "record_counts_ok": (
            audit["record_counts"]["legitimate_total"] == 7223
            and audit["record_counts"]["phishing_total"] == 11082
            and audit["record_counts"]["overall_total"] == 18305
            and audit["record_counts"]["overall_empty_or_whitespace_only"] == 0
        ),
        "exact_overall_ok": (
            audit["exact_duplicates"]["overall"]["unique_text_count"] == 18303
            and audit["exact_duplicates"]["overall"]["duplicate_group_count"] == 2
            and audit["exact_duplicates"]["overall"]["records_in_duplicate_groups"] == 4
            and audit["exact_duplicates"]["overall"]["excess_records"] == 2
            and audit["exact_duplicates"]["cross_class"]["conflicting_group_count"] == 0
        ),
        "normalized_scopes_present": all(
            k in audit["normalized_duplicates"]
            for k in ("legitimate", "phishing", "cross_class", "overall")
        ),
        "normalized_overall_ok": (
            audit["normalized_duplicates"]["overall"]["unique_text_count"] == 18302
            and audit["normalized_duplicates"]["overall"]["duplicate_group_count"] == 3
            and audit["normalized_duplicates"]["overall"]["records_in_duplicate_groups"]
            == 6
            and audit["normalized_duplicates"]["overall"]["excess_records"] == 3
            and audit["normalized_duplicates"]["cross_class"]["conflicting_group_count"]
            == 0
        ),
        "normalized_class_breakdown": {
            "legitimate": audit["normalized_duplicates"]["legitimate"],
            "phishing": audit["normalized_duplicates"]["phishing"],
            "cross_class": audit["normalized_duplicates"]["cross_class"],
            "overall": audit["normalized_duplicates"]["overall"],
        },
        "expected_reference": expected,
    }
    checks["all_ok"] = (
        checks["record_counts_ok"]
        and checks["exact_overall_ok"]
        and checks["normalized_scopes_present"]
        and checks["normalized_overall_ok"]
    )
    return checks


def build_markdown(payload: dict) -> str:
    lines: list[str] = []
    lines.append("# R4-C Near-Duplicate Denetimi")
    lines.append("")
    lines.append("## 1. Önceki Denetimlerin Doğrulanması")
    lines.append("")
    prior = payload["prior_r4ab_verification"]
    lines.append(f"- R4-A/R4-B sayısal doğrulama: {'PASS' if prior['all_ok'] else 'FAIL'}")
    lines.append(
        f"- Normalized kapsamları (legitimate/phishing/cross-class/overall) mevcut: "
        f"{prior['normalized_scopes_present']}"
    )
    nb = prior["normalized_class_breakdown"]
    lines.append(
        f"- Normalized legitimate: unique={nb['legitimate']['unique_text_count']}, "
        f"groups={nb['legitimate']['duplicate_group_count']}, "
        f"excess={nb['legitimate']['excess_records']}"
    )
    lines.append(
        f"- Normalized phishing: unique={nb['phishing']['unique_text_count']}, "
        f"groups={nb['phishing']['duplicate_group_count']}, "
        f"excess={nb['phishing']['excess_records']}"
    )
    lines.append(
        f"- Normalized cross-class conflict groups: "
        f"{nb['cross_class']['conflicting_group_count']}"
    )
    lines.append(
        f"- Normalized overall: unique={nb['overall']['unique_text_count']}, "
        f"groups={nb['overall']['duplicate_group_count']}, "
        f"excess={nb['overall']['excess_records']}"
    )
    lines.append("")

    lines.append("## 2. Ham Veri Bütünlüğü")
    lines.append("")
    for stage in ("before", "after"):
        lines.append(f"### {stage}")
        lines.append("")
        for name, info in payload["integrity"][stage].items():
            lines.append(
                f"- `{name}`: size={info['byte_size']} md5=`{info['md5']}` "
                f"match={info['match']}"
            )
        lines.append("")

    lines.append("## 3. Yöntem ve Normalizasyon")
    lines.append("")
    method = payload["methods_documentation"]
    for key, val in method.items():
        if isinstance(val, list):
            lines.append(f"- {key}:")
            for item in val:
                lines.append(f"  - {item}")
        else:
            lines.append(f"- {key}: {val}")
    lines.append("")

    lines.append("## 4. Algoritma ve Aday Filtreleme")
    lines.append("")
    af = payload["algorithm"]
    for key, val in af.items():
        lines.append(f"- {key}: {val}")
    lines.append("")

    lines.append("## 5. Analiz Kapsamı")
    lines.append("")
    scope = payload["scope"]
    for key, val in scope.items():
        lines.append(f"- {key}: {val}")
    lines.append("")

    def emit_method(section_title: str, result: dict) -> None:
        lines.append(f"## {section_title}")
        lines.append("")
        lines.append(f"- Yöntem: {result['method_name']}")
        lines.append(f"- Çalışma süresi (sn): {result['runtime_seconds']:.4f}")
        cg = result["candidate_generation"]
        lines.append(
            f"- Analiz edilen (non-empty n-gram): "
            f"{cg['records_with_non_empty_ngrams']}"
        )
        lines.append(
            f"- Kapsam dışı (boş n-gram): {cg['out_of_scope_empty_ngram_sets']}"
        )
        lines.append(f"- Aday çift: {cg['candidate_pair_count']}")
        lines.append(f"- Değerlendirilen çift: {cg['evaluated_pair_count']}")
        lines.append(
            f"- Min eşikte nitelikli çift: {result['base_pairs_at_min_threshold_count']}"
        )
        lines.append(
            f"- Eşik monotonluğu (çift sayısı artmaz): "
            f"{result['monotone_pair_counts_as_threshold_increases']}"
        )
        lines.append("")
        for t_key, block in result["thresholds"].items():
            ps = block["pair_summary"]
            cc = block["connected_components"]
            lines.append(f"### Eşik {t_key}")
            lines.append("")
            lines.append(f"- Eşleşen benzersiz çift: {ps['matching_unique_pair_count']}")
            lines.append(
                f"- Eşleşmeye giren benzersiz kayıt: {ps['unique_records_in_matches']}"
            )
            lines.append(f"- L-L: {ps['legitimate_legitimate_pairs']}")
            lines.append(f"- P-P: {ps['phishing_phishing_pairs']}")
            lines.append(f"- L-P: {ps['legitimate_phishing_pairs']}")
            lines.append(f"- Aynı sektör: {ps['same_sector_pairs']}")
            lines.append(f"- Farklı sektör: {ps['different_sector_pairs']}")
            lines.append(f"- Eksik sektör: {ps['missing_sector_pairs']}")
            lines.append(
                f"- Normalized duplicate dışı ek çift: "
                f"{ps['pairs_beyond_normalized_duplicates']}"
            )
            lines.append(
                f"- Connected component (çoklu kayıt grup): "
                f"{cc['multi_record_group_count']}"
            )
            lines.append(
                f"- Gruplara dahil kayıt: {cc['records_in_multi_record_groups']}"
            )
            lines.append(f"- En büyük grup: {cc['max_group_size']}")
            lines.append(f"- Çok sınıflı grup: {cc['multi_class_group_count']}")
            lines.append(f"- Çok sektörlü grup: {cc['multi_sector_group_count']}")
            lines.append("")

    emit_method("6. Word 3-gram Sonuçları", payload["word_3gram"])
    emit_method("7. Character 5-gram Sonuçları", payload["char_5gram"])

    lines.append("## 8. Eşik Duyarlılık Analizi")
    lines.append("")
    lines.append(
        "Eşikler keşifseldir; nihai temizleme eşiği değildir. "
        "Eşik yükseldikçe eşleşme sayısı artmamalıdır."
    )
    lines.append("")
    lines.append(
        f"- Word monoton: {payload['word_3gram']['monotone_pair_counts_as_threshold_increases']}"
    )
    lines.append(
        f"- Char monoton: {payload['char_5gram']['monotone_pair_counts_as_threshold_increases']}"
    )
    lines.append("")

    lines.append("## 9. Yöntemler Arası Ortak Eşleşmeler")
    lines.append("")
    for t_key, block in payload["method_overlap"].items():
        lines.append(f"### Eşik {t_key}")
        lines.append("")
        lines.append(f"- Yalnız word: {block['word_only_pairs']}")
        lines.append(f"- Yalnız char: {block['char_only_pairs']}")
        lines.append(f"- Ortak: {block['common_pairs']}")
        lines.append(
            f"- Birleşim (çift sayımsız): {block['union_pairs_no_double_count']}"
        )
        lines.append("")

    lines.append("## 10. Sınıflar Arası Benzerlikler")
    lines.append("")
    lines.append("Her yöntemin eşik tablolarındaki L-P sütununa bakınız.")
    for method_key in ("word_3gram", "char_5gram"):
        lines.append(f"### {method_key}")
        lines.append("")
        for t_key, block in payload[method_key]["thresholds"].items():
            lp = block["pair_summary"]["legitimate_phishing_pairs"]
            lines.append(f"- {t_key}: L-P çift = {lp}")
        lines.append("")

    lines.append("## 11. Sektörler Arası Benzerlikler")
    lines.append("")
    lines.append("Gözlemseldir; held-out sektör kararı değildir (R5).")
    lines.append("")
    for method_key in ("word_3gram", "char_5gram"):
        lines.append(f"### {method_key}")
        lines.append("")
        for t_key, block in payload[method_key]["thresholds"].items():
            ps = block["pair_summary"]
            lines.append(
                f"- {t_key}: same={ps['same_sector_pairs']} "
                f"diff={ps['different_sector_pairs']} "
                f"missing={ps['missing_sector_pairs']}"
            )
        lines.append("")

    lines.append("## 12. Connected Component Analizi")
    lines.append("")
    lines.append(
        "A-B ve B-C benzerliği A-C çiftinin aynı eşiği geçtiği anlamına gelmez. "
        "Component içindeki tüm kayıtlar doğrudan duplicate kabul edilmemiştir."
    )
    lines.append("")
    for method_key in ("word_3gram", "char_5gram"):
        lines.append(f"### {method_key}")
        lines.append("")
        for t_key, block in payload[method_key]["thresholds"].items():
            cc = block["connected_components"]
            lines.append(
                f"- {t_key}: groups={cc['multi_record_group_count']} "
                f"records={cc['records_in_multi_record_groups']} "
                f"max={cc['max_group_size']} "
                f"multi_class={cc['multi_class_group_count']} "
                f"multi_sector={cc['multi_sector_group_count']}"
            )
        lines.append("")

    lines.append("## 13. Otomatik Test Sonuçları")
    lines.append("")
    ts = payload["unit_tests"]
    for key, val in ts.items():
        lines.append(f"- {key}: {val}")
    lines.append("")

    lines.append("## 14. Performans ve Sınırlılıklar")
    lines.append("")
    perf = payload["performance"]
    for key, val in perf.items():
        lines.append(f"- {key}: {val}")
    lines.append("")

    lines.append("## 15. R4-D'ye Ertelenen Kararlar")
    lines.append("")
    for item in payload["deferred_to_r4d"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## 16. R4-C Sonucu")
    lines.append("")
    lines.append(payload["r4c_result"])
    lines.append("")
    lines.append(
        "PASS, near-duplicate bulunmaması anlamına gelmez; tanımlanan analizin "
        "eksiksiz ve doğru gerçekleştirilmesi anlamına gelir."
    )
    lines.append("")
    lines.append(
        "Yerel örnek incelemesi için: eşleşen çiftlerin toplulaştırılmış "
        "istatistikleri bu raporda vardır; ham metin/kayıt listesi yayımlanmaz. "
        "Gerekirse denetçi, aynı algoritmayı lokal ortamda çalıştırıp örnekleri "
        "ayrı bir güvenli inceleme notunda gözden geçirebilir."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    root = project_root()
    out_dir = root / "results" / "data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    prior = verify_prior_r4ab(root)
    if not prior["all_ok"]:
        print("ERROR: prior R4-A/R4-B verification failed", file=sys.stderr)
        print(json.dumps(prior, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    integrity_before = {}
    for name, expected in EXPECTED_FILES.items():
        integrity_before[name] = verify_integrity(
            root / "data" / "raw" / name, expected["size"], expected["md5"]
        )
    if not all(v["match"] for v in integrity_before.values()):
        print("ERROR: integrity failed before analysis", file=sys.stderr)
        return 1

    t_all = time.perf_counter()
    items, load_meta = load_items(root)
    if load_meta["observed_total_rows"] != 18305:
        print("ERROR: unexpected total rows", file=sys.stderr)
        return 1
    if load_meta["empty_or_whitespace_skipped"] != 0:
        print(
            "ERROR: empty/whitespace email_without_url present; "
            "production corpus cannot PASS",
            file=sys.stderr,
        )
        return 1
    if load_meta["loaded_non_empty_records"] != 18305:
        print("ERROR: non-empty loaded record count mismatch", file=sys.stderr)
        return 1

    word_sets = [word_3grams(it.normalized_text) for it in items]
    char_sets = [char_5grams(it.normalized_text) for it in items]
    norm_dup_pairs = normalized_duplicate_pairs(items)

    word_result = analyze_method(
        "word_3gram_jaccard",
        word_sets,
        items,
        WORD_THRESHOLDS,
        norm_dup_pairs,
    )
    char_result = analyze_method(
        "char_5gram_jaccard",
        char_sets,
        items,
        CHAR_THRESHOLDS,
        norm_dup_pairs,
    )

    if not word_result["monotone_pair_counts_as_threshold_increases"]:
        print("ERROR: word threshold monotonicity violated", file=sys.stderr)
        return 1
    if not char_result["monotone_pair_counts_as_threshold_increases"]:
        print("ERROR: char threshold monotonicity violated", file=sys.stderr)
        return 1

    overlap = method_overlap(word_result, char_result, COMMON_THRESHOLDS)
    elapsed_all = time.perf_counter() - t_all

    integrity_after = {}
    for name, expected in EXPECTED_FILES.items():
        integrity_after[name] = verify_integrity(
            root / "data" / "raw" / name, expected["size"], expected["md5"]
        )
    if not all(v["match"] for v in integrity_after.values()):
        print("ERROR: raw files changed during analysis", file=sys.stderr)
        return 1

    try:
        from evidence import (
            accept_only_real_pass,
            load_unittest_sidecar,
            source_and_tests_fingerprints,
        )
    except ImportError:  # pragma: no cover
        from src.evidence import (  # type: ignore
            accept_only_real_pass,
            load_unittest_sidecar,
            source_and_tests_fingerprints,
        )

    sidecar = out_dir / "r4c_unittest_summary.json"
    unit_tests = load_unittest_sidecar(
        sidecar, expected_fingerprints=source_and_tests_fingerprints(root)
    )

    r4c = "PASS"
    if not accept_only_real_pass(unit_tests.get("result")):
        r4c = "FAIL"

    payload = {
        "stage": "R4-C",
        "python_version": sys.version,
        "prior_r4ab_verification": prior,
        "integrity": {"before": integrity_before, "after": integrity_after},
        "methods_documentation": {
            "text_field": "email_without_url",
            "normalization": [
                "Unicode NFC",
                "collapse consecutive whitespace to one ASCII space",
                "strip leading/trailing whitespace",
            ],
            "word_3gram": (
                "Tokenize normalized text on single spaces; each token is a word. "
                "Word 3-grams are consecutive word triples. Similarity is set Jaccard "
                "over the unique 3-gram set. Texts with fewer than 3 tokens yield an "
                "empty set and are out of scope."
            ),
            "char_5gram": (
                "Character 5-grams are consecutive Unicode character windows of length "
                "5 over the normalized text (spaces retained). Similarity is set "
                "Jaccard over unique 5-grams. Texts shorter than 5 characters yield an "
                "empty set and are out of scope."
            ),
            "empty_set_policy": (
                "Jaccard is undefined/out-of-scope if either n-gram set is empty. "
                "Two empty sets are not treated as similar."
            ),
            "similarity_formula": "|A ∩ B| / |A ∪ B|",
            "not_used_in_similarity": [
                "sector",
                "category",
                "tone",
                "cialdini",
                "credibility",
                "other metadata",
            ],
        },
        "algorithm": {
            "candidate_filtering": (
                "Exact filtering via (1) set-size bound sb <= floor(sa/t), "
                "(2) DF-ascending prefix filter of length |S|-ceil(t*|S|)+1, "
                "(3) inverted index over prefixes, (4) full Jaccard verification."
            ),
            "completeness": (
                "Exact for the minimum threshold used to generate candidates; "
                "higher thresholds are applied by filtering computed similarities. "
                "No approximate blocking claim."
            ),
            "dense_matrix": "Not constructed",
            "nxn_python_nested_loop": "Not used for the full corpus",
        },
        "scope": {
            **load_meta,
            "normalized_duplicate_pair_count": len(norm_dup_pairs),
            "word_out_of_scope_empty_ngrams": sum(1 for s in word_sets if not s),
            "char_out_of_scope_empty_ngrams": sum(1 for s in char_sets if not s),
        },
        "word_3gram": strip_internal(word_result),
        "char_5gram": strip_internal(char_result),
        "method_overlap": overlap,
        "unit_tests": unit_tests,
        "performance": {
            "word_runtime_seconds": word_result["runtime_seconds"],
            "char_runtime_seconds": char_result["runtime_seconds"],
            "total_runtime_seconds": elapsed_all,
            "completed": True,
        },
        "deferred_to_r4d": [
            "final similarity threshold selection",
            "duplicate/near-duplicate cleaning policy",
            "leakage mitigation policy for splits",
            "whether template-like near-duplicates must be collapsed before modeling",
        ],
        "r4c_result": r4c,
        "notes": [
            "Raw CSV files were not modified.",
            "No cleaned dataset or split was created.",
            "R4-D policy was not finalized.",
            "REVISION_PLAN.md and DECISIONS.md were not modified.",
            "No third-party packages were used.",
            "Exact/normalized duplicate pairs were separated from additional near-duplicate pairs.",
        ],
    }

    # Ensure internal pair maps are not present
    assert "_base_pairs_for_overlap" not in payload["word_3gram"]
    assert "_base_pairs_for_overlap" not in payload["char_5gram"]

    json_path = out_dir / "r4_near_duplicate_audit.json"
    md_path = out_dir / "R4_NEAR_DUPLICATE_AUDIT.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(build_markdown(payload), encoding="utf-8")

    print(f"R4-C: {r4c}")
    print(f"Word runtime s: {word_result['runtime_seconds']:.4f}")
    print(f"Char runtime s: {char_result['runtime_seconds']:.4f}")
    print(f"Total runtime s: {elapsed_all:.4f}")
    print(f"Wrote: {json_path}")
    print(f"Wrote: {md_path}")
    return 0 if r4c == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

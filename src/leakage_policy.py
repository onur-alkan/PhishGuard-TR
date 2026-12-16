#!/usr/bin/env python3
"""R4-D duplicate / leakage-prevention policy verification for OLTA-TR.

Reusable helpers for later R6 split checks. Importing this module does NOT
run real-data analysis. Analysis runs only from main().

Standard library only. Does not modify raw CSV files or prior audit artifacts.
Does not publish email bodies, URLs, record-ID lists, or text hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Reuse verified helpers without modifying prior audit modules.
from near_duplicate_audit import (  # noqa: E402
    EXPECTED_FILES,
    UnionFind,
    char_5grams,
    find_pairs_exact,
    is_empty_or_whitespace,
    normalize_for_audit,
    project_root,
    verify_integrity,
    word_3grams,
)

ENCODING = "utf-8-sig"
DELIMITER = ","
WORD_THRESHOLD = 0.70
CHAR_THRESHOLD = 0.80
SOURCE_ORDER = {"legitimate.csv": 0, "phishing.csv": 1}

NULL_LIKE_SECTOR_TOKENS = frozenset(
    {
        "",
        "null",
        "none",
        "nan",
        "na",
        "n/a",
        "nil",
        "-",
        "--",
        ".",
    }
)


def is_missing_like_sector(value: str | None) -> bool:
    """Shared missing-like sector semantics for loader, collapse, and audits."""
    if value is None:
        return True
    stripped = value.strip()
    if stripped == "":
        return True
    return stripped.casefold() in NULL_LIKE_SECTOR_TOKENS


# Metadata fields compared inside normalized-duplicate groups (not used in similarity).
METADATA_COMPARE_FIELDS = (
    "category",
    "tone",
    "grammar_level",
    "length_level",
    "cialdini",
    "credibility",
    "url_present",  # derived: whether url cell is non-empty; not the URL value
)

# Aggregated candidate-generation fields safe to persist in R4-D JSON.
# Internal pair maps (e.g. _pair_exact_counts with tuple keys) are excluded.
PUBLIC_CANDIDATE_META_KEYS = frozenset(
    {
        "threshold_used_for_candidate_generation",
        "threshold_rational",
        "records_total",
        "records_with_non_empty_ngrams",
        "out_of_scope_empty_ngram_sets",
        "candidate_pair_count",
        "evaluated_pair_count",
        "qualifying_pair_count",
        "filtering",
        "completeness_claim",
    }
)

_SIMILARITY_EDGE_KEYS = frozenset(
    {
        "word_edges",
        "char_edges",
        "union_edges",
        "normalized_edges",
    }
)


@dataclass(frozen=True)
class PolicyRecord:
    global_idx: int
    source_file: str
    row_index: int
    label: str
    sector: str | None
    exact_text: str
    normalized_text: str
    metadata: dict[str, str | None] = field(default_factory=dict)
    # Exact CSV sector cell when loaded from disk. None means constructed without
    # a raw cell (synthetic tests). Distinguishes "", " ", "\t", null-like, etc.
    sector_raw: str | None = None


def record_sector_raw(record: PolicyRecord) -> str | None:
    """Return CSV-original sector cell when available; else operational sector."""
    if record.sector_raw is not None:
        return record.sector_raw
    return record.sector


def sectors_conflict_for_collapse(members: list[PolicyRecord]) -> bool:
    """True when normalized-duplicate members must not auto-collapse on sector.

    Any missing-like sector (None/empty/whitespace/null-like token) blocks collapse.
    Distinct raw cells also conflict even if operational labels match after trim.
    """
    if len(members) < 2:
        return False
    if any(is_missing_like_sector(m.sector) for m in members):
        return True
    if any(is_missing_like_sector(record_sector_raw(m)) for m in members):
        return True
    raw_values = {record_sector_raw(m) for m in members}
    if len(raw_values) > 1:
        return True
    return len({m.sector for m in members}) > 1


def md5_hex(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def load_policy_records(root: Path | None = None) -> list[PolicyRecord]:
    """Load OLTA-TR records for policy verification (email_without_url + grouping metadata)."""
    root = root or project_root()
    raw_dir = root / "data" / "raw"
    records: list[PolicyRecord] = []
    global_idx = 0

    for name, expected in EXPECTED_FILES.items():
        path = raw_dir / name
        with path.open("r", encoding=ENCODING, newline="") as handle:
            reader = csv.reader(handle, delimiter=DELIMITER, strict=True)
            try:
                header = [c.strip("\ufeff") for c in next(reader)]
            except StopIteration as exc:
                raise RuntimeError(f"{name}: empty file") from exc
            except csv.Error as exc:
                raise RuntimeError(f"{name}: header parse error") from exc
            if header != expected["header"]:
                raise RuntimeError(f"{name}: unexpected header")
            text_idx = header.index("email_without_url")
            sector_idx = header.index("sector")
            field_index = {col: i for i, col in enumerate(header)}
            n_fields = len(header)
            row_index = 0
            while True:
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    raise RuntimeError(
                        f"{name}: CSV parse error after data row {row_index}"
                    ) from exc
                row_index += 1
                if len(row) != n_fields:
                    raise RuntimeError(
                        f"{name}: field count mismatch at data row {row_index}"
                    )
                text = row[text_idx]
                if is_empty_or_whitespace(text):
                    raise RuntimeError(
                        f"{name}: empty email_without_url at data row {row_index}"
                    )
                sector_raw = row[sector_idx]
                # Preserve raw cell; operational sector is None for all missing-like forms.
                sector = None if is_missing_like_sector(sector_raw) else sector_raw
                meta: dict[str, str | None] = {}

                for col in METADATA_COMPARE_FIELDS:
                    if col == "url_present":
                        if "url" in field_index:
                            url_val = row[field_index["url"]]
                            meta[col] = (
                                "present"
                                if not is_empty_or_whitespace(url_val)
                                else "missing"
                            )
                        else:
                            meta[col] = None
                        continue
                    if col not in field_index:
                        meta[col] = None
                        continue
                    val = row[field_index[col]]
                    meta[col] = None if is_empty_or_whitespace(val) else val
                records.append(
                    PolicyRecord(
                        global_idx=global_idx,
                        source_file=name,
                        row_index=row_index,
                        label=expected["label"],
                        sector=sector,
                        exact_text=text,
                        normalized_text=normalize_for_audit(text),
                        metadata=meta,
                        sector_raw=sector_raw,
                    )
                )
                global_idx += 1
            if row_index != expected["rows"]:
                raise RuntimeError(
                    f"{name}: expected {expected['rows']} rows, got {row_index}"
                )
    return records


def sort_key(record: PolicyRecord) -> tuple[int, int, int]:
    return (
        SOURCE_ORDER.get(record.source_file, 99),
        record.row_index,
        record.global_idx,
    )


def group_by_normalized_text(
    records: Iterable[PolicyRecord],
) -> dict[str, list[PolicyRecord]]:
    groups: dict[str, list[PolicyRecord]] = defaultdict(list)
    for record in records:
        groups[record.normalized_text].append(record)
    return groups


def select_normalized_representatives(
    records: list[PolicyRecord],
) -> dict:
    """Apply in-memory normalized-duplicate representative policy.

    - Groups with consistent label and sector collapse to one deterministic
      representative (earliest source-file / row order).
    - Conflicting label/sector groups are NOT auto-removed; reported separately.
    - Representative keeps original exact_text (not replaced by normalized text).
    """
    groups = group_by_normalized_text(records)
    kept: list[PolicyRecord] = []
    removed_count = 0
    collapsed_groups = 0
    conflict_label_groups = 0
    conflict_sector_groups = 0
    conflict_both_groups = 0
    metadata_difference_groups = 0
    mapping_original_to_rep: dict[int, int] = {}
    removed_to_rep_count = 0

    for _norm, members in groups.items():
        members_sorted = sorted(members, key=sort_key)
        labels = {m.label for m in members_sorted}

        # Aggregated metadata disagreement (excluding email bodies/URLs).
        meta_variants = defaultdict(set)
        for m in members_sorted:
            for k, v in m.metadata.items():
                meta_variants[k].add(v)
        if any(len(vals) > 1 for vals in meta_variants.values()):
            if len(members_sorted) >= 2:
                metadata_difference_groups += 1

        label_conflict = len(labels) > 1
        sector_conflict = sectors_conflict_for_collapse(members_sorted)
        if label_conflict and sector_conflict:
            conflict_both_groups += 1
        elif label_conflict:
            conflict_label_groups += 1
        elif sector_conflict:
            conflict_sector_groups += 1

        if len(members_sorted) == 1:
            only = members_sorted[0]
            kept.append(only)
            mapping_original_to_rep[only.global_idx] = only.global_idx
            continue

        if label_conflict or sector_conflict:
            # Do not auto-remove conflicting groups.
            for m in members_sorted:
                kept.append(m)
                mapping_original_to_rep[m.global_idx] = m.global_idx
            continue

        # Consistent class+sector: keep one representative.
        collapsed_groups += 1
        rep = members_sorted[0]
        kept.append(rep)
        mapping_original_to_rep[rep.global_idx] = rep.global_idx
        for m in members_sorted[1:]:
            mapping_original_to_rep[m.global_idx] = rep.global_idx
            removed_count += 1
            removed_to_rep_count += 1

    kept_sorted = sorted(kept, key=sort_key)
    class_counts = Counter(r.label for r in kept_sorted)
    kept_ids = {r.global_idx for r in kept_sorted}
    return {
        "representatives": kept_sorted,
        "original_to_representative": mapping_original_to_rep,
        "stats": {
            "original_record_count": len(records),
            "representative_record_count": len(kept_sorted),
            "removed_as_normalized_duplicates": removed_count,
            "collapsed_consistent_groups": collapsed_groups,
            "label_conflict_groups_not_removed": conflict_label_groups,
            "sector_conflict_groups_not_removed": conflict_sector_groups,
            "label_and_sector_conflict_groups_not_removed": conflict_both_groups,
            "normalized_groups_with_other_metadata_differences": metadata_difference_groups,
            "class_distribution_after_representative_selection": dict(class_counts),
            "expected_reference_counts": {
                "legitimate": 7220,
                "phishing": 11082,
                "total": 18302,
            },
            "matches_expected_reference_counts": (
                class_counts.get("legitimate", 0) == 7220
                and class_counts.get("phishing", 0) == 11082
                and len(kept_sorted) == 18302
            ),
            "every_original_mapped": len(mapping_original_to_rep) == len(records),
            "mapping_points_to_kept_only": all(
                rep_idx in kept_ids for rep_idx in mapping_original_to_rep.values()
            ),
        },
    }


def pair_set(pairs: Iterable[tuple[int, int, float]] | Iterable[tuple[int, int]]) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for item in pairs:
        if len(item) == 2:
            i, j = item  # type: ignore[misc]
        else:
            i, j = item[0], item[1]
        out.add((i, j) if i < j else (j, i))
    return out


def normalized_duplicate_edge_set(records: list[PolicyRecord]) -> set[tuple[int, int]]:
    groups = group_by_normalized_text(records)
    edges: set[tuple[int, int]] = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        idxs = sorted(m.global_idx for m in members)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                edges.add((idxs[a], idxs[b]))
    return edges


def public_candidate_meta(meta: dict) -> dict:
    """Keep only aggregated, JSON-safe candidate-generation metadata.

    Drops internal fields such as ``_pair_exact_counts`` (tuple-keyed pair maps)
    that must never be serialized into R4-D reports.
    """
    return {key: meta[key] for key in PUBLIC_CANDIDATE_META_KEYS if key in meta}


def exportable_similarity_union(similarity: dict) -> dict:
    """Build the R4-D JSON ``similarity_union`` object from compute_similarity_edges.

    Edge sets remain available on the in-memory ``similarity`` dict for grouping;
    this export strips those edges and re-sanitizes candidate metadata.
    """
    exported = {
        key: value
        for key, value in similarity.items()
        if key not in _SIMILARITY_EDGE_KEYS
    }
    if "word_candidate_meta" in exported:
        exported["word_candidate_meta"] = public_candidate_meta(
            exported["word_candidate_meta"]
        )
    if "char_candidate_meta" in exported:
        exported["char_candidate_meta"] = public_candidate_meta(
            exported["char_candidate_meta"]
        )
    return exported


def compute_similarity_edges(
    records: list[PolicyRecord],
    *,
    word_threshold: float = WORD_THRESHOLD,
    char_threshold: float = CHAR_THRESHOLD,
) -> dict:
    """Build Word OR Character near-duplicate edges on all original records."""
    norms = [r.normalized_text for r in records]
    word_sets = [word_3grams(t) for t in norms]
    char_sets = [char_5grams(t) for t in norms]

    t0 = time.perf_counter()
    word_pairs_list, word_meta = find_pairs_exact(word_sets, word_threshold)
    word_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    char_pairs_list, char_meta = find_pairs_exact(char_sets, char_threshold)
    char_time = time.perf_counter() - t1

    word_edges = pair_set(word_pairs_list)
    char_edges = pair_set(char_pairs_list)
    inter = word_edges & char_edges
    union = word_edges | char_edges
    if len(union) != len(word_edges) + len(char_edges) - len(inter):
        raise RuntimeError("Union/intersection identity failed for similarity edges")

    norm_edges = normalized_duplicate_edge_set(records)
    beyond_norm = union - norm_edges

    return {
        "word_threshold": word_threshold,
        "char_threshold": char_threshold,
        "word_pair_count": len(word_edges),
        "char_pair_count": len(char_edges),
        "intersection_pair_count": len(inter),
        "word_only_pair_count": len(word_edges - char_edges),
        "char_only_pair_count": len(char_edges - word_edges),
        "union_pair_count": len(union),
        "union_identity_ok": True,
        "normalized_duplicate_pair_count": len(norm_edges),
        "union_pairs_beyond_normalized_duplicates": len(beyond_norm),
        "word_runtime_seconds": word_time,
        "char_runtime_seconds": char_time,
        # Sanitize before return so R4-D export cannot see tuple-keyed internals.
        "word_candidate_meta": public_candidate_meta(word_meta),
        "char_candidate_meta": public_candidate_meta(char_meta),
        "word_edges": word_edges,
        "char_edges": char_edges,
        "union_edges": union,
        "normalized_edges": norm_edges,
        "threshold_policy_note": (
            "Proposed exploratory thresholds (Word Jaccard >= 0.70 OR Char Jaccard "
            ">= 0.80) are conservative leakage-risk grouping choices. They were not "
            "selected by inspecting final model scores, and are not claimed to be "
            "universally or mathematically optimal."
        ),
    }


def build_groups_from_edges(
    n: int,
    edges: Iterable[tuple[int, int]],
) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Return deterministic group_id->members and record->group_id.

    group_id is the minimum member index in the component (deterministic).
    Singletons also receive a group id equal to their own index.
    """
    uf = UnionFind(n)
    for i, j in edges:
        uf.union(i, j)
    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)
    record_to_group: dict[int, int] = {}
    groups: dict[int, list[int]] = {}
    for members in comps.values():
        members_sorted = sorted(members)
        gid = members_sorted[0]
        groups[gid] = members_sorted
        for m in members_sorted:
            record_to_group[m] = gid
    return record_to_group, groups


def summarize_groups(
    records: list[PolicyRecord],
    record_to_group: dict[int, int],
    groups: dict[int, list[int]],
    *,
    active_indices: set[int] | None = None,
) -> dict:
    """Aggregate group statistics. No record lists exported."""
    if active_indices is None:
        active_indices = {r.global_idx for r in records}
        active_records = records
    else:
        active_records = [r for r in records if r.global_idx in active_indices]

    # Restrict groups to active records while preserving deterministic ids:
    # group id = min(active member index) within each original component slice.
    restricted: dict[int, list[int]] = {}
    for _gid, members in groups.items():
        active_members = [m for m in members if m in active_indices]
        if not active_members:
            continue
        new_gid = min(active_members)
        restricted[new_gid] = sorted(active_members)

    # Rebuild record->group for active set
    r2g = {}
    for gid, members in restricted.items():
        for m in members:
            r2g[m] = gid

    if set(r2g.keys()) != active_indices:
        missing = active_indices - set(r2g.keys())
        raise RuntimeError(f"group coverage incomplete; missing={len(missing)}")

    multi = [m for m in restricted.values() if len(m) >= 2]
    singleton = [m for m in restricted.values() if len(m) == 1]
    by_idx = {r.global_idx: r for r in records}

    multi_class = 0
    multi_sector = 0
    missing_sector = 0
    for members in multi:
        labels = {by_idx[i].label for i in members}
        sectors_present = [by_idx[i].sector for i in members]
        if any(s is None for s in sectors_present):
            missing_sector += 1
        sectors = {s for s in sectors_present if s is not None}
        if len(labels) >= 2:
            multi_class += 1
        if len(sectors) >= 2:
            multi_sector += 1

    class_counts = Counter(r.label for r in active_records)
    return {
        "record_count": len(active_records),
        "class_distribution": dict(class_counts),
        "total_group_count": len(restricted),
        "singleton_group_count": len(singleton),
        "multi_record_group_count": len(multi),
        "records_in_multi_record_groups": sum(len(m) for m in multi),
        "max_group_size": max((len(m) for m in restricted.values()), default=0),
        "multi_class_group_count": multi_class,
        "multi_sector_group_count": multi_sector,
        "missing_sector_in_multi_record_group_count": missing_sector,
        "each_record_in_exactly_one_group": len(r2g) == len(active_indices)
        and len(set(r2g.keys())) == len(active_indices),
        "sum_group_sizes_equals_record_count": sum(len(m) for m in restricted.values())
        == len(active_indices),
    }


def build_full_policy_graph(
    records: list[PolicyRecord],
    similarity: dict,
) -> dict:
    """Combine normalized-duplicate + Word OR Char edges on all original records."""
    all_edges = set(similarity["union_edges"]) | set(similarity["normalized_edges"])
    record_to_group, groups = build_groups_from_edges(len(records), all_edges)
    return {
        "edge_count": len(all_edges),
        "record_to_group": record_to_group,
        "groups": groups,
        "note": (
            "Connected components chain pairwise edges. A-B and B-C above threshold "
            "does not imply A-C meets the same threshold."
        ),
    }


def map_representatives_to_groups(
    records: list[PolicyRecord],
    rep_result: dict,
    full_graph: dict,
) -> dict:
    """Preserve original similarity links after normalized-duplicate collapse.

    Representatives inherit the original connected-component membership. Two
    representatives share a post-collapse group iff they belonged to the same
    original component.
    """
    reps: list[PolicyRecord] = rep_result["representatives"]
    rep_indices = {r.global_idx for r in reps}
    original_r2g: dict[int, int] = full_graph["record_to_group"]

    # Bucket representatives by original component id.
    buckets: dict[int, list[int]] = defaultdict(list)
    for r in reps:
        buckets[original_r2g[r.global_idx]].append(r.global_idx)

    post_groups: dict[int, list[int]] = {}
    post_r2g: dict[int, int] = {}
    for _orig_gid, members in buckets.items():
        members_sorted = sorted(members)
        gid = members_sorted[0]
        post_groups[gid] = members_sorted
        for m in members_sorted:
            post_r2g[m] = gid

    if set(post_r2g.keys()) != rep_indices:
        raise RuntimeError("representative group mapping incomplete")

    # Equivalent to pairwise same-component ⇒ same post-group, but O(n):
    # each original bucket of representatives must collapse to one post gid.
    preserved = all(len({post_r2g[m] for m in members}) == 1 for members in buckets.values())

    return {
        "record_to_group": post_r2g,
        "groups": post_groups,
        "links_preserved_after_representative_selection": preserved,
    }


def document_r6_r14_rules() -> dict:
    return {
        "R6": {
            "rule": (
                "When creating train/validation/test splits, records that share the "
                "same similarity group must not be placed into different partitions."
            ),
            "automatic_checks_after_split": {
                "train_validation_group_intersection": 0,
                "train_test_group_intersection": 0,
                "validation_test_group_intersection": 0,
            },
            "status": (
                "Documented for future use only. Splits do not exist yet; these "
                "checks have NOT been executed and are NOT reported as completed."
            ),
            "reusable_function": "validate_split_group_disjointness",
        },
        "R14": {
            "rule": (
                "If a held-out sector experiment is approved in R5 and cross-sector "
                "similarity groups exist, an additional sector-aware leakage check "
                "must be applied so that similarity-linked records do not leak across "
                "the held-out sector boundary."
            ),
            "caveat": (
                "Absence of cross-sector pairs at the currently inspected thresholds "
                "does NOT mean all sector leakage risk has disappeared."
            ),
            "status": (
                "Held-out sector selection and sufficiency remain deferred to R5. "
                "No held-out experiment was run in R4-D."
            ),
        },
    }


def validate_split_group_disjointness(
    partition_to_record_indices: dict[str, Iterable[int]],
    record_to_group: dict[int, int],
) -> dict:
    """Reusable R6 helper: verify similarity groups do not cross partitions.

    partition_to_record_indices keys should include the compared split names.
    Returns intersection sizes for each partition pair. Does not invent splits.
    """
    part_groups: dict[str, set[int]] = {}
    for name, idxs in partition_to_record_indices.items():
        groups = set()
        for i in idxs:
            if i not in record_to_group:
                raise KeyError(f"record index {i} missing from record_to_group")
            groups.add(record_to_group[i])
        part_groups[name] = groups

    names = sorted(part_groups)
    intersections = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            inter = part_groups[na] & part_groups[nb]
            intersections[f"{na}__{nb}"] = len(inter)

    return {
        "partition_group_counts": {k: len(v) for k, v in part_groups.items()},
        "pairwise_group_intersections": intersections,
        "all_disjoint": all(v == 0 for v in intersections.values()),
    }


def verify_prior_evidence(root: Path) -> dict:
    r4 = json.loads(
        (root / "results/data_audit/r4_exact_duplicate_audit.json").read_text(
            encoding="utf-8"
        )
    )
    nd = json.loads(
        (root / "results/data_audit/r4_near_duplicate_audit.json").read_text(
            encoding="utf-8"
        )
    )
    a = r4["audit"]
    w = nd["word_3gram"]["thresholds"]["0.70"]["pair_summary"]
    c = nd["char_5gram"]["thresholds"]["0.80"]["pair_summary"]
    checks = {
        "totals_ok": a["record_counts"]["overall_total"] == 18305
        and a["record_counts"]["legitimate_total"] == 7223
        and a["record_counts"]["phishing_total"] == 11082
        and a["record_counts"]["overall_empty_or_whitespace_only"] == 0,
        "exact_ok": a["exact_duplicates"]["overall"]["duplicate_group_count"] == 2
        and a["exact_duplicates"]["overall"]["excess_records"] == 2
        and a["exact_duplicates"]["cross_class"]["conflicting_group_count"] == 0,
        "normalized_ok": a["normalized_duplicates"]["overall"]["duplicate_group_count"]
        == 3
        and a["normalized_duplicates"]["overall"]["excess_records"] == 3
        and a["normalized_duplicates"]["legitimate"]["excess_records"] == 3
        and a["normalized_duplicates"]["phishing"]["excess_records"] == 0
        and a["normalized_duplicates"]["cross_class"]["conflicting_group_count"] == 0,
        "near_ok": w["matching_unique_pair_count"] == 32
        and w["unique_records_in_matches"] == 34
        and w["pairs_beyond_normalized_duplicates"] == 29
        and w["legitimate_phishing_pairs"] == 0
        and w["different_sector_pairs"] == 0
        and c["matching_unique_pair_count"] == 42
        and c["unique_records_in_matches"] == 52
        and c["pairs_beyond_normalized_duplicates"] == 39
        and c["legitimate_phishing_pairs"] == 0
        and c["different_sector_pairs"] == 0,
    }
    checks["all_ok"] = all(checks.values())
    return checks


def build_markdown(payload: dict) -> str:
    lines: list[str] = []
    lines.append("# R4-D Duplicate ve Leakage Önleme Politikası")
    lines.append("")
    lines.append("## 1. Önceki Kanıtların Doğrulanması")
    lines.append("")
    prior = payload["prior_evidence"]
    lines.append(f"- R4-A/B/C yeniden denetim: {'PASS' if prior['all_ok'] else 'FAIL'}")
    for k, v in prior.items():
        if k != "all_ok":
            lines.append(f"- {k}: {v}")
    lines.append("")

    lines.append("## 2. Ham Veri Bütünlüğü")
    lines.append("")
    for stage in ("before", "after"):
        lines.append(f"### {stage}")
        lines.append("")
        for name, info in payload["integrity"][stage].items():
            lines.append(
                f"- `{name}`: size={info['byte_size']} md5=`{info['md5']}` match={info['match']}"
            )
        lines.append("")

    lines.append("## 3. Normalized Duplicate Temsilci Politikası")
    lines.append("")
    rs = payload["representative_selection"]["stats"]
    for k, v in rs.items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append(
        "Temsilcinin orijinal `email_without_url` içeriği korunur; kaynak metin "
        "normalize edilmiş metinle değiştirilmez. Bu normalizasyon model "
        "preprocessing değildir."
    )
    lines.append("")

    lines.append("## 4. Near-Duplicate OR Birleşim Denetimi")
    lines.append("")
    sim = payload["similarity_union"]
    for k in (
        "word_threshold",
        "char_threshold",
        "word_pair_count",
        "char_pair_count",
        "intersection_pair_count",
        "word_only_pair_count",
        "char_only_pair_count",
        "union_pair_count",
        "union_identity_ok",
        "normalized_duplicate_pair_count",
        "union_pairs_beyond_normalized_duplicates",
        "threshold_policy_note",
    ):
        lines.append(f"- {k}: {sim[k]}")
    lines.append("")
    lines.append(
        "Doğrulanan eşitlik: Union = Word + Character - Intersection "
        f"=> {sim['union_pair_count']} = {sim['word_pair_count']} + "
        f"{sim['char_pair_count']} - {sim['intersection_pair_count']}"
    )
    lines.append("")

    lines.append("## 5. Temsilci Seçimi Öncesi Grup İstatistikleri")
    lines.append("")
    for k, v in payload["groups_before_representative_selection"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append(f"Not: {payload['full_graph_note']}")
    lines.append("")

    lines.append("## 6. Temsilci Seçimi Sonrası Grup İstatistikleri")
    lines.append("")
    for k, v in payload["groups_after_representative_selection"].items():
        lines.append(f"- {k}: {v}")
    lines.append(
        f"- links_preserved_after_representative_selection: "
        f"{payload['links_preserved_after_representative_selection']}"
    )
    lines.append("")

    lines.append("## 7. R6 ve R14 Leakage Kuralları")
    lines.append("")
    rules = payload["r6_r14_rules"]
    lines.append("### R6")
    lines.append("")
    for k, v in rules["R6"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("### R14")
    lines.append("")
    for k, v in rules["R14"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    lines.append("## 8. Otomatik Test Sonuçları")
    lines.append("")
    for k, v in payload["unit_tests"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    lines.append("## 9. Performans ve Sınırlılıklar")
    lines.append("")
    for k, v in payload["performance"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    for item in payload["limitations"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## 10. R4-D Sonucu")
    lines.append("")
    lines.append(payload["r4d_result"])
    lines.append("")
    lines.append(
        "PASS, gerçek train/validation/test leakage kontrollerinin tamamlandığı "
        "anlamına gelmez. R4 genel durumu bu aşamada TAMAMLANDI yapılmamıştır."
    )
    lines.append("")
    return "\n".join(lines)


def run_policy_verification(root: Path | None = None) -> dict:
    root = root or project_root()
    t_all = time.perf_counter()

    prior = verify_prior_evidence(root)
    if not prior["all_ok"]:
        raise RuntimeError(f"prior evidence verification failed: {prior}")

    integrity_before = {
        name: verify_integrity(
            root / "data" / "raw" / name, expected["size"], expected["md5"]
        )
        for name, expected in EXPECTED_FILES.items()
    }
    if not all(v["match"] for v in integrity_before.values()):
        raise RuntimeError("integrity check failed before analysis")

    records = load_policy_records(root)
    if len(records) != 18305:
        raise RuntimeError(f"unexpected record count: {len(records)}")

    rep_result = select_normalized_representatives(records)
    similarity = compute_similarity_edges(records)
    # Strip heavy edge sets from exported similarity summary later.
    full_graph = build_full_policy_graph(records, similarity)
    pre_stats = summarize_groups(
        records, full_graph["record_to_group"], full_graph["groups"]
    )
    post_map = map_representatives_to_groups(records, rep_result, full_graph)
    post_stats = summarize_groups(
        records,
        full_graph["record_to_group"],
        full_graph["groups"],
        active_indices={r.global_idx for r in rep_result["representatives"]},
    )

    integrity_after = {
        name: verify_integrity(
            root / "data" / "raw" / name, expected["size"], expected["md5"]
        )
        for name, expected in EXPECTED_FILES.items()
    }
    if not all(v["match"] for v in integrity_after.values()):
        raise RuntimeError("raw files changed during analysis")

    elapsed = time.perf_counter() - t_all

    sim_export = exportable_similarity_union(similarity)

    r4d = "PASS"
    if not rep_result["stats"]["matches_expected_reference_counts"]:
        r4d = "FAIL"
    if not post_map["links_preserved_after_representative_selection"]:
        r4d = "FAIL"
    if not pre_stats["each_record_in_exactly_one_group"]:
        r4d = "FAIL"
    if not post_stats["each_record_in_exactly_one_group"]:
        r4d = "FAIL"
    if not sim_export["union_identity_ok"]:
        r4d = "FAIL"

    return {
        "stage": "R4-D",
        "python_version": sys.version,
        "prior_evidence": prior,
        "integrity": {"before": integrity_before, "after": integrity_after},
        "representative_selection": {"stats": rep_result["stats"]},
        "similarity_union": sim_export,
        "groups_before_representative_selection": pre_stats,
        "groups_after_representative_selection": post_stats,
        "links_preserved_after_representative_selection": post_map[
            "links_preserved_after_representative_selection"
        ],
        "full_graph_note": full_graph["note"],
        "r6_r14_rules": document_r6_r14_rules(),
        "performance": {
            "total_runtime_seconds": elapsed,
            "word_runtime_seconds": similarity["word_runtime_seconds"],
            "char_runtime_seconds": similarity["char_runtime_seconds"],
            "completed": True,
        },
        "limitations": [
            "No cleaned CSV was written; policy was verified in memory only.",
            "No train/validation/test split was created; R6 intersection checks were not executed.",
            "Near-duplicate thresholds are exploratory and not claimed optimal.",
            "Connected components are not equivalent to all-pairs duplication.",
            "Held-out sector decisions remain deferred to R5.",
            "Raw email bodies, URLs, record-ID lists, and text hashes are not published.",
        ],
        "r4d_result": r4d,
        "notes": [
            "Raw CSV files were not modified.",
            "Prior R3/R4 audit files were not modified.",
            "REVISION_PLAN.md and DECISIONS.md were not modified.",
            "No third-party packages were used.",
        ],
    }


def main() -> int:
    root = project_root()
    out_dir = root / "results" / "data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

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

    sidecar = out_dir / "r4d_unittest_summary.json"
    unit_tests = load_unittest_sidecar(
        sidecar, expected_fingerprints=source_and_tests_fingerprints(root)
    )

    try:
        payload = run_policy_verification(root)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload["unit_tests"] = unit_tests
    if not accept_only_real_pass(unit_tests.get("result")):
        payload["r4d_result"] = "FAIL"

    json_path = out_dir / "r4_leakage_policy.json"
    md_path = out_dir / "R4_LEAKAGE_POLICY.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(build_markdown(payload), encoding="utf-8")
    print(f"R4-D: {payload['r4d_result']}")
    print(f"Wrote: {json_path}")
    print(f"Wrote: {md_path}")
    return 0 if payload["r4d_result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

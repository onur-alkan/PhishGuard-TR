#!/usr/bin/env python3
"""R5-A sector metadata and held-out applicability audit for OLTA-TR.

Reuses verified R4 leakage_policy helpers. Importing this module does NOT
start real-data analysis; analysis runs only from main().

Standard library only. Does not modify raw CSV files, prior audits, or docs.
Does not select a held-out sector winner.
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from leakage_policy import (  # noqa: E402
    EXPECTED_FILES,
    PolicyRecord,
    build_full_policy_graph,
    compute_similarity_edges,
    is_missing_like_sector,
    load_policy_records,
    map_representatives_to_groups,
    project_root,
    record_sector_raw,
    select_normalized_representatives,
    summarize_groups,
    verify_integrity,
)

VALID_LABELS = frozenset({"legitimate", "phishing"})
ALLOWED_SECTORS = frozenset(
    {
        "Defense Industry",
        "Education",
        "Finance",
        "Public Institutions",
        "Retail",
        "Technology",
    }
)

WHITESPACE_RE = re.compile(r"\s+")
NULL_LIKE_TOKENS = {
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

EXPECTED_R4_REP = {
    "legitimate": 7220,
    "phishing": 11082,
    "total": 18302,
    "total_group_count": 18273,
    "singleton_group_count": 18254,
    "multi_record_group_count": 19,
    "records_in_multi_record_groups": 48,
    "max_group_size": 5,
    "multi_class_group_count": 0,
    "multi_sector_group_count": 0,
}


def is_whitespace_only(value: str) -> bool:
    return value != "" and value.strip() == ""


def is_allowed_sector(value: str | None) -> bool:
    return value is not None and value in ALLOWED_SECTORS


def publishable_sector_label(value: str | None) -> str | None:
    """Return value only if it is an allowlisted sector; else None (do not publish)."""
    if is_allowed_sector(value):
        return value
    return None


def compare_normalize_sector(value: str) -> str:
    """Comparison-only normalization. NOT used to merge real sector labels."""
    nfc = unicodedata.normalize("NFC", value)
    collapsed = WHITESPACE_RE.sub(" ", nfc).strip()
    return collapsed.casefold()


def safe_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def majority_minority_ratio(legit: int, phish: int) -> dict:
    total = legit + phish
    if total == 0:
        return {
            "majority_class": None,
            "minority_class": None,
            "majority_count": 0,
            "minority_count": 0,
            "majority_minority_ratio": None,
            "ratio_status": "no_records",
        }
    if legit == phish:
        return {
            "majority_class": "tied",
            "minority_class": "tied",
            "majority_count": legit,
            "minority_count": phish,
            "majority_minority_ratio": 1.0,
            "ratio_status": "balanced",
        }
    if phish == 0 and legit > 0:
        return {
            "majority_class": "legitimate",
            "minority_class": "phishing",
            "majority_count": legit,
            "minority_count": 0,
            "majority_minority_ratio": None,
            "ratio_status": "division_by_zero_minority_absent",
        }
    if legit == 0 and phish > 0:
        return {
            "majority_class": "phishing",
            "minority_class": "legitimate",
            "majority_count": phish,
            "minority_count": 0,
            "majority_minority_ratio": None,
            "ratio_status": "division_by_zero_minority_absent",
        }
    if legit > phish:
        return {
            "majority_class": "legitimate",
            "minority_class": "phishing",
            "majority_count": legit,
            "minority_count": phish,
            "majority_minority_ratio": legit / phish,
            "ratio_status": "ok",
        }
    return {
        "majority_class": "phishing",
        "minority_class": "legitimate",
        "majority_count": phish,
        "minority_count": legit,
        "majority_minority_ratio": phish / legit,
        "ratio_status": "ok",
    }


def _publishable_label_counts(counter: Counter[str]) -> dict[str, int]:
    """Publish only legitimate/phishing keys; report invalid labels as a count."""
    return {
        "legitimate": int(counter.get("legitimate", 0)),
        "phishing": int(counter.get("phishing", 0)),
        "invalid_label_count": sum(
            v for k, v in counter.items() if k not in VALID_LABELS
        ),
    }


def audit_raw_sector_values(records: list[PolicyRecord]) -> dict:
    by_label: dict[str, list[PolicyRecord]] = defaultdict(list)
    invalid_label_count = 0
    for r in records:
        if r.label not in VALID_LABELS:
            invalid_label_count += 1
            continue
        by_label[r.label].append(r)

    overall = _sector_quality_for_subset(records, label_name="overall")
    per_class = {
        label: _sector_quality_for_subset(by_label.get(label, []), label_name=label)
        for label in sorted(VALID_LABELS)
    }
    inconsistency = detect_sector_inconsistencies(records)
    return {
        "missing_like_definition": (
            "None, strip-empty, whitespace-only, or strip+casefold token in "
            "{'', 'null', 'none', 'nan', 'na', 'n/a', 'nil', '-', '--', '.'}"
        ),
        "overall": overall,
        "per_class": per_class,
        "invalid_label_record_count": invalid_label_count,
        "comparison_normalization_note": (
            "NFC + whitespace collapse + strip + casefold is used ONLY to detect "
            "possible label inconsistencies. Real sector labels are not merged."
        ),
        "possible_inconsistencies": inconsistency,
    }


def _sector_quality_for_subset(records: list[PolicyRecord], *, label_name: str) -> dict:
    total = len(records)
    present = True  # sector field exists on PolicyRecord by construction
    empty = 0
    whitespace_only = 0
    missing_like = 0
    null_like_token_counts: Counter[str] = Counter()
    value_counts: Counter[str] = Counter()

    for r in records:
        raw = record_sector_raw(r)
        if raw is None:
            missing_like += 1
            empty += 1
            null_like_token_counts["<None>"] += 1
            continue
        if raw == "":
            empty += 1
            missing_like += 1
            null_like_token_counts["<empty>"] += 1
            continue
        if is_whitespace_only(raw):
            whitespace_only += 1
            missing_like += 1
            null_like_token_counts["<whitespace_only>"] += 1
            continue
        if is_missing_like_sector(raw):
            missing_like += 1
            null_like_token_counts[raw.strip().casefold()] += 1
            continue
        value_counts[raw] += 1

    frequencies = []
    unknown_count = 0
    unknown_unique = 0
    for name, count in sorted(value_counts.items(), key=lambda x: (-x[1], x[0])):
        if is_allowed_sector(name):
            frequencies.append(
                {
                    "sector": name,
                    "count": count,
                    "percentage_within_subset": safe_ratio(count, total),
                }
            )
        else:
            unknown_count += count
            unknown_unique += 1

    return {
        "subset": label_name,
        "total_records": total,
        "sector_field_present": present,
        "empty_sector_count": empty,
        "whitespace_only_sector_count": whitespace_only,
        "missing_like_sector_count": missing_like,
        "null_like_token_counts": dict(null_like_token_counts),
        "unique_raw_sector_count": len(value_counts),
        "unique_allowed_sector_count": len(frequencies),
        "unknown_sector_record_count": unknown_count,
        "unknown_sector_unique_count": unknown_unique,
        "raw_sector_frequencies": frequencies,
        "privacy_note": (
            "Only allowlisted sector labels are published; unknown values are aggregated."
        ),
    }


def detect_sector_inconsistencies(records: list[PolicyRecord]) -> dict:
    """Report possible formatting variants without merging labels.

    Unknown (non-allowlisted) raw strings are never published; only counts.
    """
    raw_values = sorted(
        {
            raw
            for r in records
            for raw in [record_sector_raw(r)]
            if raw is not None and not is_missing_like_sector(raw)
        }
    )
    allowed_raw = [v for v in raw_values if is_allowed_sector(v)]
    unknown_raw_count = len(raw_values) - len(allowed_raw)
    by_compare: dict[str, set[str]] = defaultdict(set)
    for val in allowed_raw:
        by_compare[compare_normalize_sector(val)].add(val)

    variant_groups = [
        {
            "comparison_key": key,
            "raw_variants": sorted(vals),
            "variant_count": len(vals),
        }
        for key, vals in sorted(by_compare.items())
        if len(vals) > 1
    ]

    leading_trailing_ws_count = sum(1 for v in raw_values if v != v.strip())
    multi_ws_count = sum(
        1 for v in raw_values if WHITESPACE_RE.search(v) and WHITESPACE_RE.sub(" ", v) != v
    )
    nfc_diff_count = sum(
        1 for v in raw_values if v != unicodedata.normalize("NFC", v)
    )

    return {
        "raw_unique_sector_count": len(raw_values),
        "allowed_unique_sector_count": len(allowed_raw),
        "unknown_unique_sector_count": unknown_raw_count,
        "comparison_unique_sector_count": len(by_compare),
        "difference_raw_vs_comparison_unique": len(allowed_raw) - len(by_compare),
        "variant_groups_under_comparison_normalization": variant_groups,
        "values_with_leading_or_trailing_whitespace_count": leading_trailing_ws_count,
        "values_with_multiple_internal_whitespace_count": multi_ws_count,
        "values_not_in_nfc_form_count": nfc_diff_count,
        # Legacy keys retained as empty lists so callers do not receive raw unknowns.
        "values_with_leading_or_trailing_whitespace": [],
        "values_with_multiple_internal_whitespace": [],
        "values_not_in_nfc_form": [],
        "decision_note": (
            "Any detected variants among allowlisted labels are reported only. "
            "Unknown sector strings are aggregated by count and never published. "
            "Automatic merging of sector labels is not applied in R5-A."
        ),
    }


def sector_class_distribution(records: list[PolicyRecord]) -> dict:
    total = len(records)
    class_totals = Counter(r.label for r in records)
    buckets: dict[str, Counter[str]] = defaultdict(Counter)
    missing = 0
    missing_by_class: Counter[str] = Counter()

    unknown = 0
    unknown_by_class: Counter[str] = Counter()
    invalid_label_count = 0
    for r in records:
        if r.label not in VALID_LABELS:
            invalid_label_count += 1
            continue
        raw = record_sector_raw(r)
        if raw is None or is_missing_like_sector(raw):
            missing += 1
            missing_by_class[r.label] += 1
            continue
        if not is_allowed_sector(raw):
            unknown += 1
            unknown_by_class[r.label] += 1
            continue
        buckets[raw][r.label] += 1

    rows = []
    for sector in sorted(buckets.keys()):
        counts = buckets[sector]
        legit = counts.get("legitimate", 0)
        phish = counts.get("phishing", 0)
        sector_total = legit + phish
        mm = majority_minority_ratio(legit, phish)
        rows.append(
            {
                "sector": sector,
                "legitimate_count": legit,
                "phishing_count": phish,
                "total_count": sector_total,
                "legitimate_percentage": safe_ratio(legit, sector_total),
                "phishing_percentage": safe_ratio(phish, sector_total),
                "minority_class_count": mm["minority_count"],
                "majority_minority_ratio": mm["majority_minority_ratio"],
                "ratio_status": mm["ratio_status"],
                "percentage_of_all_records": safe_ratio(sector_total, total),
                "single_class_only": (legit == 0) ^ (phish == 0) if sector_total else False,
                "present_classes": sorted(
                    k for k in VALID_LABELS if counts.get(k, 0) > 0
                ),
            }
        )

    sum_legit = sum(r["legitimate_count"] for r in rows)
    sum_phish = sum(r["phishing_count"] for r in rows)
    sum_total = sum(r["total_count"] for r in rows)
    unassigned = missing + unknown
    published_class_totals = _publishable_label_counts(class_totals)
    published_missing = _publishable_label_counts(missing_by_class)
    published_unknown = _publishable_label_counts(unknown_by_class)
    return {
        "record_count": total,
        "class_totals": {
            "legitimate": published_class_totals["legitimate"],
            "phishing": published_class_totals["phishing"],
        },
        "invalid_label_record_count": invalid_label_count,
        "missing_like_sector_records": missing,
        "missing_like_by_class": {
            "legitimate": published_missing["legitimate"],
            "phishing": published_missing["phishing"],
        },
        "unknown_sector_records": unknown,
        "unknown_sector_by_class": {
            "legitimate": published_unknown["legitimate"],
            "phishing": published_unknown["phishing"],
        },
        "sectors": rows,
        "totals_check": {
            "sum_legitimate_assigned": sum_legit,
            "sum_phishing_assigned": sum_phish,
            "sum_total_assigned": sum_total,
            "missing_like_sector_records": missing,
            "unknown_sector_records": unknown,
            "invalid_label_record_count": invalid_label_count,
            "assigned_plus_unassigned_equals_total": (
                sum_total + unassigned + invalid_label_count == total
            ),
            "assigned_plus_missing_equals_total": (
                sum_total + unassigned + invalid_label_count == total
            ),
            "assigned_plus_missing_matches_class_totals": (
                sum_legit
                + missing_by_class.get("legitimate", 0)
                + unknown_by_class.get("legitimate", 0)
                == class_totals.get("legitimate", 0)
                and sum_phish
                + missing_by_class.get("phishing", 0)
                + unknown_by_class.get("phishing", 0)
                == class_totals.get("phishing", 0)
            ),
            "matches_class_totals": (
                sum_total + unassigned + invalid_label_count == total
                and sum_legit
                + missing_by_class.get("legitimate", 0)
                + unknown_by_class.get("legitimate", 0)
                == class_totals.get("legitimate", 0)
                and sum_phish
                + missing_by_class.get("phishing", 0)
                + unknown_by_class.get("phishing", 0)
                == class_totals.get("phishing", 0)
            ),
        },
    }


def sector_group_distribution(
    records: list[PolicyRecord],
    record_to_group: dict[int, int],
) -> dict:
    """Representative-set sector × similarity-group aggregates."""
    by_idx = {r.global_idx: r for r in records}
    active = set(by_idx)

    sector_to_records: dict[str, list[PolicyRecord]] = defaultdict(list)
    missing = 0
    unknown = 0
    for r in records:
        raw = record_sector_raw(r)
        if raw is None or is_missing_like_sector(raw):
            missing += 1
            continue
        if not is_allowed_sector(raw):
            unknown += 1
            continue
        sector_to_records[raw].append(r)

    # Multi-sector groups across active representatives
    group_sectors: dict[int, set[str]] = defaultdict(set)
    group_members: dict[int, list[int]] = defaultdict(list)
    for idx, gid in record_to_group.items():
        if idx not in active:
            continue
        group_members[gid].append(idx)
        sec = by_idx[idx].sector
        if is_allowed_sector(sec):
            assert sec is not None
            group_sectors[gid].add(sec)

    multi_sector_groups = {
        gid: sorted(secs)
        for gid, secs in group_sectors.items()
        if len(secs) >= 2
    }
    multi_sector_records = sum(len(group_members[gid]) for gid in multi_sector_groups)

    rows = []
    for sector in sorted(sector_to_records.keys()):
        items = sector_to_records[sector]
        groups = {record_to_group[r.global_idx] for r in items}
        legit_groups = {
            record_to_group[r.global_idx]
            for r in items
            if r.label == "legitimate"
        }
        phish_groups = {
            record_to_group[r.global_idx]
            for r in items
            if r.label == "phishing"
        }
        # singleton vs multi within this sector's groups, using full group sizes
        # on the active representative graph
        singleton = 0
        multi = 0
        max_size = 0
        for gid in groups:
            size = len(group_members[gid])
            max_size = max(max_size, size)
            if size >= 2:
                multi += 1
            else:
                singleton += 1
        minority_groups = min(len(legit_groups), len(phish_groups))
        rows.append(
            {
                "sector": sector,
                "total_records": len(items),
                "unique_similarity_groups": len(groups),
                "legitimate_groups": len(legit_groups),
                "phishing_groups": len(phish_groups),
                "singleton_groups": singleton,
                "multi_record_groups": multi,
                "max_group_size": max_size,
                "minority_class_group_count": minority_groups,
            }
        )

    return {
        "missing_like_sector_records": missing,
        "sectors": rows,
        "cross_sector_groups": {
            "multi_sector_group_count": len(multi_sector_groups),
            "affected_sectors": sorted(
                {s for secs in multi_sector_groups.values() for s in secs}
            ),
            "affected_record_count": multi_sector_records,
            "caveat": (
                "Absence of multi-sector groups at current thresholds does not "
                "eliminate all semantic leakage risk."
            ),
        },
    }


def assess_corpus_sector_metadata(
    records: list[PolicyRecord],
    record_to_group: dict[int, int] | None = None,
) -> dict:
    """Aggregate sector metadata issues from original (or provided) records."""
    missing_like = 0
    whitespace_only = 0
    empty = 0
    null_like = 0
    invalid_labels = 0
    missing_group_mapping = 0
    for r in records:
        raw = record_sector_raw(r)
        if raw is None or raw == "":
            empty += 1
            missing_like += 1
        elif is_whitespace_only(raw):
            whitespace_only += 1
            missing_like += 1
        elif is_missing_like_sector(raw):
            null_like += 1
            missing_like += 1
        if r.label not in VALID_LABELS:
            invalid_labels += 1
        if record_to_group is not None and r.global_idx not in record_to_group:
            missing_group_mapping += 1

    inconsistencies = detect_sector_inconsistencies(records)
    variant_groups = inconsistencies["variant_groups_under_comparison_normalization"]
    formatting_issues = (
        len(variant_groups) > 0
        or inconsistencies.get("values_with_leading_or_trailing_whitespace_count", 0) > 0
        or inconsistencies.get("values_with_multiple_internal_whitespace_count", 0) > 0
        or inconsistencies.get("values_not_in_nfc_form_count", 0) > 0
        or inconsistencies.get("unknown_unique_sector_count", 0) > 0
    )
    has_blocking_issue = (
        missing_like > 0
        or invalid_labels > 0
        or missing_group_mapping > 0
        or formatting_issues
    )
    return {
        "total_records": len(records),
        "missing_like_sector_count": missing_like,
        "empty_sector_count": empty,
        "whitespace_only_sector_count": whitespace_only,
        "null_like_sector_count": null_like,
        "invalid_label_count": invalid_labels,
        "missing_group_mapping_count": missing_group_mapping,
        "sector_variant_group_count": len(variant_groups),
        "formatting_inconsistency_flag": formatting_issues,
        "inconsistencies": inconsistencies,
        "has_blocking_metadata_issue": has_blocking_issue,
    }


def _record_is_sector_assigned(record: PolicyRecord) -> bool:
    raw = record_sector_raw(record)
    if raw is None or is_missing_like_sector(raw):
        return False
    if not is_allowed_sector(record.sector) and not is_allowed_sector(raw):
        return False
    if record.label not in VALID_LABELS:
        return False
    return True


def _assigned_sector_counts(
    records: list[PolicyRecord], sector: str
) -> tuple[list[PolicyRecord], list[PolicyRecord], list[PolicyRecord]]:
    held = [
        r for r in records if _record_is_sector_assigned(r) and r.sector == sector
    ]
    rest = [
        r for r in records if _record_is_sector_assigned(r) and r.sector != sector
    ]
    unassigned = [r for r in records if not _record_is_sector_assigned(r)]
    return held, rest, unassigned


def _is_valid_identity_id(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def validate_heldout_identity_invariants(
    rep_records: list[PolicyRecord],
    record_to_group: dict[int, int],
    *,
    raw_records: list[PolicyRecord] | None = None,
) -> dict:
    """F013 identity checks for group ids, uniqueness, and raw/rep linkage."""
    issues: list[str] = []
    rep_ids = [r.global_idx for r in rep_records]
    if len(rep_ids) != len(set(rep_ids)):
        issues.append("duplicate_representative_global_idx")
    if any(i is None for i in rep_ids):
        issues.append("none_representative_global_idx")
    if any(not _is_valid_identity_id(i) for i in rep_ids):
        issues.append("invalid_representative_global_idx")

    for idx, gid in record_to_group.items():
        if not _is_valid_identity_id(idx):
            issues.append("invalid_group_map_record_id")
            break
        if gid is None:
            issues.append("none_group_id")
            break
        if not _is_valid_identity_id(gid):
            issues.append("invalid_group_id")
            break
    missing_map = [i for i in rep_ids if i not in record_to_group]
    if missing_map:
        issues.append("missing_group_mapping_for_representative")
    extra_map = [i for i in record_to_group if i not in set(rep_ids)]
    if extra_map:
        issues.append("group_map_contains_non_representative")

    raw_rep_ok = True
    content_ok = True
    expected_rep_scope_ok = True
    select_normalized_match_ok = True
    if raw_records is not None:
        by_raw = {r.global_idx: r for r in raw_records}
        if len(by_raw) != len(raw_records):
            issues.append("duplicate_raw_global_idx")
        if any(not _is_valid_identity_id(r.global_idx) for r in raw_records):
            issues.append("invalid_raw_global_idx")
        if not set(rep_ids).issubset(set(by_raw)):
            issues.append("representative_not_subset_of_raw")
            raw_rep_ok = False
            expected_rep_scope_ok = False
        # Same ID is insufficient: text/label/sector/normalized must match raw.
        for rep in rep_records:
            raw = by_raw.get(rep.global_idx)
            if raw is None:
                continue
            if (
                rep.exact_text != raw.exact_text
                or rep.normalized_text != raw.normalized_text
                or rep.label != raw.label
                or record_sector_raw(rep) != record_sector_raw(raw)
                or rep.sector != raw.sector
            ):
                content_ok = False
                issues.append("representative_content_mismatch_vs_raw")
                break
        # Compare provided reps to real select_normalized_representatives(raw).
        expected_sel = select_normalized_representatives(raw_records)
        expected_ids = {r.global_idx for r in expected_sel["representatives"]}
        provided_ids = set(rep_ids)
        if provided_ids != expected_ids:
            select_normalized_match_ok = False
            expected_rep_scope_ok = False
            issues.append("representative_set_mismatch_vs_select_normalized")
            silently_dropped = expected_ids - provided_ids
            if silently_dropped:
                issues.append("unique_records_silently_dropped_from_representatives")
            unexpected_extra = provided_ids - expected_ids
            if unexpected_extra:
                issues.append("unexpected_extra_representatives_vs_select_normalized")
        # Expected representatives must map to groups that cover exactly those IDs.
        mapped_reps = {i for i in rep_ids if i in record_to_group}
        if mapped_reps != set(rep_ids):
            expected_rep_scope_ok = False
            if "missing_group_mapping_for_representative" not in issues:
                issues.append("expected_representative_scope_incomplete")

    return {
        "ok": not issues,
        "issues": issues,
        "representative_count": len(rep_records),
        "raw_count": None if raw_records is None else len(raw_records),
        "missing_group_mapping_count": len(missing_map),
        "non_representative_group_map_count": len(extra_map),
        "raw_representative_subset_ok": raw_rep_ok,
        "raw_representative_content_ok": content_ok,
        "expected_representative_scope_ok": expected_rep_scope_ok,
        "select_normalized_match_ok": select_normalized_match_ok,
    }


def heldout_candidate_matrix(
    rep_records: list[PolicyRecord],
    record_to_group: dict[int, int],
    *,
    all_records: list[PolicyRecord] | None = None,
) -> dict:
    """Held-out candidates from representatives; raw used only for metadata/raw accounting.

    F025: candidate class/group counts and ranking use representatives only.
    Raw/original records feed metadata quality and a separate raw accounting block.
    """
    raw_records = all_records if all_records is not None else rep_records
    identity = validate_heldout_identity_invariants(
        rep_records, record_to_group, raw_records=raw_records
    )
    corpus_meta = assess_corpus_sector_metadata(raw_records, record_to_group=None)
    if identity["missing_group_mapping_count"]:
        corpus_meta = dict(corpus_meta)
        corpus_meta["missing_group_mapping_count"] = identity[
            "missing_group_mapping_count"
        ]
        corpus_meta["has_blocking_metadata_issue"] = True
    if not identity["ok"]:
        corpus_meta = dict(corpus_meta)
        corpus_meta["has_blocking_metadata_issue"] = True
        corpus_meta["identity_issues"] = identity["issues"]

    sectors = sorted(
        {
            r.sector
            for r in rep_records
            if is_allowed_sector(r.sector)
        }
    )
    all_sectors = set(sectors)
    candidates = []
    rep_total = len(rep_records)
    raw_total = len(raw_records)

    raw_unassigned = [r for r in raw_records if not _record_is_sector_assigned(r)]
    raw_assigned = [r for r in raw_records if _record_is_sector_assigned(r)]
    raw_accounting = {
        "raw_total_records": raw_total,
        "raw_assigned_record_count": len(raw_assigned),
        "raw_unassigned_record_count": len(raw_unassigned),
        "raw_accounting_ok": len(raw_assigned) + len(raw_unassigned) == raw_total,
        "note": (
            "Raw accounting is for original-metadata visibility only. "
            "Held-out candidate distributions use representatives."
        ),
    }

    for sector in sectors:
        held, rest, unassigned = _assigned_sector_counts(rep_records, sector)
        raw_held, raw_rest, _raw_un = _assigned_sector_counts(raw_records, sector)

        held_legit = sum(1 for r in held if r.label == "legitimate")
        held_phish = sum(1 for r in held if r.label == "phishing")
        rest_legit = sum(1 for r in rest if r.label == "legitimate")
        rest_phish = sum(1 for r in rest if r.label == "phishing")

        held_for_groups = [
            r
            for r in rep_records
            if r.sector == sector and r.global_idx in record_to_group
        ]
        rest_for_groups = [
            r
            for r in rep_records
            if r.sector is not None
            and not is_missing_like_sector(r.sector)
            and r.sector != sector
            and r.global_idx in record_to_group
        ]
        held_groups = {record_to_group[r.global_idx] for r in held_for_groups}
        rest_groups = {record_to_group[r.global_idx] for r in rest_for_groups}
        held_legit_groups = {
            record_to_group[r.global_idx]
            for r in held_for_groups
            if r.label == "legitimate"
        }
        held_phish_groups = {
            record_to_group[r.global_idx]
            for r in held_for_groups
            if r.label == "phishing"
        }
        rest_legit_groups = {
            record_to_group[r.global_idx]
            for r in rest_for_groups
            if r.label == "legitimate"
        }
        rest_phish_groups = {
            record_to_group[r.global_idx]
            for r in rest_for_groups
            if r.label == "phishing"
        }
        shared_groups = held_groups & rest_groups
        affected = sum(
            1
            for r in rep_records
            if r.global_idx in record_to_group
            and record_to_group[r.global_idx] in shared_groups
        )

        held_total = held_legit + held_phish
        remaining_total = rest_legit + rest_phish
        unassigned_count = len(unassigned)
        accounted = held_total + remaining_total + unassigned_count
        record_accounting_ok = accounted == rep_total

        raw_held_total = sum(1 for r in raw_held if r.label in VALID_LABELS)
        raw_remaining_total = sum(1 for r in raw_rest if r.label in VALID_LABELS)

        both_held = held_legit > 0 and held_phish > 0
        both_rest = rest_legit > 0 and rest_phish > 0
        metadata_issue = (
            corpus_meta["has_blocking_metadata_issue"]
            or unassigned_count > 0
            or raw_accounting["raw_unassigned_record_count"] > 0
            or not identity["ok"]
        )
        structural = (
            both_held
            and both_rest
            and not metadata_issue
            and record_accounting_ok
        )
        ready_for_direct_use = structural and len(shared_groups) == 0

        explanation_parts = []
        if structural:
            explanation_parts.append(
                "both sides have two classes on representatives; metadata accounting ok"
            )
        else:
            if not both_held:
                explanation_parts.append("held-out side missing a class")
            if not both_rest:
                explanation_parts.append("remaining side missing a class")
            if metadata_issue:
                explanation_parts.append("metadata issues present; not directly usable")
            if not record_accounting_ok:
                explanation_parts.append("representative record accounting mismatch")
        if shared_groups:
            explanation_parts.append(
                f"cross-sector shared groups={len(shared_groups)}; "
                "not leakage-free ready without additional policy"
            )
        else:
            explanation_parts.append(
                "no shared similarity groups with remaining sectors"
            )
        explanation_parts.append(
            "structural suitability != statistical sufficiency or final selection"
        )
        explanation_parts.append(
            "candidate counts are representative-based; raw counts are informational"
        )

        candidates.append(
            {
                "sector": sector,
                "held_out_legitimate": held_legit,
                "held_out_phishing": held_phish,
                "held_out_total": held_total,
                "held_out_legitimate_groups": len(held_legit_groups),
                "held_out_phishing_groups": len(held_phish_groups),
                "held_out_total_groups": len(held_groups),
                "held_out_minority_class_groups": min(
                    len(held_legit_groups), len(held_phish_groups)
                ),
                "held_out_legitimate_ratio": safe_ratio(held_legit, held_total),
                "held_out_phishing_ratio": safe_ratio(held_phish, held_total),
                "remaining_legitimate": rest_legit,
                "remaining_phishing": rest_phish,
                "remaining_total": remaining_total,
                "remaining_legitimate_groups": len(rest_legit_groups),
                "remaining_phishing_groups": len(rest_phish_groups),
                "remaining_total_groups": len(rest_groups),
                "remaining_sector_count": len(all_sectors) - 1,
                "remaining_legitimate_ratio": safe_ratio(rest_legit, remaining_total),
                "remaining_phishing_ratio": safe_ratio(rest_phish, remaining_total),
                "unassigned_record_count": unassigned_count,
                "accounted_record_count": accounted,
                "record_accounting_ok": record_accounting_ok,
                "raw_held_out_total": raw_held_total,
                "raw_remaining_total": raw_remaining_total,
                "cross_sector_shared_group_count": len(shared_groups),
                "records_affected_if_shared_groups_excluded": affected,
                "both_classes_in_held_out": both_held,
                "both_classes_in_remaining": both_rest,
                "metadata_issue_flag": metadata_issue,
                "has_group_intersection_with_remaining": len(shared_groups) > 0,
                "basic_structural_suitability": structural,
                "ready_for_direct_use": ready_for_direct_use,
                "explanation": "; ".join(explanation_parts),
            }
        )

    ranked = sorted(
        candidates,
        key=lambda c: (
            -c["held_out_minority_class_groups"],
            -c["held_out_total_groups"],
            c["sector"],
        ),
    )
    return {
        "ranking_note": (
            "Display order uses minority-class group count, then total groups, "
            "then sector name. This ranking is NOT a final held-out sector selection. "
            "Counts are representative-based (F025)."
        ),
        "no_arbitrary_minimum_sample_threshold": True,
        "no_model_performance_prediction": True,
        "no_winner_declared": True,
        "corpus_metadata_assessment": corpus_meta,
        "identity_invariants": identity,
        "raw_accounting": raw_accounting,
        "representative_accounting_record_count": rep_total,
        "accounting_record_count": rep_total,
        "candidates": ranked,
    }


def verify_r4_reuse(rep_stats: dict, post_group_stats: dict) -> dict:
    checks = {
        "representative_total": rep_stats["representative_record_count"]
        == EXPECTED_R4_REP["total"],
        "representative_legitimate": rep_stats[
            "class_distribution_after_representative_selection"
        ].get("legitimate")
        == EXPECTED_R4_REP["legitimate"],
        "representative_phishing": rep_stats[
            "class_distribution_after_representative_selection"
        ].get("phishing")
        == EXPECTED_R4_REP["phishing"],
        "total_group_count": post_group_stats["total_group_count"]
        == EXPECTED_R4_REP["total_group_count"],
        "singleton_group_count": post_group_stats["singleton_group_count"]
        == EXPECTED_R4_REP["singleton_group_count"],
        "multi_record_group_count": post_group_stats["multi_record_group_count"]
        == EXPECTED_R4_REP["multi_record_group_count"],
        "records_in_multi_record_groups": post_group_stats[
            "records_in_multi_record_groups"
        ]
        == EXPECTED_R4_REP["records_in_multi_record_groups"],
        "max_group_size": post_group_stats["max_group_size"]
        == EXPECTED_R4_REP["max_group_size"],
        "multi_class_group_count": post_group_stats["multi_class_group_count"]
        == EXPECTED_R4_REP["multi_class_group_count"],
        "multi_sector_group_count": post_group_stats["multi_sector_group_count"]
        == EXPECTED_R4_REP["multi_sector_group_count"],
    }
    return {"checks": checks, "all_ok": all(checks.values()), "expected": EXPECTED_R4_REP}


def metadata_meaning_and_limits() -> dict:
    return {
        "distinctions": {
            "sector_field_present": (
                "Confirmed in R3/R5-A: both CSV files contain a sector column."
            ),
            "sector_field_complete": (
                "Completeness is measured empirically in R5-A via missing-like counts; "
                "presence of the column is not the same as completeness."
            ),
            "sector_covers_both_classes": (
                "Whether each sector label appears in both legitimate and phishing "
                "is measured in the sector×class tables; field existence alone does "
                "not imply balanced two-class coverage for every sector."
            ),
            "sector_labels_represent_real_world_sectors": (
                "Not established by R5-A. OLTA-TR is a synthetic dataset; sector is "
                "documented as a parametric domain/context attribute in the official "
                "Zenodo description. This does not prove faithful real-world sector "
                "representation."
            ),
        },
        "synthetic_heldout_interpretation": (
            "A held-out sector experiment on OLTA-TR would primarily measure "
            "generalization across OLTA-TR sector categories, not guarantee "
            "generalization to all real-world sectors."
        ),
        "metadata_generation_process": (
            "Detailed sector-label generation/validation process beyond the official "
            "dataset description is not independently re-verified here; treat as a "
            "limitation. No new external claims were invented."
        ),
        "sources_used": [
            "docs/DATA_SOURCE.md",
            "verified Zenodo dataset description recorded during R2",
            "R3/R4 audit outputs",
        ],
    }


def build_markdown(payload: dict) -> str:
    lines: list[str] = []
    lines.append("# R5-A Sektör Metadata ve Held-out Uygunluk Denetimi")
    lines.append("")
    lines.append("## 1. Ön Kontrol")
    lines.append("")
    for k, v in payload["precheck"].items():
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

    lines.append("## 3. Sektör Metadata Kalitesi")
    lines.append("")
    q = payload["sector_quality"]
    lines.append(f"- Missing-like tanımı: {q['missing_like_definition']}")
    lines.append(f"- Karşılaştırma notu: {q['comparison_normalization_note']}")
    quality_blocks = [q["overall"], *[q["per_class"][k] for k in sorted(q["per_class"])]]
    for block in quality_blocks:
        lines.append(f"### {block['subset']}")
        lines.append("")
        lines.append(f"- Toplam kayıt: {block['total_records']}")
        lines.append(f"- sector alanı mevcut: {block['sector_field_present']}")
        lines.append(f"- Boş sektör: {block['empty_sector_count']}")
        lines.append(
            f"- Whitespace-only sektör: {block['whitespace_only_sector_count']}"
        )
        lines.append(f"- Missing-like sektör: {block['missing_like_sector_count']}")
        lines.append(
            f"- Benzersiz ham sektör: {block['unique_raw_sector_count']}"
        )
        lines.append("- Frekanslar:")
        for row in block["raw_sector_frequencies"]:
            pct = row["percentage_within_subset"]
            pct_s = "null" if pct is None else f"{pct:.6f}"
            lines.append(
                f"  - `{row['sector']}`: {row['count']} ({pct_s})"
            )
        lines.append("")
    inc = q["possible_inconsistencies"]
    lines.append("### Olası tutarsızlık taraması")
    lines.append("")
    lines.append(f"- Ham benzersiz: {inc['raw_unique_sector_count']}")
    lines.append(
        f"- Karşılaştırma benzersiz: {inc['comparison_unique_sector_count']}"
    )
    lines.append(
        f"- Fark: {inc['difference_raw_vs_comparison_unique']}"
    )
    lines.append(
        f"- Variant grup sayısı: {len(inc['variant_groups_under_comparison_normalization'])}"
    )
    lines.append(f"- Not: {inc['decision_note']}")
    lines.append("")

    def emit_dist(title: str, dist: dict) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- Kayıt sayısı: {dist['record_count']}")
        lines.append(f"- Sınıf toplamları: {dist['class_totals']}")
        lines.append(
            f"- Missing-like sektör kayıt: {dist['missing_like_sector_records']}"
        )
        lines.append(f"- Toplam kontrolü: {dist['totals_check']}")
        lines.append("")
        lines.append(
            "| Sektör | Legit | Phish | Toplam | Legit% | Phish% | Azınlık | Maj/Min | Tek sınıf | Veri% |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for row in dist["sectors"]:
            lines.append(
                "| {sector} | {legitimate_count} | {phishing_count} | {total_count} | {lp} | {pp} | {minority_class_count} | {mm} | {single_class_only} | {ap} |".format(
                    sector=row["sector"],
                    legitimate_count=row["legitimate_count"],
                    phishing_count=row["phishing_count"],
                    total_count=row["total_count"],
                    lp=("null" if row["legitimate_percentage"] is None else f"{row['legitimate_percentage']:.4f}"),
                    pp=("null" if row["phishing_percentage"] is None else f"{row['phishing_percentage']:.4f}"),
                    minority_class_count=row["minority_class_count"],
                    mm=(
                        "null"
                        if row["majority_minority_ratio"] is None
                        else f"{row['majority_minority_ratio']:.4f}"
                    ),
                    single_class_only=row["single_class_only"],
                    ap=(
                        "null"
                        if row["percentage_of_all_records"] is None
                        else f"{row['percentage_of_all_records']:.4f}"
                    ),
                )
            )
        lines.append("")

    emit_dist("4. Ham Veri Sektör Dağılımı", payload["raw_sector_class_distribution"])
    emit_dist(
        "5. Temsilci Veri Sektör Dağılımı",
        payload["representative_sector_class_distribution"],
    )

    lines.append("## 6. Sektör Bazlı Sınıf Dengesi")
    lines.append("")
    lines.append(
        "Denge özeti temsilci tablo satırlarındaki maj/min oranı ve tek-sınıf bayraklarından okunur. "
        "Sıfır azınlıkta oran null + ratio_status ile işaretlenir."
    )
    lines.append("")

    lines.append("## 7. Bağımsız Benzerlik Grupları")
    lines.append("")
    sg = payload["sector_group_distribution"]
    lines.append(
        f"- Missing-like sektör kayıt: {sg['missing_like_sector_records']}"
    )
    lines.append("")
    lines.append(
        "| Sektör | Kayıt | Grup | Legit grup | Phish grup | Tekil | Çoklu | Max | Azınlık grup |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sg["sectors"]:
        lines.append(
            f"| {row['sector']} | {row['total_records']} | {row['unique_similarity_groups']} | "
            f"{row['legitimate_groups']} | {row['phishing_groups']} | {row['singleton_groups']} | "
            f"{row['multi_record_groups']} | {row['max_group_size']} | {row['minority_class_group_count']} |"
        )
    lines.append("")

    lines.append("## 8. Sektörler Arası Leakage Riski")
    lines.append("")
    cross = sg["cross_sector_groups"]
    for k, v in cross.items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    lines.append("## 9. Held-out Aday Karşılaştırması")
    lines.append("")
    cand = payload["heldout_candidates"]
    lines.append(f"- {cand['ranking_note']}")
    lines.append(
        f"- arbitrary min threshold yok: {cand['no_arbitrary_minimum_sample_threshold']}"
    )
    lines.append(
        f"- model başarı tahmini yok: {cand['no_model_performance_prediction']}"
    )
    lines.append(f"- kazanan ilan edilmedi: {cand['no_winner_declared']}")
    lines.append("")
    lines.append(
        "| Sektör | HO L | HO P | HO Top | HO Lgrp | HO Pgrp | Azınlık grp | Kal L | Kal P | Kal Top | Kal sektör | Cross grp | İki sınıf | Yapısal | Açıklama |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
    for row in cand["candidates"]:
        lines.append(
            f"| {row['sector']} | {row['held_out_legitimate']} | {row['held_out_phishing']} | "
            f"{row['held_out_total']} | {row['held_out_legitimate_groups']} | "
            f"{row['held_out_phishing_groups']} | {row['held_out_minority_class_groups']} | "
            f"{row['remaining_legitimate']} | {row['remaining_phishing']} | {row['remaining_total']} | "
            f"{row['remaining_sector_count']} | {row['cross_sector_shared_group_count']} | "
            f"{row['both_classes_in_held_out'] and row['both_classes_in_remaining']} | "
            f"{row['basic_structural_suitability']} | {row['explanation']} |"
        )
    lines.append("")

    lines.append("## 10. Otomatik Test Sonuçları")
    lines.append("")
    for k, v in payload["unit_tests"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    lines.append("## 11. Metadata Anlamı ve Sınırlılıklar")
    lines.append("")
    mm = payload["metadata_meaning"]
    for k, v in mm["distinctions"].items():
        lines.append(f"- {k}: {v}")
    lines.append(
        f"- synthetic_heldout_interpretation: {mm['synthetic_heldout_interpretation']}"
    )
    lines.append(
        f"- metadata_generation_process: {mm['metadata_generation_process']}"
    )
    lines.append("")

    lines.append("## 12. R5-B'ye Bırakılan Kararlar")
    lines.append("")
    for item in payload["deferred_to_r5b"]:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## 13. R5-A Sonucu")
    lines.append("")
    lines.append(payload["r5a_result"])
    lines.append("")
    lines.append(
        "PASS, held-out deneyinin kesin uygulanabilirliği anlamına gelmez; "
        "yalnız sektör denetiminin doğru ve eksiksiz yapıldığını ifade eder."
    )
    lines.append("")
    lines.append("D001 BEKLEMEDE bırakılmıştır. R5 genel durumu BEKLEMEDE bırakılmıştır.")
    lines.append("")
    return "\n".join(lines)


def run_sector_audit(root: Path | None = None) -> dict:
    root = root or project_root()
    t0 = time.perf_counter()

    precheck = {
        "D001": "BEKLEMEDE",
        "git_working_tree_initial": "NOT_RUN",
        "raw_csv_gitignored": "NOT_VERIFIED",
        "sector_and_email_without_url_present": True,
        "r4_policy_reuse": "leakage_policy.py helpers",
        "note": "Fixed stage-completion claims removed; use measured evidence fields.",
    }

    integrity_before = {
        name: verify_integrity(
            root / "data" / "raw" / name, expected["size"], expected["md5"]
        )
        for name, expected in EXPECTED_FILES.items()
    }
    if not all(v["match"] for v in integrity_before.values()):
        raise RuntimeError("integrity failed before analysis")

    records = load_policy_records(root)
    if len(records) != 18305:
        raise RuntimeError(f"unexpected raw count: {len(records)}")

    sector_quality = audit_raw_sector_values(records)
    raw_dist = sector_class_distribution(records)

    rep_result = select_normalized_representatives(records)
    similarity = compute_similarity_edges(records)
    full_graph = build_full_policy_graph(records, similarity)
    post_map = map_representatives_to_groups(records, rep_result, full_graph)
    post_stats = summarize_groups(
        records,
        full_graph["record_to_group"],
        full_graph["groups"],
        active_indices={r.global_idx for r in rep_result["representatives"]},
    )
    r4_check = verify_r4_reuse(rep_result["stats"], post_stats)
    if not r4_check["all_ok"]:
        raise RuntimeError(f"R4 reuse mismatch: {r4_check}")

    reps: list[PolicyRecord] = rep_result["representatives"]
    rep_dist = sector_class_distribution(reps)
    sector_groups = sector_group_distribution(reps, post_map["record_to_group"])
    heldout = heldout_candidate_matrix(
        reps,
        post_map["record_to_group"],
        all_records=records,
    )

    integrity_after = {
        name: verify_integrity(
            root / "data" / "raw" / name, expected["size"], expected["md5"]
        )
        for name, expected in EXPECTED_FILES.items()
    }
    if not all(v["match"] for v in integrity_after.values()):
        raise RuntimeError("raw files changed during analysis")

    elapsed = time.perf_counter() - t0
    unique_sectors = sorted(
        {
            raw
            for r in records
            for raw in [record_sector_raw(r)]
            if is_allowed_sector(raw)
        }
    )
    unknown_unique = len(
        {
            raw
            for r in records
            for raw in [record_sector_raw(r)]
            if raw is not None
            and not is_missing_like_sector(raw)
            and not is_allowed_sector(raw)
        }
    )

    return {
        "stage": "R5-A",
        "python_version": sys.version,
        "precheck": precheck,
        "integrity": {"before": integrity_before, "after": integrity_after},
        "r4_reuse_verification": r4_check,
        "sector_quality": sector_quality,
        "unique_raw_sector_names": unique_sectors,
        "unique_raw_sector_count": len(unique_sectors),
        "unknown_unique_sector_count": unknown_unique,
        "sector_privacy_note": (
            "unique_raw_sector_names lists allowlisted labels only; unknowns aggregated."
        ),
        "raw_sector_class_distribution": raw_dist,
        "representative_sector_class_distribution": rep_dist,
        "sector_group_distribution": sector_groups,
        "heldout_candidates": heldout,
        "metadata_meaning": metadata_meaning_and_limits(),
        "deferred_to_r5b": [
            "final held-out sector selection",
            "D001 sector usability decision (ACCEPT/REJECT/REVISE)",
            "whether held-out sector experiment will be applied",
            "any sector label harmonization policy, if ever needed",
            "R6 split construction",
        ],
        "performance": {
            "total_runtime_seconds": elapsed,
            "word_runtime_seconds": similarity["word_runtime_seconds"],
            "char_runtime_seconds": similarity["char_runtime_seconds"],
            "completed": True,
        },
        "limitations": [
            "No held-out sector was selected.",
            "No split files were created.",
            "Sector labels were not merged or rewritten.",
            "Structural suitability is not statistical sufficiency.",
            "Synthetic sector categories do not guarantee real-world sector generalization.",
            "Current thresholds do not capture all semantic similarity.",
        ],
        "r5a_result": "PASS",
        "notes": [
            "Raw CSV files were not modified.",
            "REVISION_PLAN.md and DECISIONS.md were not modified.",
            "D001 remains BEKLEMEDE.",
            "R5 overall status remains BEKLEMEDE.",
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
            git_path_ignored,
            git_working_tree_status,
            load_unittest_sidecar,
            source_and_tests_fingerprints,
        )
    except ImportError:  # pragma: no cover
        from src.evidence import (  # type: ignore
            accept_only_real_pass,
            git_path_ignored,
            git_working_tree_status,
            load_unittest_sidecar,
            source_and_tests_fingerprints,
        )

    sidecar = out_dir / "r5a_unittest_summary.json"
    fps = source_and_tests_fingerprints(root)
    unit_tests = load_unittest_sidecar(sidecar, expected_fingerprints=fps)

    try:
        payload = run_sector_audit(root)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    git_ev = git_working_tree_status(root)
    ignore_legit = git_path_ignored("data/raw/legitimate.csv", root)
    ignore_phish = git_path_ignored("data/raw/phishing.csv", root)
    payload["precheck"] = dict(payload.get("precheck", {}))
    # Replace fixed claims with measured evidence only.
    payload["precheck"]["git_working_tree_initial"] = git_ev.get("detail", "NOT_VERIFIED")
    payload["precheck"]["git_working_tree_status"] = git_ev.get("status", "NOT_VERIFIED")
    payload["precheck"]["raw_csv_gitignored"] = {
        "legitimate.csv": ignore_legit,
        "phishing.csv": ignore_phish,
    }
    payload["precheck"].pop("R1_R4", None)
    payload["precheck"].pop("R5_R20", None)
    payload["fingerprints"] = fps
    payload["unit_tests"] = unit_tests
    if not accept_only_real_pass(unit_tests.get("result")):
        payload["r5a_result"] = "FAIL"

    # Ensure no internal edge maps leaked
    json_path = out_dir / "r5_sector_audit.json"
    md_path = out_dir / "R5_SECTOR_AUDIT.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(build_markdown(payload), encoding="utf-8")
    print(f"R5-A: {payload['r5a_result']}")
    print(f"Wrote: {json_path}")
    print(f"Wrote: {md_path}")
    return 0 if payload["r5a_result"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

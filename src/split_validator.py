#!/usr/bin/env python3
"""Synthetic-capable train/validation/test split validator (R6 readiness).

Does not create real OLTA-TR splits. Standard library only.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from leakage_policy import is_missing_like_sector


REQUIRED_PARTITIONS = ("train", "validation", "test")
VALID_LABELS = frozenset({"legitimate", "phishing"})
VALID_MODES = frozenset({"full", "partial"})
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


def _is_valid_id(value: object) -> bool:
    # Reject bool (subclass of int) and non-int / negative ids.
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_valid_sector_value(value: object) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if not isinstance(value, str):
        return False
    if is_missing_like_sector(value):
        return False
    return value in ALLOWED_SECTORS


def validate_split(
    partition_to_record_ids: dict[str, Iterable[int]],
    *,
    record_to_group: dict[int, int] | None = None,
    known_record_ids: set[int] | None = None,
    record_labels: dict[int, str] | None = None,
    record_sectors: dict[int, str | None] | None = None,
    held_out_sector: str | None = None,
    mode: str = "full",
) -> dict:
    """Validate splits.

    mode:
      - \"partial\": structural checks that can run with available evidence
      - \"full\": requires group map, known ids, labels; held-out extras when sector set
    Full PASS is never granted when required evidence is missing.
    """
    parts = {k: list(v) for k, v in partition_to_record_ids.items()}
    issues: list[str] = []
    missing_evidence: list[str] = []

    if mode not in VALID_MODES:
        issues.append("invalid_mode")

    unexpected = [k for k in parts if k not in REQUIRED_PARTITIONS]
    if unexpected:
        issues.append(f"unexpected_partitions:{','.join(sorted(unexpected))}")

    for name in REQUIRED_PARTITIONS:
        if name not in parts:
            issues.append(f"missing_partition:{name}")
        elif len(parts[name]) == 0:
            issues.append(f"empty_partition:{name}")

    unknown_ids: list[int] = []
    invalid_ids: list[object] = []
    dup_within: dict[str, int] = {}
    for name, ids in parts.items():
        for i in ids:
            if not _is_valid_id(i):
                invalid_ids.append(i)
        if len(ids) != len(set(ids)):
            dup_within[name] = len(ids) - len(set(ids))
            issues.append(f"duplicate_ids_in_partition:{name}")
        if known_record_ids is not None:
            for i in ids:
                if _is_valid_id(i) and i not in known_record_ids:
                    unknown_ids.append(i)
    if invalid_ids:
        issues.append("invalid_record_ids")
    if unknown_ids:
        issues.append("unknown_record_ids")

    names = sorted(parts)
    record_intersections: dict[str, int] = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            inter = set(parts[na]) & set(parts[nb])
            record_intersections[f"{na}__{nb}"] = len(inter)
            if inter:
                issues.append(f"record_intersection:{na}__{nb}")

    all_assigned = [i for ids in parts.values() for i in ids if _is_valid_id(i)]
    assigned_set = set(all_assigned)
    missing_records = None
    extra_records = None
    if known_record_ids is not None:
        missing_records = sorted(known_record_ids - assigned_set)
        extra_records = sorted(assigned_set - known_record_ids)
        if missing_records:
            issues.append("missing_records_vs_known")
        if extra_records:
            issues.append("extra_records_vs_known")
    elif mode == "full":
        missing_evidence.append("known_record_ids")

    group_intersections: dict[str, int] = {}
    missing_group_map = 0
    invalid_group_ids = 0
    if record_to_group is None:
        if mode == "full":
            missing_evidence.append("record_to_group")
            issues.append("group_map_required")
    else:
        part_groups: dict[str, set[int]] = {}
        for name, ids in parts.items():
            gset: set[int] = set()
            for i in ids:
                if not _is_valid_id(i):
                    continue
                if i not in record_to_group:
                    missing_group_map += 1
                    continue
                gid = record_to_group[i]
                if gid is None or not _is_valid_id(gid):
                    invalid_group_ids += 1
                    continue
                gset.add(gid)
            part_groups[name] = gset
        if missing_group_map:
            issues.append("missing_group_mapping")
        if invalid_group_ids:
            issues.append("invalid_group_ids")
        gnames = sorted(part_groups)
        for a in range(len(gnames)):
            for b in range(a + 1, len(gnames)):
                na, nb = gnames[a], gnames[b]
                inter = part_groups[na] & part_groups[nb]
                group_intersections[f"{na}__{nb}"] = len(inter)
                if inter:
                    issues.append(f"group_intersection:{na}__{nb}")

    class_dist: dict[str, dict[str, int]] = {}
    if record_labels is None:
        if mode == "full":
            missing_evidence.append("record_labels")
            issues.append("labels_required")
    else:
        for name, ids in parts.items():
            counts: Counter[str] = Counter()
            for i in ids:
                if not _is_valid_id(i):
                    continue
                label = record_labels.get(i)
                if label not in VALID_LABELS:
                    issues.append("invalid_label")
                    counts["INVALID"] += 1
                else:
                    counts[label] += 1
            class_dist[name] = dict(counts)
            present = {k for k, v in counts.items() if v > 0 and k in VALID_LABELS}
            if len(present) < 2 and name in REQUIRED_PARTITIONS and parts.get(name):
                issues.append(f"missing_class_in_partition:{name}")

    heldout_leak = None
    sector_coverage = None
    if held_out_sector is not None:
        if record_sectors is None:
            missing_evidence.append("record_sectors")
            issues.append("held_out_requires_sector_map")
        else:
            train_val_ids = set(parts.get("train", [])) | set(parts.get("validation", []))
            test_ids = set(parts.get("test", []))
            coverage_ids = (
                set(known_record_ids)
                if known_record_ids is not None
                else (train_val_ids | test_ids)
            )
            missing_sector_meta = sorted(
                i for i in coverage_ids if _is_valid_id(i) and i not in record_sectors
            )
            invalid_sector_meta = sorted(
                i
                for i in coverage_ids
                if _is_valid_id(i)
                and i in record_sectors
                and not _is_valid_sector_value(record_sectors.get(i))
            )
            sector_coverage = {
                "expected_record_count": len(coverage_ids),
                "missing_sector_metadata_count": len(missing_sector_meta),
                "invalid_sector_metadata_count": len(invalid_sector_meta),
            }
            if missing_sector_meta:
                issues.append("incomplete_sector_metadata_coverage")
            if invalid_sector_meta:
                issues.append("invalid_or_missing_like_sector_metadata")
            # Train/validation must carry valid non-held-out sectors; incomplete maps
            # must never yield full PASS even when test Education rows look correct.
            train_val_invalid = [
                i
                for i in train_val_ids
                if _is_valid_id(i)
                and (
                    i not in record_sectors
                    or not _is_valid_sector_value(record_sectors.get(i))
                )
            ]
            if train_val_invalid:
                issues.append("train_validation_sector_metadata_invalid")

            leaked = [
                i
                for i in train_val_ids
                if _is_valid_id(i) and record_sectors.get(i) == held_out_sector
            ]
            non_held_in_test = [
                i
                for i in test_ids
                if _is_valid_id(i)
                and (
                    i not in record_sectors
                    or record_sectors.get(i) != held_out_sector
                )
            ]
            expected_held = {
                i
                for i, sec in record_sectors.items()
                if sec == held_out_sector
                and (known_record_ids is None or i in known_record_ids)
            }
            missing_held_in_test = sorted(expected_held - test_ids)
            heldout_leak = {
                "held_out_sector": held_out_sector,
                "train_validation_heldout_record_count": len(leaked),
                "test_non_heldout_record_count": len(non_held_in_test),
                "missing_heldout_in_test_count": len(missing_held_in_test),
                "sector_metadata_coverage": sector_coverage,
            }
            if leaked:
                issues.append("held_out_sector_in_train_or_validation")
            if non_held_in_test:
                issues.append("non_held_out_sector_in_test")
            if missing_held_in_test:
                issues.append("held_out_records_missing_from_test")
            if not any(
                _is_valid_id(i) and record_sectors.get(i) == held_out_sector for i in test_ids
            ):
                issues.append("held_out_sector_absent_from_test")
    elif mode == "full" and record_sectors is None and held_out_sector is None:
        # Full mode without held-out still benefits from complete sector maps when provided;
        # absence alone is not required unless held-out is requested.
        pass

    partial_ok = not issues and mode in VALID_MODES
    full_ok = partial_ok and not missing_evidence and mode == "full"
    # When mode=full, ok means full_ok; when partial, ok is partial_ok but full_pass False.
    if mode == "full":
        ok = full_ok
    elif mode == "partial":
        ok = partial_ok
    else:
        ok = False

    return {
        "ok": ok,
        "full_validation_pass": full_ok,
        "partial_validation_pass": partial_ok,
        "mode": mode,
        "issues": issues,
        "missing_evidence": missing_evidence,
        "partition_sizes": {k: len(v) for k, v in parts.items()},
        "duplicate_ids_within_partition": dup_within,
        "unknown_record_id_count": len(set(unknown_ids)),
        "pairwise_record_intersections": record_intersections,
        "missing_record_count": None if missing_records is None else len(missing_records),
        "extra_record_count": None if extra_records is None else len(extra_records),
        "missing_group_mapping_count": missing_group_map,
        "pairwise_group_intersections": group_intersections,
        "class_distributions": class_dist,
        "held_out_check": heldout_leak,
        "sector_metadata_coverage": sector_coverage,
        "note": (
            "Validator only. Does not create or modify splits. "
            "Full PASS requires complete evidence; missing maps never yield full PASS."
        ),
    }


def groups_disjoint_via_sets(
    partition_to_record_ids: dict[str, Iterable[int]],
    record_to_group: dict[int, int],
) -> dict[str, int]:
    part_groups: dict[str, set[int]] = {}
    for name, ids in partition_to_record_ids.items():
        part_groups[name] = {
            record_to_group[i]
            for i in ids
            if i in record_to_group and _is_valid_id(record_to_group[i])
        }
    names = sorted(part_groups)
    out: dict[str, int] = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            out[f"{na}__{nb}"] = len(part_groups[na] & part_groups[nb])
    return out


def groups_disjoint_bruteforce_pairs(
    partition_to_record_ids: dict[str, Iterable[int]],
    record_to_group: dict[int, int],
) -> dict[str, int]:
    parts = {k: list(v) for k, v in partition_to_record_ids.items()}
    names = sorted(parts)
    out: dict[str, int] = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            na, nb = names[a], names[b]
            shared: set[int] = set()
            for i in parts[na]:
                gi = record_to_group.get(i)
                if gi is None or not _is_valid_id(gi):
                    continue
                for j in parts[nb]:
                    gj = record_to_group.get(j)
                    if gj is not None and _is_valid_id(gj) and gi == gj:
                        shared.add(gi)
            out[f"{na}__{nb}"] = len(shared)
    return out

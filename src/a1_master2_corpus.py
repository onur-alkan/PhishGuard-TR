#!/usr/bin/env python3
"""A1-MASTER-2 corpus reproduction into results/a1_master2/ (no overwrite of historical).

Builds original and H4-SAFE candidate views. Does not finalize input policy.
Standard library only. Does not publish raw email bodies/URLs/IDs.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import data_audit as da
import duplicate_audit as dup
import evidence as ev
import input_policy as ip
import leakage_policy as lp
import near_duplicate_audit as nd
import sector_audit as sa


OUT_DIR_NAME = "a1_master2"


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def integrity_snapshot(root: Path) -> dict:
    raw = root / "data" / "raw"
    out = {}
    for name, expected in da.EXPECTED.items():
        path = raw / name
        size = path.stat().st_size
        digest = _md5(path)
        out[name] = {
            "byte_size": size,
            "md5": digest,
            "expected_byte_size": expected["size"],
            "expected_md5": expected["md5"],
            "match": size == expected["size"] and digest == expected["md5"].lower(),
        }
    return out


def run_r3(root: Path) -> dict:
    raw = root / "data" / "raw"
    paths = {
        "legitimate.csv": raw / "legitimate.csv",
        "phishing.csv": raw / "phishing.csv",
    }
    integrity = {
        name: da.verify_integrity(path, da.EXPECTED[name]["size"], da.EXPECTED[name]["md5"])
        for name, path in paths.items()
    }
    encodings = {name: da.detect_encoding(path) for name, path in paths.items()}
    delimiters = {
        name: da.detect_delimiter(path, encodings[name]) for name, path in paths.items()
    }
    audits = {
        name: da.audit_csv(
            path,
            encodings[name],
            delimiters[name],
            expected_header=da.EXPECTED[name]["header"],
            expected_rows=da.EXPECTED[name]["rows"],
        )
        for name, path in paths.items()
    }
    return {
        "integrity": integrity,
        "encodings": encodings,
        "delimiters": delimiters,
        "files": {
            name: {
                "data_row_count": a["data_row_count"],
                "schema_valid": a["schema_valid"],
                "row_count_valid": a["row_count_valid"],
                "modeling_record_acceptance_ok": a["modeling_record_acceptance_ok"],
                "empty_required_text_count": a["empty_required_text_count"],
                "parse_error_count": a["parse_error_count"],
                "sector_unique_published": len(a["sector"].get("value_frequencies") or []),
                "values_published_columns": [
                    f["column"] for f in a.get("low_cardinality_fields", [])
                ],
            }
            for name, a in audits.items()
        },
        "observed_total_rows": sum(a["data_row_count"] for a in audits.values()),
        "r3b_pass": all(
            integrity[n]["match"]
            and audits[n]["schema_valid"]
            and audits[n]["row_count_valid"]
            and audits[n]["modeling_record_acceptance_ok"]
            for n in paths
        ),
    }


@dataclass
class ViewRecord:
    global_idx: int
    label: str
    sector: str | None
    sector_raw: str | None
    exact_text: str
    normalized_text: str
    source_file: str
    row_index: int


def build_views(root: Path) -> tuple[list[ViewRecord], list[ViewRecord], dict]:
    policy = lp.load_policy_records(root)
    original: list[ViewRecord] = []
    candidate: list[ViewRecord] = []
    changed = 0
    emptied = 0
    for r in policy:
        original.append(
            ViewRecord(
                r.global_idx,
                r.label,
                r.sector,
                r.sector_raw,
                r.exact_text,
                r.normalized_text,
                r.source_file,
                r.row_index,
            )
        )
        cleaned = ip.apply_h4_safe(r.exact_text)
        if cleaned != r.exact_text:
            changed += 1
        if cleaned.strip() == "":
            emptied += 1
        candidate.append(
            ViewRecord(
                r.global_idx,
                r.label,
                r.sector,
                r.sector_raw,
                cleaned,
                nd.normalize_for_audit(cleaned) if cleaned.strip() else "",
                r.source_file,
                r.row_index,
            )
        )
    hygiene = {
        "changed_record_count": changed,
        "empty_after_h4_safe_count": emptied,
        "policy": "H4_SAFE_CANDIDATE_PENDING_APPROVAL",
    }
    return original, candidate, hygiene


def _dup_stats(records: list[ViewRecord]) -> dict:
    # Build duplicate_audit.Record-compatible objects via simple namespace.
    from duplicate_audit import Record, scope_stats, normalized_extra_matches

    converted = []
    for r in records:
        empty = r.exact_text.strip() == ""
        converted.append(
            Record(
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                text=r.exact_text,
                is_empty_or_whitespace=empty,
            )
        )
    non_empty = [r for r in converted if not r.is_empty_or_whitespace]
    exact = scope_stats(non_empty, normalized=False)
    norm = scope_stats(non_empty, normalized=True)
    extra = normalized_extra_matches(non_empty)
    # class conflicts
    by_norm: dict[str, set[str]] = defaultdict(set)
    for r in non_empty:
        by_norm[dup.normalize_for_audit(r.text)].add(r.label)
    cross_class = sum(1 for labs in by_norm.values() if len(labs) > 1)
    by_norm_sec: dict[str, set[str | None]] = defaultdict(set)
    for r in non_empty:
        by_norm_sec[dup.normalize_for_audit(r.text)].add(r.sector)
    cross_sector = sum(
        1
        for secs in by_norm_sec.values()
        if len({s for s in secs if s is not None}) > 1
    )
    return {
        "analyzed_non_empty": len(non_empty),
        "empty_or_whitespace": len(converted) - len(non_empty),
        "exact_excess": exact["excess_records"],
        "normalized_excess": norm["excess_records"],
        "additional_excess_due_to_normalization": extra[
            "additional_excess_due_to_normalization"
        ],
        "accounting_identity_ok": (
            norm["excess_records"] - exact["excess_records"]
            == extra["additional_excess_due_to_normalization"]
        ),
        "normalized_cross_class_groups": cross_class,
        "normalized_cross_sector_groups": cross_sector,
    }


def _near_dup_counts(records: list[ViewRecord]) -> dict:
    items = []
    compact_to_gid: list[int] = []
    for r in records:
        if r.normalized_text.strip() == "":
            continue
        items.append(
            nd.Item(
                idx=len(items),
                label=r.label,
                sector=r.sector,
                normalized_text=r.normalized_text,
                exact_text=r.exact_text,
            )
        )
        compact_to_gid.append(r.global_idx)
    word_sets = [nd.word_3grams(it.normalized_text) for it in items]
    char_sets = [nd.char_5grams(it.normalized_text) for it in items]
    word_pairs, _wmeta = nd.find_pairs_exact(word_sets, 0.70)
    char_pairs, _cmeta = nd.find_pairs_exact(char_sets, 0.80)

    def _pairset(pairs):
        out = set()
        for item in pairs:
            i, j = item[0], item[1]
            out.add((i, j) if i < j else (j, i))
        return out

    w = _pairset(word_pairs)
    c = _pairset(char_pairs)
    inter = w & c
    union = w | c
    return {
        "records_with_text": len(items),
        "word_0_70_pairs": len(w),
        "char_0_80_pairs": len(c),
        "intersection_pairs": len(inter),
        "union_pairs": len(union),
        "word_edges": w,
        "char_edges": c,
        "union_edges": union,
        "compact_to_gid": compact_to_gid,
        "word_sets": word_sets,
        "char_sets": char_sets,
    }


def _near_dup_incremental(
    original: list[ViewRecord],
    candidate: list[ViewRecord],
    original_near: dict,
) -> dict:
    """Reuse unchanged-record edges; re-evaluate all pairs touching changed texts."""
    # Compact indices follow non-empty normalized_text order on each view.
    def compact(view: list[ViewRecord]) -> tuple[list[ViewRecord], list[int]]:
        rows = []
        gids = []
        for r in view:
            if r.normalized_text.strip() == "":
                continue
            rows.append(r)
            gids.append(r.global_idx)
        return rows, gids

    o_rows, o_gids = compact(original)
    c_rows, c_gids = compact(candidate)
    # Require same global membership for incremental reuse.
    if o_gids != c_gids:
        return _near_dup_counts(candidate)

    gid_to_compact = {g: i for i, g in enumerate(o_gids)}
    changed = {
        i
        for i, (o, c) in enumerate(zip(o_rows, c_rows))
        if o.normalized_text != c.normalized_text
    }
    word_sets = [nd.word_3grams(r.normalized_text) for r in c_rows]
    char_sets = [nd.char_5grams(r.normalized_text) for r in c_rows]
    thr_w = nd.threshold_rational(0.70)
    thr_c = nd.threshold_rational(0.80)

    def keep_untouched(edges: set[tuple[int, int]]) -> set[tuple[int, int]]:
        return {e for e in edges if e[0] not in changed and e[1] not in changed}

    w = keep_untouched(original_near["word_edges"])
    c = keep_untouched(original_near["char_edges"])
    n = len(c_rows)
    for i in sorted(changed):
        for j in range(n):
            if j == i:
                continue
            a, b = (i, j) if i < j else (j, i)
            counts_w = nd.jaccard_counts(word_sets[a], word_sets[b])
            if counts_w is None:
                w.discard((a, b))
            else:
                inter_w, union_w = counts_w
                if nd.meets_jaccard_threshold(inter_w, union_w, thr_w):
                    w.add((a, b))
                else:
                    w.discard((a, b))
            counts_c = nd.jaccard_counts(char_sets[a], char_sets[b])
            if counts_c is None:
                c.discard((a, b))
            else:
                inter_c, union_c = counts_c
                if nd.meets_jaccard_threshold(inter_c, union_c, thr_c):
                    c.add((a, b))
                else:
                    c.discard((a, b))
    inter = w & c
    union = w | c
    return {
        "records_with_text": n,
        "word_0_70_pairs": len(w),
        "char_0_80_pairs": len(c),
        "intersection_pairs": len(inter),
        "union_pairs": len(union),
        "word_edges": w,
        "char_edges": c,
        "union_edges": union,
        "compact_to_gid": c_gids,
        "incremental_changed_compact_count": len(changed),
        "method": "incremental_reuse_unchanged_edges",
    }


def _policy_records_from_view(view: list[ViewRecord]) -> list[lp.PolicyRecord]:
    out = []
    for r in view:
        if r.exact_text.strip() == "":
            # Keep empty texts out of similarity graph inputs; still counted upstream.
            continue
        out.append(
            lp.PolicyRecord(
                global_idx=r.global_idx,
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                exact_text=r.exact_text,
                normalized_text=r.normalized_text,
                metadata={},
                sector_raw=r.sector_raw,
            )
        )
    return out


def analyze_view(
    name: str,
    view: list[ViewRecord],
    *,
    baseline_mode: bool,
    near: dict | None = None,
) -> dict:
    t0 = time.perf_counter()
    dup_stats = _dup_stats(view)
    if near is None:
        near = _near_dup_counts(view)
    policy_recs = _policy_records_from_view(view)
    # Representative selection on this view's texts
    # Rebuild PolicyRecords including empties for accounting? selection uses all non-skipped.
    # Use full view mapped to PolicyRecord; empty text cannot load in production loader,
    # but candidate may empty some. Keep them as records with empty exact for counting only.
    full_policy = []
    for r in view:
        full_policy.append(
            lp.PolicyRecord(
                global_idx=r.global_idx,
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                exact_text=r.exact_text if r.exact_text.strip() else " ",
                normalized_text=r.normalized_text if r.normalized_text.strip() else " ",
                metadata={},
                sector_raw=r.sector_raw,
            )
        )
    # Prefer non-empty texts for similarity; use policy_recs for graph
    rep = lp.select_normalized_representatives(policy_recs if policy_recs else full_policy)
    # For baseline_mode, attach expected-count check; for candidate, report only.
    sim = {
        "word_edges": near["word_edges"],
        "char_edges": near["char_edges"],
        "union_edges": near["union_edges"],
        "normalized_edges": lp.normalized_duplicate_edge_set(policy_recs),
        "word_runtime_seconds": None,
        "char_runtime_seconds": None,
    }
    # Remap edges from compact item idx to global_idx
    compact_to_gid = near["compact_to_gid"]
    idx_to_gid = {i: gid for i, gid in enumerate(compact_to_gid)}

    def remap(edges: set[tuple[int, int]]) -> set[tuple[int, int]]:
        out = set()
        for i, j in edges:
            gi, gj = idx_to_gid[i], idx_to_gid[j]
            out.add((gi, gj) if gi < gj else (gj, gi))
        return out

    sim_mapped = {
        "word_edges": remap(near["word_edges"]),
        "char_edges": remap(near["char_edges"]),
        "union_edges": remap(near["union_edges"]),
        "normalized_edges": sim["normalized_edges"],
        "word_runtime_seconds": 0.0,
        "char_runtime_seconds": 0.0,
    }
    # build graph on policy_recs order: global_idx may not be 0..n-1 contiguous if empties removed
    # leakage build_groups_from_edges expects indices 0..n-1 matching records list order.
    # Reindex policy_recs.
    reindexed = []
    old_to_new = {}
    for new_i, r in enumerate(policy_recs):
        old_to_new[r.global_idx] = new_i
        reindexed.append(
            lp.PolicyRecord(
                global_idx=new_i,
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                exact_text=r.exact_text,
                normalized_text=r.normalized_text,
                metadata=r.metadata,
                sector_raw=r.sector_raw,
            )
        )

    def remap_to_new(edges: set[tuple[int, int]]) -> set[tuple[int, int]]:
        out = set()
        for i, j in edges:
            if i not in old_to_new or j not in old_to_new:
                continue
            a, b = old_to_new[i], old_to_new[j]
            out.add((a, b) if a < b else (b, a))
        return out

    sim_new = {
        "word_edges": remap_to_new(sim_mapped["word_edges"]),
        "char_edges": remap_to_new(sim_mapped["char_edges"]),
        "union_edges": remap_to_new(sim_mapped["union_edges"]),
        "normalized_edges": lp.normalized_duplicate_edge_set(reindexed),
        "word_runtime_seconds": 0.0,
        "char_runtime_seconds": 0.0,
    }
    full_graph = lp.build_full_policy_graph(reindexed, sim_new)
    rep_result = lp.select_normalized_representatives(reindexed)
    post = lp.map_representatives_to_groups(reindexed, rep_result, full_graph)
    held = sa.heldout_candidate_matrix(
        rep_result["representatives"],
        post["record_to_group"],
        all_records=reindexed,
    )
    edu = next((c for c in held["candidates"] if c["sector"] == "Education"), None)
    elapsed = time.perf_counter() - t0
    return {
        "view": name,
        "baseline_mode": baseline_mode,
        "record_count": len(view),
        "duplicate": {
            k: v
            for k, v in dup_stats.items()
        },
        "near_duplicate": {
            "word_0_70_pairs": near["word_0_70_pairs"],
            "char_0_80_pairs": near["char_0_80_pairs"],
            "intersection_pairs": near["intersection_pairs"],
            "union_pairs": near["union_pairs"],
            "records_with_text": near["records_with_text"],
            "method": near.get("method", "full_find_pairs_exact"),
            "incremental_changed_compact_count": near.get(
                "incremental_changed_compact_count"
            ),
        },

        "representatives": {
            "count": rep_result["stats"]["representative_record_count"],
            "removed_normalized": rep_result["stats"]["removed_as_normalized_duplicates"],
            "sector_conflict_groups_not_removed": rep_result["stats"][
                "sector_conflict_groups_not_removed"
            ],
            "label_conflict_groups_not_removed": rep_result["stats"][
                "label_conflict_groups_not_removed"
            ],
            "matches_expected_reference_counts": (
                rep_result["stats"]["matches_expected_reference_counts"]
                if baseline_mode
                else None
            ),
            "expected_count_check_applies": baseline_mode,
        },
        "groups": {
            "total_group_count": len(post["groups"]),
            "links_preserved": post["links_preserved_after_representative_selection"],
        },
        "education_candidate": edu,
        "heldout_ranking_top3": [
            {
                "sector": c["sector"],
                "held_out_minority_class_groups": c["held_out_minority_class_groups"],
                "held_out_total_groups": c["held_out_total_groups"],
                "basic_structural_suitability": c["basic_structural_suitability"],
                "ready_for_direct_use": c["ready_for_direct_use"],
                "cross_sector_shared_group_count": c["cross_sector_shared_group_count"],
                "held_out_total": c["held_out_total"],
                "remaining_total": c["remaining_total"],
            }
            for c in held["candidates"][:3]
        ],
        "elapsed_seconds": elapsed,
    }


def residue_report(root: Path) -> dict:
    raw = root / "data" / "raw"
    by_class = {}
    for name, label in (("legitimate.csv", "legitimate"), ("phishing.csv", "phishing")):
        import csv

        texts = []
        sectors = []
        with (raw / name).open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                texts.append(row["email_without_url"])
                sectors.append(row["sector"])
        agg = ip.aggregate_residue_counts(texts)
        # sector effects on core union only (counts)
        core_by_sector: Counter[str] = Counter()
        for text, sector in zip(texts, sectors):
            flags = ip.classify_residue_flags(text)
            if any(flags[c] for c in ip.CORE_URL_CATEGORIES):
                key = sector if sector in sa.ALLOWED_SECTORS else "<unknown_or_missing>"
                core_by_sector[key] += 1
        changed = sum(1 for t in texts if ip.apply_h4_safe(t) != t)
        emptied = sum(1 for t in texts if ip.apply_h4_safe(t).strip() == "")
        residual_after = ip.aggregate_residue_counts([ip.apply_h4_safe(t) for t in texts])
        by_class[label] = {
            "aggregate": {
                k: agg[k]
                for k in (
                    "record_count",
                    "pattern_occurrence_counts",
                    "unique_affected_record_counts",
                    "records_matching_multiple_categories",
                    "core_url_union_record_count",
                )
            },
            "core_url_by_allowlisted_sector": dict(core_by_sector),
            "h4_safe_changed_records": changed,
            "h4_safe_empty_records": emptied,
            "residual_core_url_union_after_h4_safe": residual_after[
                "core_url_union_record_count"
            ],
            "residual_unique_after_h4_safe": residual_after[
                "unique_affected_record_counts"
            ],
        }
    return by_class


def _near_edges_as_global(near: dict) -> set[tuple[int, int]]:
    compact_to_gid = near["compact_to_gid"]
    out: set[tuple[int, int]] = set()
    for i, j in near["union_edges"]:
        gi, gj = compact_to_gid[i], compact_to_gid[j]
        out.add((gi, gj) if gi < gj else (gj, gi))
    return out


def view_policy_edge_set(view: list[ViewRecord], near: dict) -> set[tuple[int, int]]:
    """Normalized + Word + Char edges on global record IDs for one view."""
    near_g = _near_edges_as_global(near)
    policy = _policy_records_from_view(view)
    norm = lp.normalized_duplicate_edge_set(policy)
    return near_g | norm


def combine_original_candidate_graphs(
    original: list[ViewRecord],
    candidate: list[ViewRecord],
    near_orig: dict,
    near_cand: dict,
) -> dict:
    """F026: union original and H4 edge sets by global ID; report set ops + held-out."""
    orig_edges = view_policy_edge_set(original, near_orig)
    cand_edges = view_policy_edge_set(candidate, near_cand)
    only_in_original = orig_edges - cand_edges
    only_in_candidate = cand_edges - orig_edges
    common_edges = orig_edges & cand_edges
    combined_edges = orig_edges | cand_edges

    # Graph over original records (global_idx contiguous 0..n-1 from loader).
    full_policy = []
    for r in original:
        text = r.exact_text if r.exact_text.strip() else " "
        norm = r.normalized_text if r.normalized_text.strip() else " "
        full_policy.append(
            lp.PolicyRecord(
                global_idx=r.global_idx,
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                exact_text=text,
                normalized_text=norm,
                metadata={},
                sector_raw=r.sector_raw,
            )
        )
    n = len(full_policy)
    # Remap global edge IDs into list positions (identity when contiguous).
    gid_to_pos = {r.global_idx: i for i, r in enumerate(full_policy)}
    local_edges: set[tuple[int, int]] = set()
    skipped = 0
    for i, j in combined_edges:
        if i not in gid_to_pos or j not in gid_to_pos:
            skipped += 1
            continue
        a, b = gid_to_pos[i], gid_to_pos[j]
        local_edges.add((a, b) if a < b else (b, a))

    # Reindex PolicyRecords to 0..n-1 for graph builders.
    reindexed = []
    for i, r in enumerate(full_policy):
        reindexed.append(
            lp.PolicyRecord(
                global_idx=i,
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                exact_text=r.exact_text,
                normalized_text=r.normalized_text,
                metadata=r.metadata,
                sector_raw=r.sector_raw,
            )
        )
    sim = {
        "union_edges": local_edges,
        "normalized_edges": set(),
        "word_edges": set(),
        "char_edges": set(),
        "word_runtime_seconds": 0.0,
        "char_runtime_seconds": 0.0,
    }
    full_graph = lp.build_full_policy_graph(reindexed, sim)
    rep_result = lp.select_normalized_representatives(reindexed)
    post = lp.map_representatives_to_groups(reindexed, rep_result, full_graph)
    group_stats = lp.summarize_groups(
        reindexed,
        full_graph["record_to_group"],
        full_graph["groups"],
        active_indices={r.global_idx for r in rep_result["representatives"]},
    )
    held = sa.heldout_candidate_matrix(
        rep_result["representatives"],
        post["record_to_group"],
        all_records=reindexed,
    )
    edu = next((c for c in held["candidates"] if c["sector"] == "Education"), None)
    ranking = [
        {
            "sector": c["sector"],
            "held_out_minority_class_groups": c["held_out_minority_class_groups"],
            "held_out_total_groups": c["held_out_total_groups"],
            "basic_structural_suitability": c["basic_structural_suitability"],
            "ready_for_direct_use": c["ready_for_direct_use"],
            "cross_sector_shared_group_count": c["cross_sector_shared_group_count"],
            "held_out_total": c["held_out_total"],
            "remaining_total": c["remaining_total"],
            "rank": idx + 1,
        }
        for idx, c in enumerate(held["candidates"])
    ]
    return {
        "only_in_original": len(only_in_original),
        "only_in_candidate": len(only_in_candidate),
        "common_edges": len(common_edges),
        "combined_edges": len(combined_edges),
        "original_edge_count": len(orig_edges),
        "candidate_edge_count": len(cand_edges),
        "edges_skipped_missing_gid": skipped,
        "identity_check": (
            len(combined_edges)
            == len(only_in_original) + len(only_in_candidate) + len(common_edges)
        ),
        "cross_class_multi_record_groups": group_stats["multi_class_group_count"],
        "cross_sector_multi_record_groups": group_stats["multi_sector_group_count"],
        "combined_representative_group_count": group_stats["total_group_count"],
        "combined_representative_count": rep_result["stats"]["representative_record_count"],
        "education_candidate": edu,
        "all_sector_ranking": ranking,
        "r5b_note": (
            "R5-B applicability is reported against the combined original∪H4 edge graph "
            "and the full allowlisted sector ranking. H4 remains a candidate pending "
            "approval; no automatic edge deletion or relabeling is applied."
        ),
    }


def compare_baseline(original_view: dict) -> dict:
    refs = {
        "ham_total": 18305,
        "exact_excess": 2,
        "normalized_excess": 3,
        "additional_excess": 1,
        "word_0_70": 32,
        "char_0_80": 42,
        "intersection": 28,
        "union": 46,
        "education_total": 3568,
        "remaining_total": 14734,
        "representatives": 18302,
    }
    edu = original_view.get("education_candidate") or {}
    obs = {
        "ham_total": original_view["record_count"],
        "exact_excess": original_view["duplicate"]["exact_excess"],
        "normalized_excess": original_view["duplicate"]["normalized_excess"],
        "additional_excess": original_view["duplicate"][
            "additional_excess_due_to_normalization"
        ],
        "word_0_70": original_view["near_duplicate"]["word_0_70_pairs"],
        "char_0_80": original_view["near_duplicate"]["char_0_80_pairs"],
        "intersection": original_view["near_duplicate"]["intersection_pairs"],
        "union": original_view["near_duplicate"]["union_pairs"],
        "education_total": edu.get("held_out_total"),
        "remaining_total": edu.get("remaining_total"),
        "representatives": original_view["representatives"]["count"],
    }
    deltas = {k: (obs[k], refs[k], obs[k] == refs[k]) for k in refs}
    return {"references": refs, "observed": obs, "match_flags": deltas}


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "results" / OUT_DIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    before = integrity_snapshot(root)
    if not all(v["match"] for v in before.values()):
        print("ERROR: integrity failed before", file=sys.stderr)
        return 1

    git_ev = ev.git_working_tree_status(root)
    ignore_legit = ev.git_path_ignored("data/raw/legitimate.csv", root)
    ignore_phish = ev.git_path_ignored("data/raw/phishing.csv", root)
    fps = ev.source_and_tests_fingerprints(root)
    sidecar = out_dir / "unittest_evidence.json"
    unit_tests = ev.load_unittest_sidecar(sidecar, expected_fingerprints=fps)

    r3 = run_r3(root)
    original, candidate, hygiene_meta = build_views(root)
    residues = residue_report(root)

    print("near-dup original (full)...", flush=True)
    near_orig = _near_dup_counts(original)
    print(
        "near-dup original done",
        near_orig["word_0_70_pairs"],
        near_orig["char_0_80_pairs"],
        flush=True,
    )
    print("analyze original...", flush=True)
    original_analysis = analyze_view(
        "original", original, baseline_mode=True, near=near_orig
    )
    print("near-dup candidate (incremental)...", flush=True)
    near_cand = _near_dup_incremental(original, candidate, near_orig)
    print(
        "near-dup candidate done",
        near_cand["word_0_70_pairs"],
        near_cand["char_0_80_pairs"],
        "changed",
        near_cand.get("incremental_changed_compact_count"),
        flush=True,
    )
    print("analyze candidate...", flush=True)
    candidate_analysis = analyze_view(
        "h4_safe_candidate", candidate, baseline_mode=False, near=near_cand
    )
    print("combine original∪H4 edge graphs...", flush=True)
    combined = combine_original_candidate_graphs(
        original, candidate, near_orig, near_cand
    )
    baseline_cmp = compare_baseline(original_analysis)

    after = integrity_snapshot(root)
    integrity_ok = before == after and all(v["match"] for v in after.values())
    unittest_real_pass = ev.accept_only_real_pass(unit_tests.get("result"))
    fingerprint_current_ok = (
        unit_tests.get("source_fingerprint") == fps["source_fingerprint"]
        and unit_tests.get("tests_fingerprint") == fps["tests_fingerprint"]
        and unit_tests.get("note") != "sidecar_fingerprint_mismatch_stale"
    )
    empty_count = hygiene_meta.get("empty_after_h4_safe_count")
    changed_count = hygiene_meta.get("changed_record_count")
    h4_empty_records_check_ok = (
        isinstance(empty_count, int)
        and isinstance(changed_count, int)
        and empty_count >= 0
        and changed_count >= 0
        and empty_count <= changed_count
    )
    no_missing_edges_ok = int(combined.get("edges_skipped_missing_gid") or 0) == 0
    group_identity_ok = bool(combined.get("identity_check")) and isinstance(
        combined.get("combined_representative_group_count"), int
    )
    r3_acceptance_ok = bool(r3.get("r3b_pass"))
    acceptance = {
        "integrity_ok": integrity_ok,
        "baseline_reference_match": all(
            v[2] for v in baseline_cmp["match_flags"].values()
        ),
        "raw_csv_both_ignored": bool(ignore_legit.get("ignored"))
        and bool(ignore_phish.get("ignored")),
        "unittest_real_pass": unittest_real_pass,
        "fingerprint_current_ok": fingerprint_current_ok,
        "r3_acceptance_ok": r3_acceptance_ok,
        "group_identity_ok": group_identity_ok,
        "no_missing_edges_ok": no_missing_edges_ok,
        "h4_empty_records_check_ok": h4_empty_records_check_ok,
        "combined_graph_identity_ok": bool(combined.get("identity_check")),
        "source_fingerprint": fps["source_fingerprint"],
        "tests_fingerprint": fps["tests_fingerprint"],
        "sidecar_fingerprint_matched": fingerprint_current_ok,
    }
    acceptance["all_required_checks_ok"] = all(
        [
            acceptance["integrity_ok"],
            acceptance["baseline_reference_match"],
            acceptance["raw_csv_both_ignored"],
            acceptance["unittest_real_pass"],
            acceptance["fingerprint_current_ok"],
            acceptance["r3_acceptance_ok"],
            acceptance["group_identity_ok"],
            acceptance["no_missing_edges_ok"],
            acceptance["h4_empty_records_check_ok"],
            acceptance["combined_graph_identity_ok"],
        ]
    )
    payload = {
        "stage": "A1-MASTER-2-FINAL",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "integrity_before": before,
        "integrity_after": after,
        "integrity_unchanged": before == after,
        "git_working_tree": git_ev,
        "git_raw_csv_ignored": {
            "legitimate.csv": ignore_legit,
            "phishing.csv": ignore_phish,
        },
        "fingerprints": fps,
        "unit_tests": unit_tests,
        "acceptance_checks": acceptance,
        "r3": r3,
        "h4_safe_hygiene_meta": hygiene_meta,
        "residue_by_class": residues,
        "original_corpus": original_analysis,
        "h4_safe_candidate_corpus": candidate_analysis,
        "combined_original_h4_graph": combined,
        "baseline_comparison_original_only": baseline_cmp,
        "notes": [
            "Historical results/data_audit artifacts were not overwritten.",
            "H4-SAFE is a candidate pending user approval; not D002 final.",
            "Baseline expected-count checks apply only to original view.",
            "Combined graph unions original and H4 normalized+Word+Char edges by global ID.",
            "No raw email bodies, URLs, or record IDs are published here.",
            "A1 final PASS is not declared by this script.",
            "R6 not started; no model training; no real split creation.",
        ],
    }
    # Strip non-JSON edge sets if any slipped in
    for view_key in ("original_corpus", "h4_safe_candidate_corpus"):
        payload[view_key]["near_duplicate"].pop("word_edges", None)
        payload[view_key]["near_duplicate"].pop("char_edges", None)
        payload[view_key]["near_duplicate"].pop("union_edges", None)

    out_path = out_dir / "a1_master2_corpus_summary.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {out_path}")
    edu_combined = (combined.get("education_candidate") or {}).get(
        "ready_for_direct_use"
    )
    print(
        "baseline_match",
        acceptance["baseline_reference_match"],
        "edu_ready_combined",
        edu_combined,
        "h4_changed",
        hygiene_meta["changed_record_count"],
        "combined_edges",
        combined["combined_edges"],
        "acceptance",
        acceptance["all_required_checks_ok"],
    )
    if not acceptance["all_required_checks_ok"]:
        print("ERROR: acceptance checks failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

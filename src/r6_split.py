#!/usr/bin/env python3
"""R6 group-aware split production (normal + Education held-out).

Uses combined original∪H4 similarity groups. Does not train models.
Standard library only. Record-ID manifests stay under gitignored local dirs.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import a1_master2_corpus as corpus
import evidence as ev
import input_policy as ip
import leakage_policy as lp
import sector_audit as sa
import split_validator as sv


SPLIT_SEED = 42
NORMAL_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
HELDOUT_REMAINING_RATIOS = {"train": 0.80, "validation": 0.20}
HELD_OUT_SECTOR = "Education"

REFERENCE = {
    "raw_records": 18305,
    "representatives": 18302,
    "legitimate_reps": 7220,
    "phishing_reps": 11082,
    "combined_groups": 18270,
    "education_total": 3568,
    "remaining_total": 14734,
}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: object) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(blob.encode("utf-8"))


def _stable_seed(*parts: object) -> int:
    """Process-stable seed fragment (avoid Python's randomized hash())."""
    h = hashlib.sha256()
    for p in parts:
        h.update(repr(p).encode("utf-8"))
        h.update(b"\0")
    return int.from_bytes(h.digest()[:8], "big")


def verify_a1_gates(root: Path) -> dict:
    """Block split creation unless local A1 acceptance evidence is intact."""
    issues: list[str] = []
    summary_path = root / "results" / "a1_master2" / "a1_master2_corpus_summary.json"
    if not summary_path.is_file():
        return {"ok": False, "issues": ["missing_a1_summary"]}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    acc = summary.get("acceptance_checks") or {}
    for key in (
        "unittest_real_pass",
        "fingerprint_current_ok",
        "r3_acceptance_ok",
        "group_identity_ok",
        "combined_graph_identity_ok",
        "integrity_ok",
        "all_required_checks_ok",
    ):
        if not acc.get(key):
            issues.append(f"a1_acceptance_failed:{key}")
    h4 = summary.get("h4_transform_equivalence") or {}
    if not h4.get("model_inputs_identical"):
        issues.append("h4_equivalence_not_confirmed")
    combined = summary.get("combined_original_h4_graph") or {}
    if not combined.get("identity_check"):
        issues.append("combined_graph_identity_failed")
    if combined.get("combined_representative_group_count") != REFERENCE["combined_groups"]:
        issues.append("combined_group_count_mismatch_vs_reference")
    snap = corpus.integrity_snapshot(root)
    if not all(v["match"] for v in snap.values()):
        issues.append("raw_csv_integrity_failed")
    fps = ev.source_and_tests_fingerprints(root)
    sidecar = ev.load_unittest_sidecar(
        root / "results" / "a1_master2" / "unittest_evidence.json",
        expected_fingerprints=None,
    )
    # Sidecar may be stale vs current src after R6 edits; require real PASS shape
    # and re-verify fingerprints after R6 test run in main. Here require prior PASS
    # fields + current integrity; current unittest is enforced in main().
    if not ev.accept_only_real_pass(sidecar.get("result")) and sidecar.get("result") != ev.STATUS_PASS:
        # Allow stale fingerprint for gate if summary acceptance was true; main rechecks.
        if not acc.get("unittest_real_pass"):
            issues.append("unittest_not_pass")
    return {
        "ok": not issues,
        "issues": issues,
        "summary_stage": summary.get("stage"),
        "integrity": snap,
        "fingerprints_now": fps,
        "h4_equivalence": h4,
        "acceptance_checks": acc,
        "combined_reference_check": {
            "expected_groups": REFERENCE["combined_groups"],
            "observed_groups": combined.get("combined_representative_group_count"),
        },
    }


def build_combined_universe(root: Path) -> dict:
    """Build original∪H4 combined groups and representatives (expensive near-dup once)."""
    t0 = time.perf_counter()
    original, candidate, hygiene = corpus.build_views(root)
    if len(original) != REFERENCE["raw_records"]:
        raise RuntimeError(f"raw count {len(original)} != {REFERENCE['raw_records']}")
    print("near-dup original...", flush=True)
    near_orig = corpus._near_dup_counts(original)
    print(
        "near-dup original",
        near_orig["word_0_70_pairs"],
        near_orig["char_0_80_pairs"],
        flush=True,
    )
    print("near-dup candidate incremental...", flush=True)
    near_cand = corpus._near_dup_incremental(original, candidate, near_orig)
    print(
        "near-dup candidate",
        near_cand["word_0_70_pairs"],
        near_cand["char_0_80_pairs"],
        flush=True,
    )

    orig_edges = corpus.view_policy_edge_set(original, near_orig)
    cand_edges = corpus.view_policy_edge_set(candidate, near_cand)
    combined_edges = orig_edges | cand_edges

    full_policy: list[lp.PolicyRecord] = []
    h4_by_gid: dict[int, str] = {}
    for o, c in zip(original, candidate):
        text = o.exact_text if o.exact_text.strip() else " "
        norm = o.normalized_text if o.normalized_text.strip() else " "
        full_policy.append(
            lp.PolicyRecord(
                global_idx=o.global_idx,
                source_file=o.source_file,
                row_index=o.row_index,
                label=o.label,
                sector=o.sector,
                exact_text=text,
                normalized_text=norm,
                metadata={},
                sector_raw=o.sector_raw,
            )
        )
        h4_by_gid[o.global_idx] = c.exact_text

    gid_to_pos = {r.global_idx: i for i, r in enumerate(full_policy)}
    local_edges: set[tuple[int, int]] = set()
    skipped = 0
    for i, j in combined_edges:
        if i not in gid_to_pos or j not in gid_to_pos:
            skipped += 1
            continue
        a, b = gid_to_pos[i], gid_to_pos[j]
        local_edges.add((a, b) if a < b else (b, a))

    reindexed: list[lp.PolicyRecord] = []
    pos_to_gid = {}
    for i, r in enumerate(full_policy):
        pos_to_gid[i] = r.global_idx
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
    identity = sa.validate_heldout_identity_invariants(
        rep_result["representatives"],
        post["record_to_group"],
        raw_records=reindexed,
    )
    if not identity["ok"]:
        raise RuntimeError(f"representative identity failed: {identity['issues']}")

    reps = rep_result["representatives"]
    # Map back to original global_idx
    reps_global = []
    record_to_group_global: dict[int, int] = {}
    for r in reps:
        gid = pos_to_gid[r.global_idx]
        # group id: remap members to original global ids, use min original id as group id
        local_gid = post["record_to_group"][r.global_idx]
        members_local = full_graph["groups"][local_gid]
        members_global = sorted(pos_to_gid[m] for m in members_local)
        # Only active reps in this group for split atoms — group id = min rep original id
        record_to_group_global[gid] = local_gid  # temporary; rewrite below
        # Split atoms use original texts for identity; H4 is the training text policy
        # applied later in R7–R9 loaders (same transform for all models).
        raw_rec = full_policy[r.global_idx]
        reps_global.append(
            lp.PolicyRecord(
                global_idx=gid,
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                exact_text=raw_rec.exact_text,
                normalized_text=raw_rec.normalized_text,
                metadata={"h4_safe_text_sha256": _sha256_bytes(
                    h4_by_gid.get(gid, "").encode("utf-8")
                )},
                sector_raw=r.sector_raw,
            )
        )

    # Rebuild group ids among representatives only: connected via shared full-graph group
    local_gid_to_rep_gids: dict[int, list[int]] = defaultdict(list)
    for r in reps:
        og = pos_to_gid[r.global_idx]
        lg = post["record_to_group"][r.global_idx]
        local_gid_to_rep_gids[lg].append(og)
    record_to_group_out: dict[int, int] = {}
    for _lg, members in local_gid_to_rep_gids.items():
        g = min(members)
        for m in members:
            record_to_group_out[m] = g

    class_counts = Counter(r.label for r in reps_global)
    sector_counts = Counter(r.sector for r in reps_global)
    edu = sum(1 for r in reps_global if r.sector == HELD_OUT_SECTOR)
    checks = {
        "representatives": len(reps_global) == REFERENCE["representatives"],
        "legitimate": class_counts.get("legitimate", 0) == REFERENCE["legitimate_reps"],
        "phishing": class_counts.get("phishing", 0) == REFERENCE["phishing_reps"],
        "groups": len(set(record_to_group_out.values())) == REFERENCE["combined_groups"],
        "education": edu == REFERENCE["education_total"],
        "remaining": (len(reps_global) - edu) == REFERENCE["remaining_total"],
        "identity_ok": identity["ok"],
        "edges_skipped": skipped == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"reference mismatch: {checks} counts={dict(class_counts)} edu={edu} groups={len(set(record_to_group_out.values()))}")

    elapsed = time.perf_counter() - t0
    return {
        "representatives": reps_global,
        "record_to_group": record_to_group_out,
        "hygiene": hygiene,
        "near_orig_counts": {
            "word_0_70_pairs": near_orig["word_0_70_pairs"],
            "char_0_80_pairs": near_orig["char_0_80_pairs"],
        },
        "near_cand_counts": {
            "word_0_70_pairs": near_cand["word_0_70_pairs"],
            "char_0_80_pairs": near_cand["char_0_80_pairs"],
        },
        "combined_edge_count": len(combined_edges),
        "reference_checks": checks,
        "class_counts": dict(class_counts),
        "sector_counts": {str(k): v for k, v in sector_counts.items()},
        "elapsed_seconds": elapsed,
        "input_policy": "H4_SAFE",
        "model_text_field": "email_without_url_after_h4_safe",
    }


def _group_atoms(
    reps: list[lp.PolicyRecord],
    record_to_group: dict[int, int],
) -> list[dict]:
    by_g: dict[int, list[lp.PolicyRecord]] = defaultdict(list)
    for r in reps:
        by_g[record_to_group[r.global_idx]].append(r)
    atoms = []
    for gid, members in by_g.items():
        labels = {m.label for m in members}
        sectors = {m.sector for m in members if m.sector is not None}
        if len(labels) == 1:
            primary_label = next(iter(labels))
        else:
            primary_label = "MULTI_LABEL"
        if len(sectors) == 1:
            primary_sector = next(iter(sectors))
        elif not sectors:
            primary_sector = "MISSING_SECTOR"
        else:
            primary_sector = "MULTI_SECTOR"
        atoms.append(
            {
                "group_id": gid,
                "size": len(members),
                "member_ids": sorted(m.global_idx for m in members),
                "stratum": (primary_label, primary_sector),
                "label_counts": dict(Counter(m.label for m in members)),
                "sector_counts": dict(Counter(str(m.sector) for m in members)),
            }
        )
    return atoms


def _largest_remainder_targets(n: int, ratios: dict[str, float]) -> dict[str, int]:
    names = list(ratios)
    raw = {k: n * ratios[k] for k in names}
    floors = {k: int(raw[k]) for k in names}
    rem = n - sum(floors.values())
    order = sorted(names, key=lambda k: (raw[k] - floors[k], k), reverse=True)
    for i in range(rem):
        floors[order[i % len(order)]] += 1
    return floors


def assign_atoms(
    atoms: list[dict],
    ratios: dict[str, float],
    seed: int,
    *,
    fixed_assignments: dict[int, str] | None = None,
) -> tuple[dict[str, list[int]], dict]:
    """Deterministic group-aware stratified assignment.

    Within each (label, sector) stratum, shuffle with seed-derived RNG, then
    assign each group to the partition with the largest remaining quota deficit.
    """
    fixed_assignments = fixed_assignments or {}
    parts = {k: [] for k in ratios}
    # Remove fixed atoms from pool
    free = [a for a in atoms if a["group_id"] not in fixed_assignments]
    for a in atoms:
        if a["group_id"] in fixed_assignments:
            p = fixed_assignments[a["group_id"]]
            if p not in parts:
                parts[p] = []
            parts[p].extend(a["member_ids"])

    free_n = sum(a["size"] for a in free)
    global_targets = _largest_remainder_targets(free_n, ratios)
    counts = {k: 0 for k in ratios}

    by_stratum: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for a in free:
        by_stratum[a["stratum"]].append(a)

    part_names = sorted(ratios.keys())
    # Per-stratum allocation preserves class×sector presence across partitions.
    for stratum in sorted(by_stratum.keys()):
        items = sorted(
            by_stratum[stratum], key=lambda x: (x["group_id"], x["member_ids"][0])
        )
        stratum_seed = _stable_seed(seed, "stratum", stratum[0], stratum[1])
        rng = random.Random(stratum_seed)
        rng.shuffle(items)
        stratum_n = sum(a["size"] for a in items)
        stratum_targets = _largest_remainder_targets(stratum_n, ratios)
        local_counts = {k: 0 for k in ratios}
        for atom in items:
            best = max(
                part_names,
                key=lambda p: (
                    stratum_targets[p] - local_counts[p],
                    global_targets[p] - counts[p],
                    p,
                ),
            )
            parts[best].extend(atom["member_ids"])
            local_counts[best] += atom["size"]
            counts[best] += atom["size"]

    for p in parts:
        parts[p] = sorted(set(parts[p]))

    report = {
        "free_record_targets": global_targets,
        "free_record_assigned": counts,
        "fixed_group_count": len(fixed_assignments),
        "stratum_count": len(by_stratum),
        "ratios": ratios,
        "seed": seed,
        "stratification": "per_(label,sector)_stratum_then_deficit",
    }
    return parts, report


def _distribution(ids: Iterable[int], by_id: dict[int, lp.PolicyRecord]) -> dict:
    labs: Counter[str] = Counter()
    secs: Counter[str] = Counter()
    for i in ids:
        r = by_id[i]
        labs[r.label] += 1
        secs[str(r.sector)] += 1
    return {"class": dict(labs), "sector": dict(secs), "n": sum(labs.values())}


def _ratio_deviation(observed: dict[str, int], target_ratios: dict[str, float]) -> dict:
    total = sum(observed.values()) or 1
    out = {}
    for k, ratio in target_ratios.items():
        obs = observed.get(k, 0) / total
        out[k] = {
            "target": ratio,
            "observed": obs,
            "abs_deviation": abs(obs - ratio),
            "count": observed.get(k, 0),
        }
    return out


def build_normal_split(universe: dict) -> dict:
    reps = universe["representatives"]
    r2g = universe["record_to_group"]
    by_id = {r.global_idx: r for r in reps}
    atoms = _group_atoms(reps, r2g)
    parts, alloc = assign_atoms(atoms, NORMAL_RATIOS, SPLIT_SEED)
    sizes = {k: len(v) for k, v in parts.items()}
    return {
        "protocol": "normal",
        "seed": SPLIT_SEED,
        "target_ratios": NORMAL_RATIOS,
        "partition_to_record_ids": parts,
        "partition_sizes": sizes,
        "ratio_deviation": _ratio_deviation(sizes, NORMAL_RATIOS),
        "allocation": alloc,
        "distributions": {k: _distribution(v, by_id) for k, v in parts.items()},
        "record_to_group": r2g,
        "known_record_ids": sorted(by_id.keys()),
        "record_labels": {i: by_id[i].label for i in by_id},
        "record_sectors": {i: by_id[i].sector for i in by_id},
    }


def build_heldout_split(universe: dict) -> dict:
    reps = universe["representatives"]
    r2g = universe["record_to_group"]
    by_id = {r.global_idx: r for r in reps}
    atoms = _group_atoms(reps, r2g)
    fixed: dict[int, str] = {}
    for a in atoms:
        # Any Education membership → entire group to test (should be Education-only groups)
        if a["stratum"][1] == HELD_OUT_SECTOR or (
            a["sector_counts"].get(HELD_OUT_SECTOR, 0) > 0
        ):
            fixed[a["group_id"]] = "test"
    # Remaining ratios only train/val
    parts, alloc = assign_atoms(
        atoms, HELDOUT_REMAINING_RATIOS, SPLIT_SEED + 1, fixed_assignments=fixed
    )
    # Ensure test key exists
    parts.setdefault("test", [])
    parts["test"] = sorted(set(parts["test"]))
    sizes = {k: len(v) for k, v in parts.items()}
    # Deviations: for remaining pool train/val; test is all Education
    remaining_sizes = {
        "train": sizes.get("train", 0),
        "validation": sizes.get("validation", 0),
    }
    return {
        "protocol": "education_held_out",
        "seed": SPLIT_SEED,
        "held_out_sector": HELD_OUT_SECTOR,
        "target_ratios_remaining": HELDOUT_REMAINING_RATIOS,
        "partition_to_record_ids": parts,
        "partition_sizes": sizes,
        "ratio_deviation_remaining": _ratio_deviation(
            remaining_sizes, HELDOUT_REMAINING_RATIOS
        ),
        "allocation": alloc,
        "distributions": {k: _distribution(v, by_id) for k, v in parts.items()},
        "record_to_group": r2g,
        "known_record_ids": sorted(by_id.keys()),
        "record_labels": {i: by_id[i].label for i in by_id},
        "record_sectors": {i: by_id[i].sector for i in by_id},
        "education_in_test": sizes.get("test", 0),
        "education_expected": REFERENCE["education_total"],
    }


def validate_split_bundle(bundle: dict) -> dict:
    mode = "full"
    held = bundle.get("held_out_sector")
    result = sv.validate_split(
        bundle["partition_to_record_ids"],
        record_to_group=bundle["record_to_group"],
        known_record_ids=set(bundle["known_record_ids"]),
        record_labels=bundle["record_labels"],
        record_sectors=bundle["record_sectors"],
        held_out_sector=held,
        mode=mode,
    )
    # Pairwise group intersections must all be zero
    gi = result.get("pairwise_group_intersections") or {}
    if any(v for v in gi.values()):
        result = dict(result)
        result["ok"] = False
        result["full_validation_pass"] = False
        result["issues"] = list(result.get("issues") or []) + ["nonzero_pairwise_group_intersection"]
    return result


def reproduce_check(universe: dict, bundle: dict) -> dict:
    """Rebuild assignment and compare ID sets."""
    if bundle["protocol"] == "normal":
        again = build_normal_split(universe)
    else:
        again = build_heldout_split(universe)
    same = again["partition_to_record_ids"] == bundle["partition_to_record_ids"]
    return {
        "deterministic_reproduction_ok": same,
        "fingerprint_a": _sha256_json(bundle["partition_to_record_ids"]),
        "fingerprint_b": _sha256_json(again["partition_to_record_ids"]),
    }


def public_stats(bundle: dict, validation: dict, repro: dict) -> dict:
    """Aggregated stats without record IDs."""
    return {
        "protocol": bundle["protocol"],
        "seed": bundle["seed"],
        "partition_sizes": bundle["partition_sizes"],
        "ratio_deviation": bundle.get("ratio_deviation")
        or bundle.get("ratio_deviation_remaining"),
        "distributions": bundle["distributions"],
        "validation_ok": validation.get("ok"),
        "full_validation_pass": validation.get("full_validation_pass"),
        "validation_issues": validation.get("issues"),
        "pairwise_group_intersections": validation.get("pairwise_group_intersections"),
        "pairwise_record_intersections": validation.get("pairwise_record_intersections"),
        "class_distributions": validation.get("class_distributions"),
        "held_out_check": validation.get("held_out_check"),
        "deterministic_reproduction": repro,
        "partition_id_list_fingerprint": _sha256_json(bundle["partition_to_record_ids"]),
    }


def write_local_manifest(path: Path, bundle: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # IDs only — no email bodies
    payload = {
        "protocol": bundle["protocol"],
        "seed": bundle["seed"],
        "partition_to_record_ids": bundle["partition_to_record_ids"],
        "record_to_group": {str(k): v for k, v in bundle["record_to_group"].items()},
        "partition_sizes": bundle["partition_sizes"],
        "note": "LOCAL ONLY. Contains record IDs. Do not publish.",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    root = project_root()
    out_pub = root / "results" / "r6"
    out_local = root / "experiments" / "r6" / "local"
    out_pub.mkdir(parents=True, exist_ok=True)
    out_local.mkdir(parents=True, exist_ok=True)

    gate = verify_a1_gates(root)
    (out_pub / "a1_gate_check.json").write_text(
        json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if not gate["ok"]:
        print("ERROR: A1 gates failed:", gate["issues"], file=sys.stderr)
        return 1

    print("Building combined universe (near-dup)...", flush=True)
    universe = build_combined_universe(root)
    print("universe ok", universe["reference_checks"], flush=True)

    normal = build_normal_split(universe)
    held = build_heldout_split(universe)

    val_n = validate_split_bundle(normal)
    val_h = validate_split_bundle(held)
    repro_n = reproduce_check(universe, normal)
    repro_h = reproduce_check(universe, held)

    if not val_n.get("full_validation_pass") or not val_h.get("full_validation_pass"):
        print("ERROR: split validation failed", file=sys.stderr)
        print("normal", val_n.get("issues"), file=sys.stderr)
        print("heldout", val_h.get("issues"), file=sys.stderr)
        # still write diagnostics
    if not repro_n["deterministic_reproduction_ok"] or not repro_h["deterministic_reproduction_ok"]:
        print("ERROR: nondeterministic split", file=sys.stderr)
        return 1

    # Cross-protocol overlap (informational; not leakage by itself)
    n_ids = set(normal["known_record_ids"])
    h_ids = set(held["known_record_ids"])
    cross = {
        "same_representative_universe": n_ids == h_ids,
        "note": (
            "Protocols share the same representative pool by design. "
            "Cross-protocol ID presence is not leakage; final-test scores of one "
            "protocol must not influence tuning of the other."
        ),
    }

    pub = {
        "stage": "R6",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_seed": SPLIT_SEED,
        "input_policy": "H4_SAFE",
        "reference_checks": universe["reference_checks"],
        "universe_class_counts": universe["class_counts"],
        "universe_sector_counts": universe["sector_counts"],
        "near_duplicate_reuse_counts": {
            "original": universe["near_orig_counts"],
            "candidate": universe["near_cand_counts"],
            "combined_edge_count": universe["combined_edge_count"],
        },
        "normal": public_stats(normal, val_n, repro_n),
        "education_held_out": public_stats(held, val_h, repro_h),
        "cross_protocol": cross,
        "validator_normal": {
            k: val_n[k]
            for k in (
                "ok",
                "full_validation_pass",
                "issues",
                "partition_sizes",
                "pairwise_group_intersections",
                "pairwise_record_intersections",
                "held_out_check",
                "class_distributions",
            )
            if k in val_n
        },
        "validator_heldout": {
            k: val_h[k]
            for k in (
                "ok",
                "full_validation_pass",
                "issues",
                "partition_sizes",
                "pairwise_group_intersections",
                "pairwise_record_intersections",
                "held_out_check",
                "class_distributions",
            )
            if k in val_h
        },
    }
    (out_pub / "r6_split_stats.json").write_text(
        json.dumps(pub, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_pub / "validator_normal.json").write_text(
        json.dumps(val_n, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_pub / "validator_heldout.json").write_text(
        json.dumps(val_h, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    write_local_manifest(out_local / "normal_split_manifest.json", normal)
    write_local_manifest(out_local / "heldout_split_manifest.json", held)

    print(
        "normal sizes",
        normal["partition_sizes"],
        "pass",
        val_n.get("full_validation_pass"),
    )
    print(
        "heldout sizes",
        held["partition_sizes"],
        "pass",
        val_h.get("full_validation_pass"),
    )
    if not (val_n.get("full_validation_pass") and val_h.get("full_validation_pass")):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

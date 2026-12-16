#!/usr/bin/env python3
"""H4-SAFE train/validation data loader with full split validation.

Training and selection loaders must not pass final-test partition texts to
models or vocabulary builders. Full split membership validation still uses
all known representative record IDs (including test partition IDs).

``build_independent_universe(materialize_h4=True)`` may materialize H4 strings
for every representative ID in memory when computing the global H4 input
fingerprint; set ``materialize_h4=False`` when only labels, sectors, and IDs
are needed without loading all transformed texts.

Known record IDs come from the independent representative universe, not from
the manifest's own ID set used as self-proof.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import final_test_guard as ftg
import input_policy as ip
import leakage_policy as lp
import split_validator as sv
import training_common as tc
import training_metrics as tm


REFERENCE = {
    "raw": 18305,
    "reps": 18302,
    "groups": 18270,
    "normal": {"train": 12813, "validation": 2746, "test": 2743},
    "heldout": {"train": 11785, "validation": 2949, "test": 3568},
    "normal_fp": "afb1572bacc07f1ab3549bc6c264baa2a23e7fdd55e1afbbb19dcce44df37249",
    "heldout_fp": "288b4d672a9dc8ebeda72f736d70954b351ecfacb7f782a96d045bce4a37af4e",
    "legitimate_csv_size": 8648748,
    "legitimate_csv_md5": "7f8ae5b70a8cdaaa06838d39bdd9c663",
    "phishing_csv_size": 13152335,
    "phishing_csv_md5": "422006159092ef69d129d1f3c9ec0032",
    "h4_digest": "4450ebad3d7fa4f466d5648f737d628eaf0e3724aa6acbc12e0a2d184b82fbf3",
}


@dataclass(frozen=True)
class TextExample:
    record_id: int
    text: str
    label_id: int
    label: str
    sector: str | None


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def verify_raw_csv_integrity(root: Path | None = None) -> dict:
    root = root or project_root()
    raw = root / "data" / "raw"
    results = {}
    ok = True
    for name, size_key, md5_key in (
        ("legitimate.csv", "legitimate_csv_size", "legitimate_csv_md5"),
        ("phishing.csv", "phishing_csv_size", "phishing_csv_md5"),
    ):
        path = raw / name
        size = path.stat().st_size
        md5 = lp.md5_hex(path)
        size_ok = size == REFERENCE[size_key]
        md5_ok = md5 == REFERENCE[md5_key]
        results[name] = {
            "size": size,
            "md5": md5,
            "expected_size": REFERENCE[size_key],
            "expected_md5": REFERENCE[md5_key],
            "size_match": size_ok,
            "md5_match": md5_ok,
        }
        ok = ok and size_ok and md5_ok
    if not ok:
        raise RuntimeError(f"raw_csv_integrity_failed:{results}")
    return {"ok": True, "files": results}


def materialize_h4_texts_for_ids(
    records_by_id: dict[int, lp.PolicyRecord],
    ids: Iterable[int],
) -> dict[int, str]:
    """Materialize H4-SAFE texts for explicit record IDs only."""
    out: dict[int, str] = {}
    for rid in ids:
        rec = records_by_id.get(rid)
        if rec is None:
            raise RuntimeError(f"unknown_record_id:{rid}")
        out[rid] = ip.apply_h4_safe(rec.exact_text)
    return out


def retain_only_ids_in_h4_cache(universe: dict, keep_ids: set[int]) -> None:
    """Drop H4 texts not in keep_ids from the shared universe cache (in-place)."""
    h4 = universe.get("h4_texts")
    if not isinstance(h4, dict):
        return
    universe["h4_texts"] = {k: v for k, v in h4.items() if k in keep_ids}


def build_independent_universe(
    root: Path | None = None,
    *,
    materialize_h4: bool = True,
) -> dict:
    """Representatives + labels/sectors; optional full H4 text materialization."""
    root = root or project_root()
    records = lp.load_policy_records(root)
    if len(records) != REFERENCE["raw"]:
        raise RuntimeError(f"raw_count_mismatch:{len(records)}")
    rep_result = lp.select_normalized_representatives(records)
    reps = rep_result["representatives"]
    if len(reps) != REFERENCE["reps"]:
        raise RuntimeError(f"rep_count_mismatch:{len(reps)}")

    by_id: dict[int, lp.PolicyRecord] = {r.global_idx: r for r in reps}
    labels: dict[int, str] = {r.global_idx: r.label for r in reps}
    sectors: dict[int, str | None] = {r.global_idx: r.sector for r in reps}

    h4_texts: dict[int, str] = {}
    h4_fp: str | None
    h4_fp_note: str | None = None
    if materialize_h4:
        h4_texts = materialize_h4_texts_for_ids(by_id, by_id.keys())
        h4_fp_payload = [[i, h4_texts[i]] for i in sorted(h4_texts)]
        h4_fp = _sha256_json(h4_fp_payload)
    else:
        h4_fp = None
        h4_fp_note = (
            "h4_model_input_fingerprint requires materialize_h4=True "
            "(full representative H4 texts in memory)."
        )

    class_counts = {"legitimate": 0, "phishing": 0}
    for lab in labels.values():
        class_counts[lab] = class_counts.get(lab, 0) + 1
    if class_counts.get("legitimate") != 7220 or class_counts.get("phishing") != 11082:
        raise RuntimeError(f"class_count_mismatch:{class_counts}")

    out: dict[str, Any] = {
        "known_record_ids": set(by_id.keys()),
        "labels": labels,
        "sectors": sectors,
        "h4_texts": h4_texts,
        "h4_model_input_fingerprint": h4_fp,
        "class_counts": class_counts,
        "representative_count": len(reps),
        "raw_count": len(records),
        "records_by_id": by_id,
    }
    if h4_fp_note is not None:
        out["h4_model_input_fingerprint_note"] = h4_fp_note
    return out


def load_manifest(protocol: str, root: Path | None = None) -> dict:
    root = root or project_root()
    name = (
        "normal_split_manifest.json"
        if protocol == "normal"
        else "heldout_split_manifest.json"
    )
    path = root / "experiments" / "r6" / "local" / name
    if not path.is_file():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest_full(
    protocol: str,
    *,
    root: Path | None = None,
    universe: dict | None = None,
) -> dict:
    """Full split validation against independent known IDs + labels/sectors."""
    root = root or project_root()
    universe = universe or build_independent_universe(root)
    manifest = load_manifest(protocol, root)
    parts = {
        k: [int(i) for i in v]
        for k, v in manifest["partition_to_record_ids"].items()
    }
    r2g = {int(k): int(v) for k, v in manifest["record_to_group"].items()}
    expected_fp = REFERENCE["normal_fp"] if protocol == "normal" else REFERENCE["heldout_fp"]
    part_fp = _sha256_json(parts)
    group_fp = _sha256_json({str(k): v for k, v in sorted(r2g.items())})

    held_out = "Education" if protocol in ("heldout", "education_held_out") else None
    validation = sv.validate_split(
        parts,
        record_to_group=r2g,
        known_record_ids=universe["known_record_ids"],
        record_labels=universe["labels"],
        record_sectors=universe["sectors"],
        held_out_sector=held_out,
        mode="full",
    )
    if not validation.get("full_validation_pass"):
        raise RuntimeError(
            f"full_validation_failed:{protocol}:{validation.get('issues')}"
        )
    if part_fp != expected_fp:
        raise RuntimeError(
            f"partition_fingerprint_mismatch:{protocol}:{part_fp}"
        )
    expected_sizes = REFERENCE["normal"] if protocol == "normal" else REFERENCE["heldout"]
    sizes = {k: len(v) for k, v in parts.items()}
    if sizes != expected_sizes:
        raise RuntimeError(f"size_mismatch:{protocol}:{sizes}")

    # Pairwise group disjointness already in validator; restate explicitly
    def groups_of(name: str) -> set[int]:
        return {r2g[i] for i in parts[name]}

    intersections = {
        "train__validation": len(groups_of("train") & groups_of("validation")),
        "train__test": len(groups_of("train") & groups_of("test")),
        "validation__test": len(groups_of("validation") & groups_of("test")),
    }
    if any(intersections.values()):
        raise RuntimeError(f"group_intersection_nonzero:{intersections}")

    return {
        "ok": True,
        "protocol": protocol,
        "partition_fingerprint": part_fp,
        "group_map_fingerprint": group_fp,
        "group_count": len(set(r2g.values())),
        "sizes": sizes,
        "pairwise_group_intersections": intersections,
        "validation": validation,
        "h4_model_input_fingerprint": universe["h4_model_input_fingerprint"],
        "seed": manifest.get("seed", tc.SPLIT_SEED),
    }


def load_partition_examples(
    protocol: str,
    partitions: list[str],
    *,
    root: Path | None = None,
    purpose: str = "model_training_or_selection",
    universe: dict | None = None,
    validated: dict | None = None,
    purge_unrequested_h4: bool = True,
) -> dict[str, list[TextExample]]:
    """Load H4 texts for requested partitions. Training path cannot include test."""
    root = root or project_root()
    ftg.assert_training_partitions_only(partitions, root=root, purpose=purpose)
    if "test" in partitions:
        raise ftg.FinalTestAccessError("test_partition_refused_by_loader")

    # Membership checks use all known_record_ids (incl. test); model inputs must not.
    universe = universe or build_independent_universe(root, materialize_h4=False)
    if validated is None:
        validated = validate_manifest_full(protocol, root=root, universe=universe)

    manifest = load_manifest(protocol, root)
    parts = {
        k: [int(i) for i in v]
        for k, v in manifest["partition_to_record_ids"].items()
    }
    requested_ids: set[int] = set()
    for part in partitions:
        requested_ids.update(int(i) for i in parts[part])

    h4_cache = universe.setdefault("h4_texts", {})
    missing = [rid for rid in requested_ids if rid not in h4_cache]
    if missing:
        records_by_id = universe.get("records_by_id")
        if not records_by_id:
            records = lp.load_policy_records(root)
            rep_result = lp.select_normalized_representatives(records)
            records_by_id = {r.global_idx: r for r in rep_result["representatives"]}
            universe["records_by_id"] = records_by_id
        materialized = materialize_h4_texts_for_ids(records_by_id, missing)
        h4_cache.update(materialized)

    out: dict[str, list[TextExample]] = {}
    for part in partitions:
        examples: list[TextExample] = []
        for rid in parts[part]:
            rid = int(rid)
            if rid not in h4_cache:
                raise RuntimeError(f"missing_h4_text:{rid}")
            lab = universe["labels"][rid]
            examples.append(
                TextExample(
                    record_id=rid,
                    text=h4_cache[rid],
                    label_id=tm.LABEL_TO_ID[lab],
                    label=lab,
                    sector=universe["sectors"][rid],
                )
            )
        labs = {e.label for e in examples}
        if labs != {"legitimate", "phishing"}:
            raise RuntimeError(f"partition_missing_class:{part}:{labs}")
        out[part] = examples

    if purge_unrequested_h4:
        retain_only_ids_in_h4_cache(universe, requested_ids)

    return out


def texts_and_labels(examples: list[TextExample]) -> tuple[list[str], list[int]]:
    return [e.text for e in examples], [e.label_id for e in examples]


def load_final_partition_examples(
    protocol: str,
    *,
    root: Path | None = None,
    purpose: str = "final_evaluation",
    universe: dict | None = None,
    validated: dict | None = None,
    purge_unrequested_h4: bool = True,
) -> dict[str, list[TextExample]]:
    """Guarded final-test-only loader. Requires Lock B unlock; never used by training."""
    root = root or project_root()
    ftg.assert_final_evaluation_access(["test"], root=root, purpose=purpose)
    # Training path must remain permanently restricted even when Lock B is valid.
    try:
        ftg.assert_training_partitions_only(["test"], root=root)
        raise ftg.FinalTestAccessError(
            "training_path_unexpectedly_allowed_test_during_final_load"
        )
    except ftg.FinalTestAccessError as exc:
        if "training_path_unexpectedly_allowed_test_during_final_load" in str(exc):
            raise
        # Expected: training path still refuses test.

    universe = universe or build_independent_universe(root, materialize_h4=False)
    if validated is None:
        validated = validate_manifest_full(protocol, root=root, universe=universe)

    manifest = load_manifest(protocol, root)
    parts = {
        k: [int(i) for i in v]
        for k, v in manifest["partition_to_record_ids"].items()
    }
    requested_ids: set[int] = set(int(i) for i in parts["test"])

    h4_cache = universe.setdefault("h4_texts", {})
    missing = [rid for rid in requested_ids if rid not in h4_cache]
    if missing:
        records_by_id = universe.get("records_by_id")
        if not records_by_id:
            records = lp.load_policy_records(root)
            rep_result = lp.select_normalized_representatives(records)
            records_by_id = {r.global_idx: r for r in rep_result["representatives"]}
            universe["records_by_id"] = records_by_id
        materialized = materialize_h4_texts_for_ids(records_by_id, missing)
        h4_cache.update(materialized)

    examples: list[TextExample] = []
    for rid in parts["test"]:
        rid = int(rid)
        if rid not in h4_cache:
            raise RuntimeError(f"missing_h4_text:{rid}")
        lab = universe["labels"][rid]
        examples.append(
            TextExample(
                record_id=rid,
                text=h4_cache[rid],
                label_id=tm.LABEL_TO_ID[lab],
                label=lab,
                sector=universe["sectors"][rid],
            )
        )
    labs = {e.label for e in examples}
    if labs != {"legitimate", "phishing"}:
        raise RuntimeError(f"partition_missing_class:test:{labs}")
    expected_n = REFERENCE[protocol]["test"]
    if len(examples) != expected_n:
        raise RuntimeError(f"final_test_size_mismatch:{protocol}:{len(examples)}!={expected_n}")

    if purge_unrequested_h4:
        retain_only_ids_in_h4_cache(universe, requested_ids)

    return {"test": examples}


def preflight_for_training(root: Path | None = None) -> dict:
    """Mandatory pre-training checks for both protocols."""
    root = root or project_root()
    lock_a = ftg.verify_lock_a_integrity(root)
    raw = verify_raw_csv_integrity(root)
    disk = tc.assert_disk_headroom(root=root, upcoming_write_bytes=0)
    universe = build_independent_universe(root)
    normal = validate_manifest_full("normal", root=root, universe=universe)
    heldout = validate_manifest_full("heldout", root=root, universe=universe)
    # Group count sanity (combined groups may be slightly less than reps)
    if normal["group_count"] != REFERENCE["groups"]:
        # Allow documenting but fail hard if far off
        if abs(normal["group_count"] - REFERENCE["groups"]) > 0:
            raise RuntimeError(
                f"group_count_mismatch:normal:{normal['group_count']}"
            )
    return {
        "ok": True,
        "lock_a": lock_a,
        "raw_csv": raw,
        "disk": disk,
        "universe": {
            "representative_count": universe["representative_count"],
            "raw_count": universe["raw_count"],
            "class_counts": universe["class_counts"],
            "h4_model_input_fingerprint": universe["h4_model_input_fingerprint"],
        },
        "normal": {
            k: normal[k]
            for k in (
                "partition_fingerprint",
                "group_map_fingerprint",
                "sizes",
                "pairwise_group_intersections",
                "ok",
            )
        },
        "heldout": {
            k: heldout[k]
            for k in (
                "partition_fingerprint",
                "group_map_fingerprint",
                "sizes",
                "pairwise_group_intersections",
                "ok",
            )
        },
        "_universe_cache": universe,
        "_validated": {"normal": normal, "heldout": heldout},
    }

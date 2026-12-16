#!/usr/bin/env python3
"""Build protocol-isolated Colab transfer packages for R9 BERTurk.

Exports ONLY H4-SAFE train/validation text+labels for one protocol at a time.
Never includes final-test texts, raw CSV, or the other protocol's package.

Cross-protocol note: a record may be train in one protocol and test in the other;
packages MUST remain separate and must not be mixed for model selection.

Heavy RAM use: do not run while local BERTurk training saturates memory.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import experiment_data as ed
import final_test_guard as ftg
import training_common as tc


LICENSE_NOTICE = """# OLTA-TR data use notice (CC BY 4.0)

Dataset: OLTA-TR v1 (Zenodo DOI 10.5281/zenodo.19472163)
License: Creative Commons Attribution 4.0 International
License URL: https://creativecommons.org/licenses/by/4.0/

This package contains a DERIVED subset only:
- H4-SAFE transformed email_without_url texts
- Binary labels (0=legitimate, 1=phishing)
- Train and validation partitions for ONE experiment protocol

This package does NOT contain:
- Raw CSV files
- Final-test partition texts for this protocol
- The other experiment protocol's transfer package

Attribution required under CC BY 4.0. Academic/educational use aligns with
the project's documented purpose. See docs/DATA_SOURCE.md in the project.

IMPORTANT SCIENTIFIC CAUTION:
Normal and Education held-out splits can overlap across protocols
(a train record in one protocol may be a test record in the other).
Do NOT claim that uploading this package means no corpus test record
ever left the local machine. It only means THIS protocol's test
partition texts are absent from THIS package.
"""


EXPECTED = {
    "normal": {
        "train": 12813,
        "validation": 2746,
        "test": 2743,
        "partition_fp": ed.REFERENCE["normal_fp"],
    },
    "heldout": {
        "train": 11785,
        "validation": 2949,
        "test": 3568,
        "partition_fp": ed.REFERENCE["heldout_fp"],
    },
}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _sha256_text_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _write_jsonl_gz(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            handle.write(line + "\n")
            h.update(line.encode("utf-8"))
            h.update(b"\n")
    return {"path": str(path.name), "sha256": h.hexdigest(), "n": len(rows)}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _staging_files(staging: Path) -> list[Path]:
    return sorted(p for p in staging.rglob("*") if p.is_file())


def finalize_verified_zip(staging: Path, zip_path: Path) -> dict:
    """Write ZIP via temp file; CRC/privacy/SHA checks only after close.

    Raises on any failure and leaves no final zip claimed as valid.
    """
    staging = staging.resolve()
    zip_path = zip_path.resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(zip_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    members: list[tuple[Path, str]] = []
    for path in _staging_files(staging):
        arcname = path.relative_to(staging).as_posix()
        members.append((path, arcname))

    # 1) Write + close completely before any CRC read.
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, arcname in members:
            zf.write(path, arcname=arcname)

    # 2) Re-open read-only for CRC, privacy, and content digests.
    try:
        with zipfile.ZipFile(tmp_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"zip_crc_failed:{bad}")

            names = zf.namelist()
            # ZipInfo for directories only (skip directory placeholders if any)
            file_names = [n for n in names if not n.endswith("/")]
            expected_arcs = {arc for _, arc in members}
            actual_arcs = set(file_names)
            if expected_arcs != actual_arcs:
                raise RuntimeError(
                    f"zip_member_set_mismatch missing={sorted(expected_arcs - actual_arcs)} "
                    f"extra={sorted(actual_arcs - expected_arcs)}"
                )

            forbidden = [
                n
                for n in file_names
                if n.lower().endswith(".csv")
                or "test.jsonl" in n.lower()
                or n.endswith(".pt")
                or ".venv" in n
            ]
            if forbidden:
                raise RuntimeError(f"privacy_scan_failed:{forbidden}")

            entry_matches: dict[str, str] = {}
            for path, arcname in members:
                staging_sha = _sha256_file(path)
                with zf.open(arcname, "r") as handle:
                    h = hashlib.sha256()
                    while True:
                        chunk = handle.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                    entry_sha = h.hexdigest()
                if entry_sha != staging_sha:
                    raise RuntimeError(
                        f"zip_entry_sha256_mismatch:{arcname}:"
                        f"staging={staging_sha}:zip={entry_sha}"
                    )
                entry_matches[arcname] = entry_sha
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    # 3) Atomic promote only after all checks passed.
    if zip_path.exists():
        zip_path.unlink()
    tmp_path.replace(zip_path)
    return {
        "zip_sha256": _sha256_file(zip_path),
        "zip_size_bytes": int(zip_path.stat().st_size),
        "entry_sha256_matches": entry_matches,
        "n_entries": len(entry_matches),
    }


def export_protocol_package(
    protocol: str,
    *,
    root: Path | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Create one protocol staging dir + zip. Test partition texts never written."""
    if protocol not in ("normal", "heldout"):
        raise ValueError(f"unknown_protocol:{protocol}")
    root = root or project_root()
    out_dir = out_dir or (root / "artifacts" / "R9_COLAB")
    out_dir.mkdir(parents=True, exist_ok=True)

    ftg.verify_lock_a_integrity(root)
    # Refuse if someone asks for test on training path
    ftg.assert_training_partitions_only(
        ["train", "validation"], root=root, purpose="model_training_or_selection"
    )

    exp = EXPECTED[protocol]
    universe = ed.build_independent_universe(root)
    validated = ed.validate_manifest_full(protocol, root=root, universe=universe)
    if validated["partition_fingerprint"] != exp["partition_fp"]:
        raise RuntimeError("partition_fingerprint_mismatch_vs_lock_a")

    # Load train/validation ONLY
    data = ed.load_partition_examples(
        protocol,
        ["train", "validation"],
        root=root,
        purpose="model_training_or_selection",
        universe=universe,
        validated=validated,
    )
    # Confirm sizes
    if len(data["train"]) != exp["train"] or len(data["validation"]) != exp["validation"]:
        raise RuntimeError(
            f"size_mismatch train={len(data['train'])} val={len(data['validation'])}"
        )

    # Build ID-order hashes without writing IDs into the package.
    manifest = ed.load_manifest(protocol, root)
    parts = {k: [int(i) for i in v] for k, v in manifest["partition_to_record_ids"].items()}
    id_hashes = {
        name: _sha256_json(parts[name]) for name in ("train", "validation", "test")
    }
    by_id_train = {e.record_id: e for e in data["train"]}
    by_id_val = {e.record_id: e for e in data["validation"]}
    # Ensure exported examples follow manifest order (no global IDs written).
    train_rows = []
    for ord_i, rid in enumerate(parts["train"]):
        ex = by_id_train[rid]
        train_rows.append({"ord": ord_i, "label": int(ex.label_id), "text": ex.text})
    val_rows = []
    for ord_i, rid in enumerate(parts["validation"]):
        ex = by_id_val[rid]
        val_rows.append({"ord": ord_i, "label": int(ex.label_id), "text": ex.text})

    # Safety: no test IDs appear in exported rows (by construction); assert counts
    assert len(train_rows) == exp["train"]
    assert len(val_rows) == exp["validation"]

    staging_name = f"R9_COLAB_{protocol.upper()}_staging"
    staging = out_dir / staging_name
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "data").mkdir(parents=True)
    (staging / "code").mkdir(parents=True)
    (staging / "config").mkdir(parents=True)

    train_meta = _write_jsonl_gz(staging / "data" / "train.jsonl.gz", train_rows)
    val_meta = _write_jsonl_gz(staging / "data" / "validation.jsonl.gz", val_rows)

    label_train = [str(r["label"]) for r in train_rows]
    label_val = [str(r["label"]) for r in val_rows]
    text_train_hash = _sha256_text_lines([r["text"] for r in train_rows])
    text_val_hash = _sha256_text_lines([r["text"] for r in val_rows])

    partition_manifest = {
        "protocol": protocol,
        "input_policy": "H4_SAFE",
        "split_seed": 42,
        "checkpoint": "dbmdz/bert-base-turkish-cased",
        "partitions_included": ["train", "validation"],
        "partitions_excluded": ["test"],
        "counts": {
            "train": exp["train"],
            "validation": exp["validation"],
            "test_excluded_expected": exp["test"],
        },
        "lock_a_partition_fingerprint_expected": exp["partition_fp"],
        "lock_a_partition_fingerprint_verified": validated["partition_fingerprint"],
        "group_map_fingerprint": validated["group_map_fingerprint"],
        "id_list_sha256_no_ids_exported": id_hashes,
        "train_labels_sha256": _sha256_text_lines(label_train),
        "validation_labels_sha256": _sha256_text_lines(label_val),
        "train_texts_sha256": text_train_hash,
        "validation_texts_sha256": text_val_hash,
        "files": {"train": train_meta, "validation": val_meta},
        "cross_protocol_warning": (
            "Normal and held-out splits may share records across protocols. "
            "This package is valid only for the named protocol. "
            "Do not mix with the other protocol package for training or selection. "
            "Absence of THIS protocol's test texts does not imply no corpus test "
            "record exists in the other protocol's train/validation."
        ),
        "final_test_access": "FORBIDDEN",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (staging / "data" / "partition_manifest.json").write_text(
        json.dumps(partition_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (staging / "LICENSE_NOTICE.md").write_text(LICENSE_NOTICE, encoding="utf-8")

    # Portable code copies (do not require full Windows project tree on Colab)
    code_files = [
        "r9_colab_runtime.py",
        "training_metrics.py",
    ]
    for name in code_files:
        src = root / "src" / name
        shutil.copy2(src, staging / "code" / name)

    lock_excerpt = {
        "lock_id": "R6_PROTOCOL_LOCK_A",
        "config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
        "perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
        "split_seed": 42,
        "protocol": protocol,
        "early_stopping_note": (
            "R6 patience=1 means stop after 1 non-improving validation epoch "
            "(Colab runtime uses epochs_no_improve >= patience)."
        ),
    }
    (staging / "config" / "lock_a_excerpt.json").write_text(
        json.dumps(lock_excerpt, indent=2) + "\n", encoding="utf-8"
    )
    (staging / "config" / "colab_train_defaults.json").write_text(
        json.dumps(
            {
                "max_seq_length": 128,
                "physical_batch_size": 8,
                "gradient_accumulation": 1,
                "effective_batch_size": 8,
                "learning_rate_candidates": [2e-5, 3e-5],
                "max_epochs": 3,
                "early_stopping_patience": 1,
                "early_stopping_compare": "epochs_no_improve >= patience",
                "pilot_order": ["fp32_bs8_acc1", "fp16_bs8_acc1", "fp32_bs4_acc2_fallback"],
                "gradient_checkpointing_default": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    zip_path = out_dir / f"R9_COLAB_{'NORMAL' if protocol == 'normal' else 'HELDOUT'}.zip"
    verified = finalize_verified_zip(staging, zip_path)
    return {
        "ok": True,
        "protocol": protocol,
        "zip_path": str(zip_path.relative_to(root)),
        "staging": str(staging.relative_to(root)),
        "partition_manifest": partition_manifest,
        "zip_sha256": verified["zip_sha256"],
        "zip_size_bytes": verified["zip_size_bytes"],
        "entry_sha256_matches": verified["entry_sha256_matches"],
        "crc_ok": True,
    }


def main() -> int:
    root = project_root()
    out = root / "artifacts" / "R9_COLAB"
    out.mkdir(parents=True, exist_ok=True)
    verified_results: dict[str, dict] = {}
    failures: dict[str, str] = {}
    for protocol in ("normal", "heldout"):
        print(f"Exporting {protocol} ...", flush=True)
        try:
            verified_results[protocol] = export_protocol_package(
                protocol, root=root, out_dir=out
            )
            print(
                f"OK {protocol} zip={verified_results[protocol]['zip_path']} "
                f"sha256={verified_results[protocol]['zip_sha256']}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            failures[protocol] = f"{type(exc).__name__}:{exc}"
            print(f"FAIL {protocol}: {failures[protocol]}", flush=True)

    # Manifest / summary only for packages that fully verified.
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verified_protocols": sorted(verified_results),
        "failed_protocols": failures,
        "results": {
            k: {
                "zip_path": v["zip_path"],
                "zip_sha256": v["zip_sha256"],
                "zip_size_bytes": v["zip_size_bytes"],
                "counts": v["partition_manifest"]["counts"],
                "crc_ok": v.get("crc_ok", True),
                "n_entry_sha256_matches": len(v.get("entry_sha256_matches") or {}),
            }
            for k, v in verified_results.items()
        },
    }
    if verified_results:
        (out / "export_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
    else:
        # Do not present an empty/failed run as a valid export manifest.
        fail_path = out / "export_summary_FAILED.json"
        fail_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"No verified packages; wrote {fail_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fail-closed import of Colab R9 validation results (selective ZIP extract).

Never opens Lock B / final-test data. Does not retrain models.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any, Iterable

import experiment_data as ed
import final_test_guard as ftg
import training_common as tc
import training_metrics as tm


EXPECTED_COUNTS = {
    "normal": {"train": 12813, "validation": 2746, "test": 2743},
    "heldout": {"train": 11785, "validation": 2949, "test": 3568},
}

REPORT_REL = "train/selection_report.json"
PILOT_REL = "pilot/t4_pilot_revision.json"
TRANSFER_MANIFEST_REL = "transfer_manifest.json"
REQUIRED_TRANSFER_FILES = (
    REPORT_REL,
    PILOT_REL,
)
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")

SOURCE_ARCHIVES = {
    "normal": {
        "filename": "R9_COLAB_RESULTS_normal.zip",
        "expected_size": 4405922703,
        "expected_sha256": "b0400bb83cc02fdf0d171c9ae243ab7f709aae3a576df67a023947d78b98c933",
    },
    "heldout": {
        "filename": "R9_COLAB_RESULTS_heldout_selected.zip",
        "expected_size": 1103227811,
        "expected_sha256": "de73eccc38a8f2d3cb3e8f8c4201c8fa7fffd95735a2d3fdd5d138eea2187c7e",
    },
}


class ImportErrorClosed(RuntimeError):
    """Fail-closed import rejection."""


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_stream(handle) -> str:
    h = hashlib.sha256()
    while True:
        chunk = handle.read(1024 * 1024)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def assert_disk_headroom(root: Path, upcoming: int) -> dict:
    return tc.assert_disk_headroom(root=root, upcoming_write_bytes=upcoming)


def verify_source_archive(
    zip_path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    compute_full_sha256: bool = True,
) -> dict:
    if not zip_path.is_file():
        raise ImportErrorClosed(f"archive_missing:{zip_path}")
    size = zip_path.stat().st_size
    if expected_size is not None and size != expected_size:
        raise ImportErrorClosed(f"archive_size_mismatch:{size}:{expected_size}")

    # Path traversal / duplicates / CRC on central directory listing
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ImportErrorClosed("duplicate_zip_entries")
        for name in names:
            if name.startswith("/") or name.startswith("\\") or ".." in Path(name).parts:
                raise ImportErrorClosed(f"path_traversal:{name}")
            # Windows absolute / drive-like
            if re.match(r"^[A-Za-z]:", name):
                raise ImportErrorClosed(f"path_traversal_drive:{name}")
        bad = zf.testzip()
        if bad is not None:
            raise ImportErrorClosed(f"zip_crc_failed:{bad}")

    sha = None
    if compute_full_sha256:
        sha = _sha256_file(zip_path)
        if expected_sha256 is not None and sha.lower() != expected_sha256.lower():
            raise ImportErrorClosed(
                f"archive_sha256_mismatch:{sha}:{expected_sha256}"
            )
    return {
        "path": str(zip_path),
        "size": size,
        "sha256": sha,
        "sha256_note": (
            "full_archive_sha256_computed_at_import"
            if sha
            else "sha256_skipped"
        ),
        "crc_ok": True,
        "duplicate_entries": 0,
        "path_traversal_ok": True,
    }


def _resolve_member(names: Iterable[str], wanted: str) -> str:
    """Exact zip member resolution only (no ambiguous suffix matching)."""
    wanted_n = wanted.replace("\\", "/").lstrip("./")
    if ".." in Path(wanted_n).parts or wanted_n.startswith("/") or re.match(r"^[A-Za-z]:", wanted_n):
        raise ImportErrorClosed(f"path_traversal_wanted:{wanted}")
    exact = [n for n in names if n.replace("\\", "/") == wanted_n]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ImportErrorClosed(f"duplicate_member:{wanted}")
    # Allow a single unambiguous trailing-path match only when unique
    suffix = [
        n
        for n in names
        if n.replace("\\", "/").endswith("/" + wanted_n)
    ]
    if len(suffix) == 1:
        return suffix[0]
    if len(suffix) > 1:
        raise ImportErrorClosed(f"ambiguous_member_suffix:{wanted}")
    raise ImportErrorClosed(f"member_missing:{wanted}")


def trial_id_from_hyperparameters(hp: dict) -> str:
    """Derive Colab trial directory id from selected hyperparameters."""
    if not isinstance(hp, dict):
        raise ImportErrorClosed("selected_hyperparameters_missing")
    try:
        lr = float(hp["learning_rate"])
        bs = int(hp["physical_batch_size"])
        acc = int(
            hp.get("gradient_accumulation_steps", hp.get("gradient_accumulation"))
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ImportErrorClosed(f"selected_hyperparameters_incomplete:{exc}") from exc
    if bs < 1 or acc < 1 or lr <= 0:
        raise ImportErrorClosed("selected_hyperparameters_out_of_range")
    # Match Colab naming: lr3e-05_bs8_acc1
    lr_txt = f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e+")
    # Prefer compact form used in reports (3e-05)
    if abs(lr - 3e-5) < 1e-15:
        lr_txt = "3e-05"
    elif abs(lr - 2e-5) < 1e-15:
        lr_txt = "2e-05"
    else:
        lr_txt = f"{lr:g}".replace("e-0", "e-")
        if "e" not in lr_txt and lr < 1:
            # fallback scientific
            lr_txt = f"{lr:.0e}".replace("e-0", "e-")
    return f"lr{lr_txt}_bs{bs}_acc{acc}"


def selected_checkpoint_relpath(report: dict) -> str:
    hp = report.get("selected_hyperparameters") or {}
    trial = trial_id_from_hyperparameters(hp)
    return f"train/trials/{trial}/best.pt"


def extract_member_streaming(
    zip_path: Path,
    member: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    if tmp.exists():
        tmp.unlink()
    with zipfile.ZipFile(zip_path, "r") as zf:
        info = zf.getinfo(member)
        if info.is_dir():
            raise ImportErrorClosed(f"member_is_directory:{member}")
        with zf.open(member, "r") as src, tmp.open("wb") as out:
            h = hashlib.sha256()
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
            digest = h.hexdigest()
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        tmp.unlink(missing_ok=True)
        raise ImportErrorClosed(
            f"extracted_sha256_mismatch:{member}:{digest}:{expected_sha256}"
        )
    if dest.exists():
        # Do not overwrite without verifying identical digest
        existing = _sha256_file(dest)
        if existing != digest:
            tmp.unlink(missing_ok=True)
            raise ImportErrorClosed(
                f"dest_exists_different_hash:{dest}:{existing}:{digest}"
            )
        tmp.unlink(missing_ok=True)
    else:
        tmp.replace(dest)
    return {"path": str(dest), "sha256": digest, "bytes": dest.stat().st_size}


def _require_report_fields(report: dict, protocol: str) -> None:
    if "final_test_used" not in report:
        raise ImportErrorClosed("missing_final_test_used")
    if report.get("final_test_used") is not False:
        raise ImportErrorClosed("final_test_used_not_false")
    if report.get("status") != "TRAINED":
        raise ImportErrorClosed(f"status_not_trained:{report.get('status')}")
    if report.get("scope") != "VALIDATION":
        raise ImportErrorClosed(f"scope_not_validation:{report.get('scope')}")
    if report.get("protocol") != protocol:
        raise ImportErrorClosed(f"protocol_mismatch:{report.get('protocol')}")
    if report.get("package_protocol") != protocol:
        raise ImportErrorClosed(
            f"package_protocol_mismatch:{report.get('package_protocol')}"
        )
    if not isinstance(report.get("selection"), dict) or "macro_f1" not in (
        report.get("selection") or {}
    ):
        raise ImportErrorClosed("selection_block_missing")
    if not isinstance(report.get("trials"), list) or not report.get("trials"):
        raise ImportErrorClosed("trials_missing")
    if not isinstance(report.get("selected_hyperparameters"), dict):
        raise ImportErrorClosed("selected_hyperparameters_missing")
    vm = report.get("validation_metrics")
    if not isinstance(vm, dict) or "macro_f1" not in vm or "confusion_matrix" not in vm:
        raise ImportErrorClosed("selection_report_missing_validation_metrics")
    if not isinstance(vm.get("per_class"), dict) or not vm.get("per_class"):
        raise ImportErrorClosed("per_class_missing")
    cm_block = vm.get("confusion_matrix")
    if isinstance(cm_block, dict):
        if cm_block.get("order") not in (None, ["legitimate", "phishing"], ("legitimate", "phishing")):
            if cm_block.get("order") is not None and list(cm_block.get("order")) != [
                "legitimate",
                "phishing",
            ]:
                raise ImportErrorClosed("confusion_matrix_order_invalid")
    if vm.get("positive_class") not in (None, "phishing"):
        raise ImportErrorClosed("positive_class_invalid")
    exp_n = EXPECTED_COUNTS[protocol]["validation"]
    if vm.get("n") != exp_n:
        raise ImportErrorClosed(f"validation_n_mismatch:{vm.get('n')}:{exp_n}")
    try:
        tm.assert_report_metrics_consistent(report, protocol=protocol)
    except ValueError as exc:
        raise ImportErrorClosed(str(exc)) from exc
    trial = trial_id_from_hyperparameters(report.get("selected_hyperparameters") or {})
    # Selected trial_id must exist and carry the selection macro_f1
    sel_macro = float((report.get("selection") or {})["macro_f1"])
    matched = False
    for t in report["trials"]:
        if not isinstance(t, dict):
            continue
        tid = str(t.get("trial_id") or "")
        if tid == trial or tid.endswith(trial) or trial in tid:
            if t.get("status") not in (None, "ok"):
                raise ImportErrorClosed(f"selected_trial_not_ok:{tid}")
            if abs(float(t.get("macro_f1")) - sel_macro) > 1e-12:
                raise ImportErrorClosed("selected_trial_macro_f1_mismatch")
            matched = True
            break
    if not matched:
        raise ImportErrorClosed(f"selected_trial_missing_from_trials:{trial}")


def _validate_transfer_manifest(
    tm: dict,
    *,
    protocol: str,
    package_man: dict,
    selected_ckpt_rel: str | None = None,
) -> None:
    """Validate all fingerprints present in a Colab transfer_manifest.json."""
    if not isinstance(tm, dict) or not tm:
        raise ImportErrorClosed("transfer_manifest_empty")
    if "protocol" not in tm:
        raise ImportErrorClosed("transfer_manifest_protocol_missing")
    if tm.get("protocol") != protocol:
        raise ImportErrorClosed(f"transfer_manifest_protocol_mismatch:{tm.get('protocol')}")
    if "scope" not in tm:
        raise ImportErrorClosed("transfer_manifest_scope_missing")
    if tm.get("scope") != "VALIDATION":
        raise ImportErrorClosed(f"transfer_manifest_scope_invalid:{tm.get('scope')}")
    if "final_test_used" not in tm:
        raise ImportErrorClosed("transfer_manifest_final_test_used_missing")
    if tm.get("final_test_used") is not False:
        raise ImportErrorClosed("transfer_manifest_final_test_used_not_false")
    # Fingerprint fields that must match package manifest / Lock A when present
    expected_fp = package_man.get("lock_a_partition_fingerprint_verified")
    candidates = []
    for key in (
        "lock_a_partition_fingerprint_verified",
        "lock_a_partition_fingerprint_expected",
        "partition_fingerprint",
        "normal_split_fingerprint",
        "heldout_split_fingerprint",
    ):
        if key in tm:
            candidates.append((key, tm[key]))
        nested = tm.get("fingerprints") or tm.get("split") or {}
        if isinstance(nested, dict) and key in nested:
            candidates.append((f"nested.{key}", nested[key]))
    mismatches = []
    for key, val in candidates:
        if expected_fp is not None and val is not None and val != expected_fp:
            # Protocol-specific keys may refer to the other protocol — only enforce matching names
            if "normal" in key and protocol != "normal":
                continue
            if "heldout" in key and protocol != "heldout":
                continue
            if key in (
                "lock_a_partition_fingerprint_verified",
                "lock_a_partition_fingerprint_expected",
                "partition_fingerprint",
            ) or key.startswith("nested.lock_a") or key == "nested.partition_fingerprint":
                mismatches.append(f"{key}:{val}")
    if mismatches:
        raise ImportErrorClosed(f"transfer_manifest_fp_mismatch:{mismatches}")
    # Counts when present
    counts = tm.get("counts") or (tm.get("package") or {}).get("counts") or {}
    if counts:
        exp = EXPECTED_COUNTS[protocol]
        if counts.get("train") not in (None, exp["train"]) or counts.get("validation") not in (
            None,
            exp["validation"],
        ):
            raise ImportErrorClosed(f"transfer_manifest_counts_mismatch:{counts}")
    files = tm.get("files")
    if not isinstance(files, dict) or not files:
        raise ImportErrorClosed("transfer_manifest_files_empty")
    for rel in REQUIRED_TRANSFER_FILES:
        if rel not in files:
            raise ImportErrorClosed(f"transfer_manifest_missing_required:{rel}")
    # Selected checkpoint must be present and match derived trial path when provided
    ckpt_keys = [
        k
        for k in files
        if str(k).replace("\\", "/").endswith("/best.pt")
        or str(k).replace("\\", "/") == "best.pt"
    ]
    if not ckpt_keys:
        raise ImportErrorClosed("transfer_manifest_missing_best_checkpoint")
    if selected_ckpt_rel is not None:
        sel_n = selected_ckpt_rel.replace("\\", "/")
        if sel_n not in {str(k).replace("\\", "/") for k in ckpt_keys} and sel_n not in {
            str(k).replace("\\", "/") for k in files
        }:
            raise ImportErrorClosed(
                f"transfer_manifest_selected_ckpt_key_missing:{sel_n}"
            )
    for rel, meta in files.items():
        if not isinstance(meta, dict):
            raise ImportErrorClosed(f"transfer_manifest_file_meta_invalid:{rel}")
        if not _HEX64.fullmatch(str(meta.get("sha256") or "")):
            raise ImportErrorClosed(f"transfer_manifest_file_sha_bad:{rel}")
        if not isinstance(meta.get("size_bytes"), int) or isinstance(
            meta.get("size_bytes"), bool
        ):
            raise ImportErrorClosed(f"transfer_manifest_file_size_missing:{rel}")
        if meta["size_bytes"] < 1:
            raise ImportErrorClosed(f"transfer_manifest_file_size_invalid:{rel}")


def verify_transfer_manifest_against_extracted(
    tm: dict,
    *,
    path_map: dict[str, Path],
    required_rels: Iterable[str] | None = None,
) -> dict:
    """Compare transfer_manifest file fingerprints to extracted local paths.

    Empty files dict is rejected. Required selection report, pilot, and best
    checkpoint entries must be present and verified.
    """
    files = tm.get("files")
    if not isinstance(files, dict) or not files:
        raise ImportErrorClosed("transfer_manifest_files_empty")
    req = list(required_rels) if required_rels is not None else list(REQUIRED_TRANSFER_FILES)
    # Ensure a best.pt key exists among files
    ckpt_keys = [
        k
        for k in files
        if str(k).replace("\\", "/").endswith("best.pt")
    ]
    if not ckpt_keys:
        raise ImportErrorClosed("transfer_manifest_missing_best_checkpoint")
    for rel in req:
        if rel not in files:
            raise ImportErrorClosed(f"transfer_manifest_missing_required:{rel}")
    checks: dict[str, Any] = {}
    for rel, meta in files.items():
        local = path_map.get(rel)
        if local is None or not local.is_file():
            raise ImportErrorClosed(f"transfer_manifest_local_missing:{rel}")
        if not _HEX64.fullmatch(str(meta.get("sha256") or "")):
            raise ImportErrorClosed(f"transfer_manifest_file_sha_bad:{rel}")
        if not isinstance(meta.get("size_bytes"), int) or isinstance(
            meta.get("size_bytes"), bool
        ):
            raise ImportErrorClosed(f"transfer_manifest_file_size_missing:{rel}")
        digest = _sha256_file(local)
        size = local.stat().st_size
        ok = digest.lower() == str(meta["sha256"]).lower() and size == meta["size_bytes"]
        checks[rel] = {
            "expected_sha256": meta.get("sha256"),
            "actual_sha256": digest,
            "sha256_match": digest.lower() == str(meta["sha256"]).lower(),
            "expected_size": meta.get("size_bytes"),
            "actual_size": size,
            "size_match": size == meta["size_bytes"],
            "ok": ok,
        }
        if not ok:
            raise ImportErrorClosed(f"transfer_manifest_extract_mismatch:{rel}")
    return {"all_match": True, "checks": checks}


def _require_package_manifest(man: dict, protocol: str) -> None:
    if man.get("protocol") != protocol:
        raise ImportErrorClosed("manifest_protocol_mismatch")
    if man.get("final_test_access") != "FORBIDDEN":
        raise ImportErrorClosed("manifest_final_test_not_forbidden")
    if "test" in (man.get("partitions_included") or []):
        raise ImportErrorClosed("manifest_includes_test")
    counts = man.get("counts") or {}
    exp = EXPECTED_COUNTS[protocol]
    if counts.get("train") != exp["train"] or counts.get("validation") != exp["validation"]:
        raise ImportErrorClosed(f"manifest_count_mismatch:{counts}")
    # Fingerprints vs Lock A
    expected_fp = (
        ed.REFERENCE["normal_fp"] if protocol == "normal" else ed.REFERENCE["heldout_fp"]
    )
    got = man.get("lock_a_partition_fingerprint_verified") or man.get(
        "lock_a_partition_fingerprint_expected"
    )
    if got != expected_fp:
        raise ImportErrorClosed(f"manifest_partition_fp_mismatch:{got}")


def assert_checkpoint_path_protocol_aligned(report: dict, *, protocol: str | None = None) -> str:
    """Validate checkpoint field against protocol + selected trial (shared ZIP/dir)."""
    proto = protocol or report.get("protocol")
    if report.get("protocol") and report.get("package_protocol"):
        if report["protocol"] != report["package_protocol"]:
            raise ImportErrorClosed("report_protocol_package_protocol_mismatch")
    if proto not in ("normal", "heldout"):
        raise ImportErrorClosed(f"checkpoint_protocol_invalid:{proto}")
    raw = str(report.get("checkpoint") or "").replace("\\", "/")
    if not raw:
        raise ImportErrorClosed("checkpoint_field_missing")
    if ".." in Path(raw).parts or raw.startswith("/") and "/../" in raw:
        raise ImportErrorClosed(f"checkpoint_path_traversal:{raw}")
    if ".." in raw.split("/"):
        raise ImportErrorClosed(f"checkpoint_path_traversal:{raw}")
    # Protocol marker in Colab Drive export path must match report protocol
    # e.g. .../R9_BERTurk_normal/... vs .../R9_BERTurk_heldout/...
    marker = f"R9_BERTurk_{proto}"
    other = "R9_BERTurk_heldout" if proto == "normal" else "R9_BERTurk_normal"
    if other in raw:
        raise ImportErrorClosed(
            f"checkpoint_path_protocol_mismatch:report_protocol={proto}:path={raw}"
        )
    if "R9_BERTurk_" in raw or "MyDrive" in raw:
        if marker not in raw:
            raise ImportErrorClosed(
                f"checkpoint_path_protocol_token_missing:expected={marker}:path={raw}"
            )
    trial = trial_id_from_hyperparameters(report.get("selected_hyperparameters") or {})
    if f"trials/{trial}/best.pt" not in raw:
        raise ImportErrorClosed(
            f"checkpoint_path_trial_mismatch:report={raw}:expected_trial={trial}"
        )
    if raw.endswith("resume.pt") or raw.endswith("/resume.pt"):
        raise ImportErrorClosed("refused_resume_pt")
    if not raw.endswith("best.pt"):
        raise ImportErrorClosed(f"checkpoint_not_best_pt:{raw}")
    return trial


def map_colab_checkpoint_path(report: dict, zip_names: list[str]) -> str:
    """Map report selected hyperparams + checkpoint field to an exact zip member."""
    trial = assert_checkpoint_path_protocol_aligned(
        report, protocol=report.get("protocol")
    )
    expected_rel = selected_checkpoint_relpath(report)
    member = _resolve_member(zip_names, expected_rel)
    member_n = member.replace("\\", "/")
    if not member_n.endswith(f"trials/{trial}/best.pt"):
        raise ImportErrorClosed(f"resolved_member_trial_mismatch:{member}")
    return member


def inspect_checkpoint_torch(path: Path) -> dict:
    """Inspect checkpoint with safe deserialization only (weights_only=True).

    Does not automatically fall back to weights_only=False.
    """
    import torch

    info: dict[str, Any] = {"path": str(path), "load_mode": None}
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
        info["load_mode"] = "weights_only=True"
    except Exception as exc:  # noqa: BLE001
        raise ImportErrorClosed(
            f"checkpoint_weights_only_load_failed:{type(exc).__name__}:{exc}"
        ) from exc
    if not isinstance(obj, dict):
        raise ImportErrorClosed("checkpoint_not_dict")
    info["keys"] = sorted(obj.keys())
    info["has_model_state"] = "model_state" in obj or "model" in obj or "state_dict" in obj
    info["has_optimizer_state"] = "optimizer_state" in obj or "optim" in obj
    info["has_scheduler_state"] = "scheduler_state" in obj
    info["epoch"] = obj.get("epoch")
    info["global_step"] = obj.get("global_step")
    info["best_macro"] = obj.get("best_macro")
    info["config"] = obj.get("config")
    # Do not keep heavy tensors in caller — return metadata only
    del obj
    return info


def _publish_file(src: Path, dest: Path) -> bool:
    """Publish staging file to destination; refuse different-hash overwrite.

    Returns True if a new file was created (needs rollback on later failure),
    False if destination already existed with identical hash.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if _sha256_file(dest) != _sha256_file(src):
            raise ImportErrorClosed(f"dest_exists_different_hash:{dest}")
        return False
    tmp = dest.with_suffix(dest.suffix + ".publishing")
    if tmp.exists():
        tmp.unlink()
    shutil.copy2(src, tmp)
    tmp.replace(dest)
    return True


def _preflight_publish_collisions(pairs: list[tuple[Path, Path]]) -> None:
    """Check all destination collisions before any publish."""
    for src, dest in pairs:
        if dest.exists() and _sha256_file(dest) != _sha256_file(src):
            raise ImportErrorClosed(f"dest_exists_different_hash:{dest}")


def _rollback_created(created: list[Path]) -> None:
    for path in reversed(created):
        try:
            if path.is_file():
                path.unlink()
        except OSError:
            pass


def import_from_results_zip(
    protocol: str,
    zip_path: Path,
    *,
    root: Path | None = None,
    package_manifest_path: Path | None = None,
    expected_archive_sha256: str | None = None,
    expected_archive_size: int | None = None,
    compute_full_archive_sha256: bool = True,
) -> dict:
    """Selective import from a Colab results ZIP (fail-closed, staging then publish)."""
    root = root or project_root()
    if protocol not in ("normal", "heldout"):
        raise ImportErrorClosed(f"bad_protocol:{protocol}")

    ftg.verify_lock_a_integrity(root)
    universe = ed.build_independent_universe(root, materialize_h4=False)
    validated = ed.validate_manifest_full(protocol, root=root, universe=universe)
    exp_fp = ed.REFERENCE["normal_fp"] if protocol == "normal" else ed.REFERENCE["heldout_fp"]
    if validated["partition_fingerprint"] != exp_fp:
        raise ImportErrorClosed("local_split_fp_mismatch")

    assert_disk_headroom(root, upcoming=900 * 1024 * 1024)

    arch = verify_source_archive(
        zip_path,
        expected_size=expected_archive_size,
        expected_sha256=expected_archive_sha256,
        compute_full_sha256=compute_full_archive_sha256,
    )

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()

    if package_manifest_path is None or not package_manifest_path.is_file():
        raise ImportErrorClosed("package_manifest_required")
    man = json.loads(package_manifest_path.read_text(encoding="utf-8"))
    _require_package_manifest(man, protocol)
    if man.get("lock_a_partition_fingerprint_verified") != validated["partition_fingerprint"]:
        raise ImportErrorClosed("manifest_vs_local_split_fp_mismatch")

    dest = root / "results" / "r7_r9" / "berturk" / f"colab_{protocol}"
    local_dir = root / "experiments" / "r7_r9" / "local" / "berturk" / f"colab_{protocol}"
    staging = root / "results" / "r7_r9" / "_import_staging" / f"colab_{protocol}_{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    stage_ckpt_dir = staging / "ckpt"
    stage_ckpt_dir.mkdir(parents=True, exist_ok=True)

    try:
        report_member = _resolve_member(names, REPORT_REL)
        report_path = staging / "selection_report.json"
        extract_member_streaming(zip_path, report_member, report_path)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        _require_report_fields(report, protocol)

        pilot_member = _resolve_member(names, PILOT_REL)
        pilot_path = staging / "t4_pilot_revision.json"
        extract_member_streaming(zip_path, pilot_member, pilot_path)

        transfer_manifest_path = None
        tm_payload = None
        try:
            tm_member = _resolve_member(names, TRANSFER_MANIFEST_REL)
            transfer_manifest_path = staging / "transfer_manifest.json"
            extract_member_streaming(zip_path, tm_member, transfer_manifest_path)
            tm_payload = json.loads(transfer_manifest_path.read_text(encoding="utf-8"))
        except ImportErrorClosed:
            if protocol == "heldout":
                raise
            transfer_manifest_path = None
            tm_payload = None
            # Normal historical archive may lack transfer_manifest; require
            # computed SHA equals authoritative expected SHA (not merely computed).
            expected_normal = SOURCE_ARCHIVES["normal"]["expected_sha256"]
            if not arch.get("sha256"):
                raise ImportErrorClosed(
                    "normal_archive_requires_full_sha_without_transfer_manifest"
                )
            if str(arch["sha256"]).lower() != expected_normal.lower():
                raise ImportErrorClosed(
                    "normal_archive_sha_not_authoritative:"
                    f"{arch['sha256']}:{expected_normal}"
                )
            if expected_archive_sha256 is None:
                raise ImportErrorClosed(
                    "normal_archive_expected_sha_argument_required"
                )

        ckpt_member = map_colab_checkpoint_path(report, names)
        if ckpt_member.replace("\\", "/").endswith("resume.pt"):
            raise ImportErrorClosed("refused_resume_pt")
        ckpt_stage = stage_ckpt_dir / "best_model.pt"
        assert_disk_headroom(root, upcoming=600 * 1024 * 1024)
        ckpt_info = extract_member_streaming(zip_path, ckpt_member, ckpt_stage)
        post_sha = ckpt_info["sha256"]

        meta = inspect_checkpoint_torch(ckpt_stage)
        if not meta.get("has_model_state"):
            raise ImportErrorClosed("checkpoint_missing_model_state")

        hp = report.get("selected_hyperparameters") or {}
        expected_rel = selected_checkpoint_relpath(report)
        if not ckpt_member.replace("\\", "/").endswith(
            expected_rel.split("train/")[-1]
        ) and expected_rel not in ckpt_member.replace("\\", "/"):
            trial = trial_id_from_hyperparameters(hp)
            if f"trials/{trial}/best.pt" not in ckpt_member.replace("\\", "/"):
                raise ImportErrorClosed("checkpoint_trial_not_selected")

        if tm_payload is not None:
            _validate_transfer_manifest(
                tm_payload,
                protocol=protocol,
                package_man=man,
                selected_ckpt_rel=expected_rel,
            )
            path_map = {
                REPORT_REL: report_path,
                PILOT_REL: pilot_path,
                expected_rel: ckpt_stage,
                ckpt_member.replace("\\", "/"): ckpt_stage,
            }
            for k in (tm_payload.get("files") or {}):
                kn = str(k).replace("\\", "/")
                if kn.endswith("best.pt"):
                    path_map[k] = ckpt_stage
            verify_transfer_manifest_against_extracted(tm_payload, path_map=path_map)

        provenance = {
            "checkpoint_sha256_post_transfer": post_sha,
            "checkpoint_sha256_provenance": (
                "computed_after_selective_extract; "
                "NOT present as training-time field in original Colab selection_report"
            ),
            "original_report_had_checkpoint_sha256": "checkpoint_sha256" in report
            or "checkpoint_sha256" in (report.get("selection") or {}),
            "source_archive": arch,
            "zip_member": ckpt_member,
            "report_checkpoint_field": report.get("checkpoint"),
            "derived_trial_id": trial_id_from_hyperparameters(hp),
        }
        if tm_payload is not None:
            provenance["transfer_manifest_hash_stage"] = tm_payload.get("hash_stage")
        elif protocol == "normal":
            provenance["normal_archive_provenance"] = (
                "full_archive_sha256_verified; transfer_manifest absent in historical zip"
            )

        # All checks passed — collision preflight, then transactional publish
        dest.mkdir(parents=True, exist_ok=True)
        local_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dest = local_dir / "best_model.pt"
        publish_pairs: list[tuple[Path, Path]] = [
            (report_path, dest / "selection_report.json"),
            (pilot_path, dest / "t4_pilot_revision.json"),
            (ckpt_stage, ckpt_dest),
        ]
        if transfer_manifest_path is not None:
            publish_pairs.insert(
                2, (transfer_manifest_path, dest / "transfer_manifest.json")
            )
        _preflight_publish_collisions(publish_pairs)
        created: list[Path] = []
        try:
            for src, dst in publish_pairs:
                if _publish_file(src, dst):
                    created.append(dst)
            sha_txt = dest / "checkpoint_sha256_post_transfer.txt"
            sha_txt.write_text(post_sha + "\n", encoding="utf-8")
            created.append(sha_txt)
            inspect_path = dest / "checkpoint_inspect.json"
            tc.atomic_write_json(inspect_path, meta)
            created.append(inspect_path)
            prov_path = dest / "checkpoint_provenance.json"
            tc.atomic_write_json(prov_path, provenance)
            created.append(prov_path)
            registry_path = dest / "model_registry_entry.json"
            tc.atomic_write_json(
                registry_path,
                {
                    "model_id": "berturk",
                    "protocol": protocol,
                    "source": "colab_t4",
                    "selection_report": str(
                        (dest / "selection_report.json").relative_to(root)
                    ),
                    "checkpoint": str(ckpt_dest.relative_to(root)),
                    "checkpoint_sha256_post_transfer": post_sha,
                    "status": "READY_FOR_VALIDATION_INFERENCE",
                    "final_test_used": False,
                },
            )
            created.append(registry_path)
            receipt = {
                "imported_at_utc": tc.utc_now(),
                "protocol": protocol,
                "status": report["status"],
                "scope": report["scope"],
                "final_test_used": report["final_test_used"],
                "validation_macro_f1": (report.get("selection") or {}).get("macro_f1"),
                "selected_hyperparameters": hp,
                "destination": str(dest.relative_to(root)),
                "checkpoint_path": str(ckpt_dest.relative_to(root)),
                "checkpoint_imported": True,
                "checkpoint_sha256_post_transfer": post_sha,
                "pilot_imported": True,
                "package_manifest_path": str(package_manifest_path),
                "transfer_manifest_imported": tm_payload is not None,
                "lock_a_ok": True,
                "local_split_fingerprint": validated["partition_fingerprint"],
                "lock_b": "NOT_CREATED",
                "final_test": "NOT_RUN",
                "source_archive": arch,
                "fail_closed": True,
                "atomic_staging": True,
            }
            # Receipt truly last — only after all other publishes succeed
            receipt_path = dest / "import_receipt.json"
            tc.atomic_write_json(receipt_path, receipt)
            created.append(receipt_path)
            return receipt
        except Exception:
            _rollback_created(created)
            raise
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def import_colab_protocol_results(
    protocol: str,
    colab_results_dir: Path,
    *,
    root: Path | None = None,
    expected_package_manifest: Path | None = None,
) -> dict:
    """Directory-based import (extracted tree). Fail-closed with staging."""
    root = root or project_root()
    ftg.verify_lock_a_integrity(root)
    if protocol not in ("normal", "heldout"):
        raise ImportErrorClosed(protocol)

    if expected_package_manifest is None or not Path(expected_package_manifest).is_file():
        raise ImportErrorClosed("package_manifest_required")

    base = Path(colab_results_dir)
    candidates = [
        base / "selection_report.json",
        base / "train" / "selection_report.json",
    ]
    report_path = next((p for p in candidates if p.is_file()), None)
    if report_path is None:
        raise ImportErrorClosed("selection_report_missing")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    _require_report_fields(report, protocol)
    man = json.loads(Path(expected_package_manifest).read_text(encoding="utf-8"))
    _require_package_manifest(man, protocol)

    pilot_src = base / "pilot" / "t4_pilot_revision.json"
    if not pilot_src.is_file():
        pilot_src = base / "t4_pilot_revision.json"
    if not pilot_src.is_file():
        raise ImportErrorClosed("pilot_revision_missing")

    expected_rel = selected_checkpoint_relpath(report)
    trial = trial_id_from_hyperparameters(report.get("selected_hyperparameters") or {})
    ckpt_candidates = [
        base / expected_rel,
        base / "train" / "trials" / trial / "best.pt",
    ]
    raw = str(report.get("checkpoint") or "").replace("\\", "/")
    if raw and ".." not in Path(raw).parts:
        if f"trials/{trial}/best.pt" not in raw:
            raise ImportErrorClosed(
                f"checkpoint_path_trial_mismatch:report={raw}:expected_trial={trial}"
            )
        if "/train/" in raw:
            tail = raw.split("/train/", 1)[1]
            ckpt_candidates.append(base / "train" / tail)
    ckpt = next((p for p in ckpt_candidates if p.is_file()), None)
    if ckpt is None or not ckpt.is_file():
        raise ImportErrorClosed("checkpoint_missing")
    if ckpt.name == "resume.pt":
        raise ImportErrorClosed("refused_resume_pt")

    assert_checkpoint_path_protocol_aligned(report, protocol=protocol)
    meta = inspect_checkpoint_torch(ckpt)
    if not meta.get("has_model_state"):
        raise ImportErrorClosed("checkpoint_missing_model_state")

    dest = root / "results" / "r7_r9" / "berturk" / f"colab_{protocol}"
    local_dir = root / "experiments" / "r7_r9" / "local" / "berturk" / f"colab_{protocol}"
    dest.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)

    dest_report = dest / "selection_report.json"
    dest_pilot = dest / "t4_pilot_revision.json"
    dest_ckpt = local_dir / "best_model.pt"
    pairs = [
        (report_path, dest_report),
        (pilot_src, dest_pilot),
        (ckpt, dest_ckpt),
    ]
    # All collision checks before any publish
    _preflight_publish_collisions(pairs)
    created: list[Path] = []
    try:
        for src, dst in pairs:
            if _publish_file(src, dst):
                created.append(dst)
        post_sha = _sha256_file(dest_ckpt)
        sha_txt = dest / "checkpoint_sha256_post_transfer.txt"
        sha_txt.write_text(post_sha + "\n", encoding="utf-8")
        created.append(sha_txt)
        inspect_path = dest / "checkpoint_inspect.json"
        tc.atomic_write_json(inspect_path, meta)
        created.append(inspect_path)
        prov_path = dest / "checkpoint_provenance.json"
        tc.atomic_write_json(
            prov_path,
            {
                "checkpoint_sha256_post_transfer": post_sha,
                "checkpoint_sha256_provenance": (
                    "computed_after_copy; NOT training-time Colab field unless present in report"
                ),
                "source_checkpoint": str(ckpt),
                "derived_trial_id": trial,
            },
        )
        created.append(prov_path)
        receipt = {
            "imported_at_utc": tc.utc_now(),
            "protocol": protocol,
            "status": report["status"],
            "scope": report["scope"],
            "final_test_used": False,
            "validation_macro_f1": (report.get("selection") or {}).get("macro_f1"),
            "checkpoint_imported": True,
            "checkpoint_sha256_post_transfer": post_sha,
            "destination": str(dest.relative_to(root)),
            "lock_b": "NOT_CREATED",
            "final_test": "NOT_RUN",
            "fail_closed": True,
            "atomic_staging": True,
        }
        # Receipt truly last
        receipt_path = dest / "import_receipt.json"
        tc.atomic_write_json(receipt_path, receipt)
        created.append(receipt_path)
        return receipt
    except Exception:
        _rollback_created(created)
        raise


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description="Import Colab R9 validation results (fail-closed)")
    p.add_argument("--protocol", choices=["normal", "heldout"], required=True)
    p.add_argument("--zip", type=Path, default=None, help="Colab results ZIP")
    p.add_argument("--from-dir", type=Path, default=None, help="Extracted results dir")
    p.add_argument("--package-manifest", type=Path, required=True)
    p.add_argument("--expected-sha256", type=str, default=None)
    p.add_argument("--expected-size", type=int, default=None)
    p.add_argument("--skip-full-archive-sha256", action="store_true")
    args = p.parse_args()
    if args.zip:
        out = import_from_results_zip(
            args.protocol,
            args.zip,
            package_manifest_path=args.package_manifest,
            expected_archive_sha256=args.expected_sha256,
            expected_archive_size=args.expected_size,
            compute_full_archive_sha256=not args.skip_full_archive_sha256,
        )
    elif args.from_dir:
        out = import_colab_protocol_results(
            args.protocol,
            args.from_dir,
            expected_package_manifest=args.package_manifest,
        )
    else:
        raise SystemExit("Provide --zip or --from-dir")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

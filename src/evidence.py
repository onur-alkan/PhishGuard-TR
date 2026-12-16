#!/usr/bin/env python3
"""Evidence helpers: never mark unverified checks as PASS."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path


STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NOT_RUN = "NOT_RUN"
STATUS_NOT_VERIFIED = "NOT_VERIFIED"

REQUIRED_SIDECAR_FIELDS = frozenset(
    {
        "result",
        "command",
        "python_version",
        "tests_run",
        "successes",
        "failures",
        "errors",
        "skipped",
        "exit_code",
        "source_fingerprint",
        "tests_fingerprint",
        "started_at_utc",
        "finished_at_utc",
    }
)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _fingerprint_tree(root: Path, patterns: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    files: list[Path] = []
    for pattern in patterns:
        files.extend(root.glob(pattern))
    for path in sorted({p.resolve() for p in files if p.is_file()}):
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def source_and_tests_fingerprints(root: Path | None = None) -> dict[str, str]:
    root = root or project_root()
    return {
        "source_fingerprint": _fingerprint_tree(root, ("src/*.py",)),
        "tests_fingerprint": _fingerprint_tree(root, ("tests/test_*.py",)),
    }


def git_working_tree_status(root: Path | None = None) -> dict:
    """Return real git status evidence or NOT_VERIFIED on failure."""
    root = root or project_root()
    measured_at = datetime.now(timezone.utc).isoformat()
    try:
        proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return {
            "status": STATUS_NOT_VERIFIED,
            "clean": None,
            "detail": f"git_unavailable: {type(exc).__name__}",
            "measured_at_utc": measured_at,
        }
    if proc.returncode != 0:
        return {
            "status": STATUS_NOT_VERIFIED,
            "clean": None,
            "detail": "git_status_nonzero_exit",
            "stderr": (proc.stderr or "")[:200],
            "measured_at_utc": measured_at,
        }
    dirty_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    clean = len(dirty_lines) == 0
    return {
        "status": STATUS_PASS if clean else STATUS_FAIL,
        "clean": clean,
        "changed_path_count": len(dirty_lines),
        "detail": "clean" if clean else "dirty",
        "measured_at_utc": measured_at,
    }


def git_path_ignored(path: str | Path, root: Path | None = None) -> dict:
    """Real git check-ignore evidence for a path."""
    root = root or project_root()
    path_s = str(path)
    try:
        proc = subprocess.run(
            ["git", "check-ignore", "-v", path_s],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return {
            "status": STATUS_NOT_VERIFIED,
            "ignored": None,
            "detail": f"git_unavailable: {type(exc).__name__}",
        }
    # exit 0 => ignored; 1 => not ignored
    if proc.returncode == 0:
        return {
            "status": STATUS_PASS,
            "ignored": True,
            "detail": (proc.stdout or "").strip()[:200],
        }
    if proc.returncode == 1:
        return {
            "status": STATUS_FAIL,
            "ignored": False,
            "detail": "not_ignored",
        }
    return {
        "status": STATUS_NOT_VERIFIED,
        "ignored": None,
        "detail": f"check_ignore_exit_{proc.returncode}",
    }


def _strict_nonneg_int(value: object, field: str) -> int:
    """Require a real non-negative int; reject bool/str/float coercion."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field}_not_int")
    if value < 0:
        raise ValueError(f"{field}_negative")
    return value


def load_unittest_sidecar(
    path: Path,
    *,
    expected_fingerprints: dict[str, str] | None = None,
) -> dict:
    """Load unittest evidence sidecar; never assume prior PASS."""
    if not path.is_file():
        return {
            "result": STATUS_NOT_RUN,
            "note": "unittest sidecar missing; tests were not verified by this script",
        }
    try:
        raw = path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except (OSError, ValueError) as exc:
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": f"sidecar_unreadable: {type(exc).__name__}",
        }
    if not isinstance(payload, dict):
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_not_object",
        }
    missing = sorted(REQUIRED_SIDECAR_FIELDS - set(payload))
    if missing:
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_missing_required_fields",
            "missing_fields": missing,
            "raw_result": payload.get("result"),
        }
    result = payload.get("result")
    if result not in {STATUS_PASS, STATUS_FAIL}:
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar result missing or not PASS/FAIL",
            "raw_result": result,
        }
    command = payload.get("command")
    if not isinstance(command, str) or not command.strip():
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_command_invalid",
        }
    started = payload.get("started_at_utc")
    finished = payload.get("finished_at_utc")
    if not isinstance(started, str) or not isinstance(finished, str):
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_timestamps_invalid",
        }
    if started > finished:
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_timestamp_order_invalid",
        }
    try:
        tests_run = _strict_nonneg_int(payload["tests_run"], "tests_run")
        successes = _strict_nonneg_int(payload["successes"], "successes")
        failures = _strict_nonneg_int(payload["failures"], "failures")
        errors = _strict_nonneg_int(payload["errors"], "errors")
        skipped = _strict_nonneg_int(payload["skipped"], "skipped")
        exit_code = _strict_nonneg_int(payload["exit_code"], "exit_code")
    except (TypeError, ValueError) as exc:
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": f"sidecar_counter_type_error:{exc}",
        }
    if successes + failures + errors + skipped != tests_run:
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_counter_inconsistent",
        }
    if result == STATUS_PASS and tests_run <= 0:
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "positive_tests_run_required",
        }
    if skipped > 0 and result == STATUS_PASS:
        # Skips are not successes for full corpus PASS claims.
        payload = dict(payload)
        payload["result"] = STATUS_NOT_VERIFIED
        payload["note"] = "skipped_tests_present_not_full_pass"
        return payload
    if result == STATUS_PASS and (failures or errors or exit_code != 0):
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_pass_conflicts_with_counters",
        }
    if result == STATUS_FAIL and exit_code == 0 and (failures or errors):
        return {
            "result": STATUS_NOT_VERIFIED,
            "note": "sidecar_fail_exit_code_inconsistent",
        }
    if expected_fingerprints is not None:
        for key in ("source_fingerprint", "tests_fingerprint"):
            if payload.get(key) != expected_fingerprints.get(key):
                return {
                    "result": STATUS_NOT_VERIFIED,
                    "note": "sidecar_fingerprint_mismatch_stale",
                    "expected": expected_fingerprints.get(key),
                    "observed": payload.get(key),
                    "field": key,
                }
    return payload


def accept_only_real_pass(result: str | None) -> bool:
    return result == STATUS_PASS


def run_unittest_discovery(
    root: Path | None = None,
    *,
    start: str = "tests",
) -> dict:
    """Actually run unittest discovery and return a complete evidence record."""
    root = root or project_root()
    command = f"python -m unittest discover -s {start} -v"
    fps = source_and_tests_fingerprints(root)
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    out_dir = root / "results" / "a1_master2"
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = unittest.TestLoader()
    suite = loader.discover(str(root / start))
    stream_path = out_dir / "_unittest_stream.txt"
    with stream_path.open("w", encoding="utf-8") as stream:
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        result = runner.run(suite)
    elapsed = time.perf_counter() - t0
    finished = datetime.now(timezone.utc).isoformat()
    tests_run = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)
    successes = tests_run - failures - errors - skipped
    exit_code = 0 if result.wasSuccessful() else 1
    # Full PASS requires zero skips for corpus-complete claim.
    status = STATUS_PASS if exit_code == 0 and skipped == 0 else STATUS_FAIL
    if exit_code == 0 and skipped > 0:
        status = STATUS_NOT_VERIFIED
    payload = {
        "result": status,
        "command": command,
        "python_version": sys.version,
        "platform": platform.platform(),
        "tests_run": tests_run,
        "successes": successes,
        "failures": failures,
        "errors": errors,
        "skipped": skipped,
        "exit_code": exit_code,
        "elapsed_seconds": elapsed,
        "started_at_utc": started,
        "finished_at_utc": finished,
        **fps,
        "note": (
            "Skip counts prevent full corpus PASS. "
            "Sidecar must match source/tests fingerprints."
        ),
    }
    out = root / "results" / "a1_master2" / "unittest_evidence.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload["evidence_path"] = str(out.as_posix())
    return payload

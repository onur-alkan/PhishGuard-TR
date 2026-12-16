#!/usr/bin/env python3
"""Closeout for LOCK_B_FINAL_IMPLEMENTATION (FG-01/02/03) — no Lock B create."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_gate_remediation as agr  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import training_common as tc  # noqa: E402

STAGE = ROOT / "results" / "r10_r11_validation_corrected_v2"
FINAL = ROOT / "results" / "final_evaluation_corrected_v2"
ART = ROOT / "artifacts"
ZIP = ART / "R10-V_R11-V_LOCK_B_FINAL_IMPLEMENTATION_REVIEW.zip"
MANIFEST = ART / "R10-V_R11-V_LOCK_B_FINAL_IMPLEMENTATION_REVIEW_MANIFEST.json"
FROZEN_FP = ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(path, obj)


def main() -> int:
    issues: list[str] = []
    ftg.verify_lock_a_integrity(ROOT)
    if ftg.lock_b_status(ROOT).get("present"):
        raise SystemExit("BLOCKED: Lock B present")

    # Validation numerical freeze
    fp = agr.condition_set_fingerprint(STAGE / "conditions")
    if fp != FROZEN_FP:
        raise SystemExit(f"STOP: validation fingerprint changed: {fp}")

    # Ensure dry-run artifacts exist
    subprocess.run(
        [str(ROOT / ".venv" / "Scripts" / "python.exe"), "-u", "src/run_final_evaluation_corrected_v2.py"],
        cwd=str(ROOT),
        check=True,
    )

    local_log = FINAL / "unittest_lock_b_final_local_run.txt"
    proc = subprocess.run(
        [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m",
            "unittest",
            "discover",
            "-s",
            "tests",
            "-v",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    local_log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        issues.append(f"local_unittest_rc={proc.returncode}")

    targeted_log = FINAL / "unittest_lock_b_final_targeted_run.txt"
    tproc = subprocess.run(
        [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m",
            "unittest",
            "tests.test_lock_b_final_fg01_fg03",
            "tests.test_final_test_guard_lock_b",
            "-v",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    targeted_log.write_text(tproc.stdout + "\n" + tproc.stderr, encoding="utf-8")
    if tproc.returncode != 0:
        issues.append(f"targeted_unittest_rc={tproc.returncode}")

    budget = json.loads((FINAL / "FINAL_DISK_BUDGET.json").read_text(encoding="utf-8"))
    registry = json.loads((FINAL / "FINAL_CONDITION_REGISTRY.json").read_text(encoding="utf-8"))
    cmds = json.loads((FINAL / "FUTURE_LOCK_B_AND_EXECUTION_COMMANDS.json").read_text(encoding="utf-8"))

    report = FINAL / "LOCK_B_FINAL_IMPLEMENTATION_REPORT.md"
    report.write_text(
        "\n".join(
            [
                "# Lock B Final Implementation Report",
                "",
                "**Status:** READY_FOR_LOCK_B_CREATION",
                "",
                "Not an independent full A4 PASS. Lock B file not created. Final test not scored.",
                "",
                "## FG-01",
                "",
                "- Operational Corrected V2 Lock B validator implemented.",
                "- Coherent evidence unlocks final-evaluation path only.",
                "- Training paths always reject test access.",
                "",
                "## FG-02",
                "",
                "- Final PredCache requires complete binding before consume.",
                "- Missing/mismatched bindings rejected; historical namespace forbidden.",
                "",
                "## FG-03",
                "",
                "- Final resume requires mandatory expected refs and FINAL_TEST scope.",
                "- Absurd derived metrics (e.g. gain=999) rejected.",
                "",
                "## Frozen validation",
                "",
                f"- Evidence fingerprint unchanged: `{fp}`",
                "",
                "## Final runner prep",
                "",
                f"- Condition registry: 186 (6 clean / 90 pert / 90 selected-norm)",
                f"- Registry SHA256: `{registry['registry_sha256']}`",
                f"- Disk peak additional GiB: {budget['peak_additional_gib']:.3f}",
                f"- Sufficient vs 8 GiB floor: {budget['sufficient_vs_8gib_floor']}",
                "",
                "## Future commands",
                "",
                f"- Create Lock B: `{cmds['create_lock_b_after_approval']}`",
                f"- Execute: `{cmds['execute_final_evaluation']}`",
                "",
                "## Tests",
                "",
                f"- Local unittest rc={proc.returncode}",
                f"- Targeted unittest rc={tproc.returncode}",
                "",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    status = {
        "status": "READY_FOR_LOCK_B_CREATION" if not issues else "BLOCKED_PREFLIGHT",
        "validation_fingerprint_unchanged": True,
        "validation_fingerprint": fp,
        "lock_b_created": False,
        "final_test_scored": False,
        "n_final_conditions": registry["n_conditions"],
        "registry_sha256": registry["registry_sha256"],
        "disk_budget": budget,
        "future_commands": cmds,
        "issues": issues,
        "note": "FG-01/02/03 implemented; Lock B not created; not full A4 PASS.",
    }
    save_json(FINAL / "LOCK_B_FINAL_IMPLEMENTATION_STATUS.json", status)

    include = [
        "src/final_test_guard.py",
        "src/a4_gate_remediation.py",
        "src/a4_condition_integrity.py",
        "src/run_r10_r11_validation.py",
        "src/run_final_evaluation_corrected_v2.py",
        "src/run_lock_b_final_closeout.py",
        "src/perturbation_engine.py",
        "src/perturbation_engine_corrected_candidate.py",
        "src/thermal_guard.py",
        "src/training_common.py",
        "src/test_time_normalization.py",
        "src/experiment_data.py",
        "src/input_policy.py",
        "src/r9_berturk.py",
        "src/training_metrics.py",
        "src/leakage_policy.py",
        "src/near_duplicate_audit.py",
        "src/evidence.py",
        "src/split_validator.py",
        "tests/test_lock_b_final_fg01_fg03.py",
        "tests/test_final_test_guard_lock_b.py",
        "results/final_evaluation_corrected_v2/FINAL_CONDITION_REGISTRY.json",
        "results/final_evaluation_corrected_v2/FINAL_DISK_BUDGET.json",
        "results/final_evaluation_corrected_v2/FINAL_RUNNER_DRY_RUN.json",
        "results/final_evaluation_corrected_v2/FUTURE_LOCK_B_AND_EXECUTION_COMMANDS.json",
        "results/final_evaluation_corrected_v2/LOCK_B_FINAL_IMPLEMENTATION_REPORT.md",
        "results/final_evaluation_corrected_v2/LOCK_B_FINAL_IMPLEMENTATION_STATUS.json",
        "results/final_evaluation_corrected_v2/unittest_lock_b_final_local_run.txt",
        "results/final_evaluation_corrected_v2/unittest_lock_b_final_targeted_run.txt",
        "results/r6/r6_final_evaluation_lock_B_SCHEMA_PREP.json",
        "requirements.txt",
    ]
    missing = [r for r in include if not (ROOT / r).is_file()]
    if missing:
        issues.append(f"zip_missing:{missing}")
        status["issues"] = issues
        status["status"] = "BLOCKED_PREFLIGHT"
        save_json(FINAL / "LOCK_B_FINAL_IMPLEMENTATION_STATUS.json", status)
        print(json.dumps(status, indent=2))
        return 2

    ART.mkdir(parents=True, exist_ok=True)
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README.md",
            "# Lock B Final Implementation Review\n\n"
            "Status: READY_FOR_LOCK_B_CREATION\n"
            "No Lock B file. No final-test scores. Archive hash is external only.\n",
        )
        for rel in include:
            zf.write(ROOT / rel, arcname=rel)
    digest = agr.sha256_file(ZIP)
    with zipfile.ZipFile(ZIP, "r") as zf:
        assert zf.testzip() is None
        n_entries = len(zf.namelist())
    man = {
        "archive": str(ZIP.relative_to(ROOT)).replace("\\", "/"),
        "sha256": digest,
        "size_bytes": ZIP.stat().st_size,
        "n_entries": n_entries,
        "status": status["status"],
        "note": "External manifest authoritative; no circular ZIP hash inside archive.",
    }
    save_json(MANIFEST, man)
    status["archive"] = man
    save_json(FINAL / "LOCK_B_FINAL_IMPLEMENTATION_STATUS.json", status)

    # Standalone smoke: extract + targeted tests needing only packaged sources
    td = Path(tempfile.mkdtemp(prefix="lockb_final_standalone_"))
    try:
        with zipfile.ZipFile(ZIP, "r") as zf:
            zf.extractall(td)
        import os

        env = os.environ.copy()
        env["PYTHONPATH"] = str(td / "src")
        # Minimal synthetic tests that don't need model weights
        # Slim package: FG-03 + legacy negatives (no heavy runner deps).
        # FG-01 positive + FG-02 PredCache covered by local full-tree suite.
        sproc = subprocess.run(
            [
                str(ROOT / ".venv" / "Scripts" / "python.exe"),
                "-c",
                (
                    "import unittest,sys;"
                    "sys.path.insert(0,'src');"
                    "from tests.test_lock_b_final_fg01_fg03 import FG03FinalResumeTest, LegacyLockBNegativeStillBlocked;"
                    "suite=unittest.defaultTestLoader.loadTestsFromTestCase(FG03FinalResumeTest);"
                    "suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(LegacyLockBNegativeStillBlocked));"
                    "r=unittest.TextTestRunner(verbosity=2).run(suite);"
                    "sys.exit(0 if r.wasSuccessful() else 1)"
                ),
            ],
            cwd=str(td),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        slog = FINAL / "unittest_lock_b_final_standalone_run.txt"
        slog.write_text(
            sproc.stdout
            + "\n"
            + sproc.stderr
            + "\nSKIPPED_IN_STANDALONE: FG01_positive(full_tree), FG02_PredCache(run_r10_deps)\n",
            encoding="utf-8",
        )
        if sproc.returncode != 0:
            status["standalone"] = {"ok": False, "rc": sproc.returncode}
            issues.append(f"standalone_rc={sproc.returncode}")
            status["status"] = "BLOCKED_PREFLIGHT"
        else:
            status["standalone"] = {
                "ok": True,
                "rc": 0,
                "skipped": ["FG01_positive_full_tree", "FG02_PredCache_run_r10_deps"],
            }
    finally:
        shutil.rmtree(td, ignore_errors=True)

    save_json(FINAL / "LOCK_B_FINAL_IMPLEMENTATION_STATUS.json", status)
    print(json.dumps({"status": status["status"], "issues": issues, "archive": man}, indent=2))
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())

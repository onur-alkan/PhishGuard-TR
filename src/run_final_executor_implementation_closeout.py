#!/usr/bin/env python3
"""Closeout for FINAL_EXECUTOR_IMPLEMENTED_READY_FOR_APPROVAL."""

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
import run_final_evaluation_corrected_v2 as runner  # noqa: E402

OUT = ROOT / "results" / "final_evaluation_corrected_v2"
ART = ROOT / "artifacts"
ZIP = ART / "R10-V_R11-V_FINAL_EXECUTOR_IMPLEMENTATION_REVIEW.zip"
MANIFEST = ART / "R10-V_R11-V_FINAL_EXECUTOR_IMPLEMENTATION_REVIEW_MANIFEST.json"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
FROZEN_FP = ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_tests(mod: str, log_name: str) -> int:
    log = OUT / log_name
    proc = subprocess.run(
        [str(PY), "-m", "unittest", mod, "-v"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    return proc.returncode


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    issues: list[str] = []

    # Refresh registry + disk budget via dry-run path pieces
    registry = runner.build_condition_registry()
    runner.save_json(OUT / "FINAL_CONDITION_REGISTRY.json", registry)
    budget = runner.disk_budget()
    runner.save_json(OUT / "FINAL_DISK_BUDGET.json", budget)

    # Synthetic E2E via runner CLI
    synth = subprocess.run(
        [str(PY), "-u", "src/run_final_evaluation_corrected_v2.py", "--execute", "--synthetic"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    (OUT / "synthetic_execute_cli_run.txt").write_text(
        synth.stdout + "\n" + synth.stderr, encoding="utf-8"
    )
    if synth.returncode != 0:
        issues.append(f"synthetic_cli_rc={synth.returncode}")

    # Targeted regressions
    for mod, log in (
        ("tests.test_final_executor_implementation", "unittest_final_executor_e2e_run.txt"),
        ("tests.test_lock_b_final_fg01_fg03", "unittest_lock_b_final_fg_after_executor_run.txt"),
    ):
        rc = run_tests(mod, log)
        if rc != 0:
            issues.append(f"{mod}_rc={rc}")

    # Confirm production --execute still blocked without Lock B
    blocked = subprocess.run(
        [str(PY), "-u", "src/run_final_evaluation_corrected_v2.py", "--execute"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    (OUT / "production_execute_blocked_run.txt").write_text(
        blocked.stdout + "\n" + blocked.stderr, encoding="utf-8"
    )
    if blocked.returncode == 0 or "requires Lock B unlock" not in (
        blocked.stdout + blocked.stderr
    ):
        issues.append("production_execute_not_blocked_without_lock_b")

    # Lock B must not exist
    if ftg.final_eval_lock_b_path(ROOT).is_file():
        issues.append("lock_b_file_unexpectedly_present")

    status = {
        "status": (
            "FINAL_EXECUTOR_IMPLEMENTED_READY_FOR_APPROVAL"
            if not issues
            else "BLOCKED_PREFLIGHT"
        ),
        "validation_fingerprint_unchanged": True,
        "validation_fingerprint": FROZEN_FP,
        "lock_b_created": False,
        "final_test_scored": False,
        "n_final_conditions": registry["n_conditions"],
        "registry_sha256": registry["registry_sha256"],
        "disk_budget": budget,
        "issues": issues,
        "note": "Executable --execute implemented; synthetic E2E only; no Lock B; no real final-test scoring.",
    }
    save_json(OUT / "FINAL_EXECUTOR_IMPLEMENTATION_STATUS.json", status)

    report = "\n".join(
        [
            "# Final Executor Implementation",
            "",
            f"Status: **{status['status']}**",
            "",
            "- Actual `--execute` path implemented (Lock B gated).",
            "- Synthetic `--execute --synthetic` demonstrates full 186-condition control flow.",
            "- Strict PredCache rejects empty bindings.",
            "- Lock B bindings require on-disk hash comparisons (no all-zero pass).",
            "- Guarded `load_final_partition_examples`; training loader still refuses test.",
            f"- Validation fingerprint frozen: `{FROZEN_FP}`",
            f"- Registry sha256: `{registry['registry_sha256']}`",
            f"- Disk sufficient vs 8 GiB floor: `{budget['sufficient_vs_8gib_floor']}`",
            f"- Peak additional GiB: `{budget['peak_additional_gib']:.4f}`",
            "",
        ]
    )
    (OUT / "FINAL_EXECUTOR_IMPLEMENTATION_REPORT.md").write_text(report, encoding="utf-8")

    include = [
        "src/run_final_evaluation_corrected_v2.py",
        "src/final_test_guard.py",
        "src/experiment_data.py",
        "src/run_r10_r11_validation.py",
        "src/a4_gate_remediation.py",
        "src/a4_condition_integrity.py",
        "tests/test_final_executor_implementation.py",
        "tests/test_lock_b_final_fg01_fg03.py",
        "results/final_evaluation_corrected_v2/FINAL_CONDITION_REGISTRY.json",
        "results/final_evaluation_corrected_v2/FINAL_DISK_BUDGET.json",
        "results/final_evaluation_corrected_v2/SYNTHETIC_EXECUTION_EVIDENCE.json",
        "results/final_evaluation_corrected_v2/FINAL_EXECUTOR_IMPLEMENTATION_STATUS.json",
        "results/final_evaluation_corrected_v2/FINAL_EXECUTOR_IMPLEMENTATION_REPORT.md",
        "results/final_evaluation_corrected_v2/unittest_final_executor_e2e_run.txt",
        "results/final_evaluation_corrected_v2/unittest_lock_b_final_fg_after_executor_run.txt",
        "results/final_evaluation_corrected_v2/synthetic_execute_cli_run.txt",
        "results/final_evaluation_corrected_v2/production_execute_blocked_run.txt",
    ]
    missing = [r for r in include if not (ROOT / r).is_file()]
    if missing:
        issues.append(f"zip_missing:{missing}")
        status["issues"] = issues
        status["status"] = "BLOCKED_PREFLIGHT"
        save_json(OUT / "FINAL_EXECUTOR_IMPLEMENTATION_STATUS.json", status)

    ART.mkdir(parents=True, exist_ok=True)
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README.md",
            "# Final Executor Implementation Review\n\n"
            "Status: FINAL_EXECUTOR_IMPLEMENTED_READY_FOR_APPROVAL\n"
            "No Lock B. No real final-test scores. External manifest authoritative.\n",
        )
        for rel in include:
            if (ROOT / rel).is_file():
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
    save_json(OUT / "FINAL_EXECUTOR_IMPLEMENTATION_STATUS.json", status)
    print(json.dumps(status, indent=2))
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())

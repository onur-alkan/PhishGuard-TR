#!/usr/bin/env python3
"""Evidence helper tests."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import evidence as ev  # noqa: E402


def _complete(**overrides):
    base = {
        "result": "PASS",
        "command": "python -m unittest discover -s tests -v",
        "python_version": "3.14",
        "tests_run": 10,
        "successes": 10,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "exit_code": 0,
        "source_fingerprint": "abc",
        "tests_fingerprint": "def",
        "started_at_utc": "t0",
        "finished_at_utc": "t1",
    }
    base.update(overrides)
    return base


class EvidenceTest(unittest.TestCase):
    def test_missing_sidecar_is_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = ev.load_unittest_sidecar(Path(td) / "missing.json")
        self.assertEqual(out["result"], ev.STATUS_NOT_RUN)

    def test_assumed_pass_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "u.json"
            path.write_text(
                json.dumps({"result": "ASSUMED_PASSED_BY_PRIOR_RUN"}),
                encoding="utf-8",
            )
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)
        self.assertFalse(ev.accept_only_real_pass(out["result"]))

    def test_real_pass_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "u.json"
            path.write_text(json.dumps(_complete()), encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertTrue(ev.accept_only_real_pass(out["result"]))

    def test_stale_fingerprint_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "u.json"
            path.write_text(json.dumps(_complete()), encoding="utf-8")
            out = ev.load_unittest_sidecar(
                path,
                expected_fingerprints={
                    "source_fingerprint": "other",
                    "tests_fingerprint": "def",
                },
            )
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)

    def test_git_status_returns_structured(self) -> None:
        out = ev.git_working_tree_status(ROOT)
        self.assertIn(out["status"], {ev.STATUS_PASS, ev.STATUS_FAIL, ev.STATUS_NOT_VERIFIED})
        self.assertIn("clean", out)
        self.assertIn("measured_at_utc", out)

    def test_git_check_ignore_raw(self) -> None:
        out = ev.git_path_ignored("data/raw/legitimate.csv", ROOT)
        self.assertIn(out["status"], {ev.STATUS_PASS, ev.STATUS_FAIL, ev.STATUS_NOT_VERIFIED})


if __name__ == "__main__":
    unittest.main()

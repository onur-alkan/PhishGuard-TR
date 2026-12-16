#!/usr/bin/env python3
"""Final-test access guard tests (no real training)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import final_test_guard as ftg  # noqa: E402


class FinalTestGuardTest(unittest.TestCase):
    def test_train_validation_allowed(self) -> None:
        out = ftg.assert_training_partitions_only(["train", "validation"], root=ROOT)
        self.assertTrue(out["ok"])

    def test_test_blocked_without_lock_b(self) -> None:
        with self.assertRaises(ftg.FinalTestAccessError):
            ftg.assert_training_partitions_only(["test"], root=ROOT)

    def test_lock_b_absent(self) -> None:
        st = ftg.lock_b_status(ROOT)
        self.assertFalse(st["unlocked_for_final_test"])


if __name__ == "__main__":
    unittest.main()

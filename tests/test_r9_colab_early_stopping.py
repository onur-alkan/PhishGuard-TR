#!/usr/bin/env python3
"""Documented early-stopping semantics for R9 Colab vs local historical code."""

from __future__ import annotations

import unittest


def should_stop_r6_patience(epochs_no_improve: int, patience: int = 1) -> bool:
    """R6 patience=1: stop after one non-improving validation epoch."""
    return epochs_no_improve >= patience


def should_stop_local_historical(epochs_no_improve: int, patience: int = 1) -> bool:
    """Historical local r9_berturk.py used strict greater-than."""
    return epochs_no_improve > patience


class EarlyStoppingSemanticsTest(unittest.TestCase):
    def test_patience_one_r6_stops_after_first_non_improve(self) -> None:
        self.assertFalse(should_stop_r6_patience(0, 1))
        self.assertTrue(should_stop_r6_patience(1, 1))

    def test_local_historical_requires_two(self) -> None:
        self.assertFalse(should_stop_local_historical(1, 1))
        self.assertTrue(should_stop_local_historical(2, 1))

    def test_colab_runtime_documents_r6_rule(self) -> None:
        from pathlib import Path
        import sys

        root = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(root / "src"))
        import r9_colab_runtime as rt

        text = Path(rt.__file__).read_text(encoding="utf-8")
        self.assertIn("epochs_no_improve >= trial_cfg.early_stopping_patience", text)


if __name__ == "__main__":
    unittest.main()

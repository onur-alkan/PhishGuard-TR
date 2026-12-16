#!/usr/bin/env python3
"""Regression: load_classic returns (pipe, path, sha256), not (pipe, sha, _)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import run_r10_r11_validation as base  # noqa: E402
import training_common as tc  # noqa: E402


class ModelFingerprintUnpackTest(unittest.TestCase):
    def test_load_classic_return_order_and_a3_match(self) -> None:
        auth = json.loads(
            (ROOT / "results/r7_r9/a3_artifact_fingerprints.json").read_text(
                encoding="utf-8"
            )
        )
        for model_id in ("word_tfidf_logreg", "char_tfidf_linearsvc"):
            for protocol in ("normal", "heldout"):
                pipe, path, sha = base.load_classic(model_id, protocol)
                self.assertTrue(path.is_file(), msg=str(path))
                self.assertIsInstance(sha, str)
                self.assertEqual(len(sha), 64)
                self.assertEqual(sha, tc.sha256_file(path))
                expected = auth[f"{model_id}_{protocol}"]["sha256"]
                self.assertEqual(sha, expected)
                # Demonstrate the historical bug would fail type/equality checks.
                wrong_pipe, wrong_as_sha, _rest = (pipe, path, sha)
                self.assertNotIsInstance(wrong_as_sha, str)
                del pipe

    def test_berturk_artifact_paths_match_a3(self) -> None:
        auth = json.loads(
            (ROOT / "results/r7_r9/a3_artifact_fingerprints.json").read_text(
                encoding="utf-8"
            )
        )
        for protocol in ("normal", "heldout"):
            path = base.berturk_paths(protocol)
            self.assertTrue(path.is_file(), msg=str(path))
            sha = tc.sha256_file(path)
            self.assertEqual(sha, auth[f"berturk_{protocol}"]["sha256"])


if __name__ == "__main__":
    unittest.main()

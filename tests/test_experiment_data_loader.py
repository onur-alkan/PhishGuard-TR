#!/usr/bin/env python3
"""Real split loader + final-test refusal tests (requires local raw CSV + manifests)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import experiment_data as ed  # noqa: E402
import final_test_guard as ftg  # noqa: E402


def _raw_present() -> bool:
    raw = ROOT / "data" / "raw"
    return (raw / "legitimate.csv").is_file() and (raw / "phishing.csv").is_file()


def _manifests_present() -> bool:
    local = ROOT / "experiments" / "r6" / "local"
    return (local / "normal_split_manifest.json").is_file() and (
        local / "heldout_split_manifest.json"
    ).is_file()


@unittest.skipUnless(_raw_present() and _manifests_present(), "raw CSV or manifests missing")
class ExperimentDataLoaderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = ed.verify_raw_csv_integrity(ROOT)
        cls.universe = ed.build_independent_universe(ROOT)
        cls.normal = ed.validate_manifest_full(
            "normal", root=ROOT, universe=cls.universe
        )
        cls.heldout = ed.validate_manifest_full(
            "heldout", root=ROOT, universe=cls.universe
        )

    def test_raw_md5(self) -> None:
        self.assertTrue(self.raw["ok"])
        self.assertEqual(
            self.raw["files"]["legitimate.csv"]["md5"],
            ed.REFERENCE["legitimate_csv_md5"],
        )
        self.assertEqual(
            self.raw["files"]["phishing.csv"]["md5"],
            ed.REFERENCE["phishing_csv_md5"],
        )

    def test_full_validation_both_protocols(self) -> None:
        self.assertTrue(self.normal["ok"])
        self.assertTrue(self.heldout["ok"])
        self.assertEqual(self.normal["partition_fingerprint"], ed.REFERENCE["normal_fp"])
        self.assertEqual(self.heldout["partition_fingerprint"], ed.REFERENCE["heldout_fp"])
        self.assertTrue(
            all(v == 0 for v in self.normal["pairwise_group_intersections"].values())
        )
        self.assertTrue(
            all(v == 0 for v in self.heldout["pairwise_group_intersections"].values())
        )

    def test_known_ids_not_manifest_self(self) -> None:
        # Universe reps must equal reference; independent of a single partition list
        self.assertEqual(len(self.universe["known_record_ids"]), ed.REFERENCE["reps"])

    def test_load_train_val_refuses_test(self) -> None:
        with self.assertRaises(ftg.FinalTestAccessError):
            ed.load_partition_examples(
                "normal",
                ["train", "test"],
                root=ROOT,
                universe=self.universe,
                validated=self.normal,
            )

    def test_load_train_val_ok_and_h4_only(self) -> None:
        data = ed.load_partition_examples(
            "normal",
            ["train", "validation"],
            root=ROOT,
            universe=self.universe,
            validated=self.normal,
        )
        self.assertEqual(len(data["train"]), 12813)
        self.assertEqual(len(data["validation"]), 2746)
        # Labels are ids; text is non-empty str; no sector concatenated into text
        ex = data["train"][0]
        self.assertIsInstance(ex.text, str)
        self.assertTrue(len(ex.text) > 0)
        self.assertIn(ex.label_id, (0, 1))


if __name__ == "__main__":
    unittest.main()

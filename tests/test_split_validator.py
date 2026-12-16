#!/usr/bin/env python3
"""Synthetic split validator tests. No real OLTA-TR splits."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import split_validator as sv  # noqa: E402


class SplitValidatorTest(unittest.TestCase):
    def test_valid_synthetic_split(self) -> None:
        parts = {
            "train": [0, 1],
            "validation": [2, 5],
            "test": [3, 4],
        }
        r2g = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
        out = sv.validate_split(
            parts,
            record_to_group=r2g,
            known_record_ids={0, 1, 2, 3, 4, 5},
            record_labels={
                0: "legitimate",
                1: "phishing",
                2: "legitimate",
                3: "phishing",
                4: "legitimate",
                5: "phishing",
            },
            record_sectors={
                0: "Finance",
                1: "Finance",
                2: "Retail",
                3: "Education",
                4: "Education",
                5: "Retail",
            },
            held_out_sector="Education",
            mode="full",
        )
        self.assertTrue(out["ok"])
        self.assertTrue(out["full_validation_pass"])

    def test_missing_and_empty_partition(self) -> None:
        out = sv.validate_split({"train": [0], "validation": []})
        self.assertFalse(out["ok"])
        self.assertTrue(any(i.startswith("missing_partition:test") for i in out["issues"]))
        self.assertTrue(any(i.startswith("empty_partition:validation") for i in out["issues"]))

    def test_duplicate_and_unknown_and_intersection(self) -> None:
        out = sv.validate_split(
            {"train": [0, 0], "validation": [0], "test": [2]},
            known_record_ids={0, 1, 2},
            record_to_group={0: 0, 1: 1, 2: 2},
        )
        self.assertFalse(out["ok"])
        self.assertIn("duplicate_ids_in_partition:train", out["issues"])
        self.assertTrue(any("record_intersection" in i for i in out["issues"]))
        self.assertIn("missing_records_vs_known", out["issues"])

    def test_group_intersection(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            record_to_group={0: 9, 1: 9, 2: 2},
            known_record_ids={0, 1, 2},
        )
        self.assertFalse(out["ok"])
        self.assertTrue(any("group_intersection:train__validation" in i for i in out["issues"]))

    def test_held_out_sector_leak(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            known_record_ids={0, 1, 2},
            record_to_group={0: 0, 1: 1, 2: 2},
            record_sectors={0: "Education", 1: "Finance", 2: "Education"},
            held_out_sector="Education",
        )
        self.assertFalse(out["ok"])
        self.assertIn("held_out_sector_in_train_or_validation", out["issues"])

    def test_set_method_matches_bruteforce(self) -> None:
        parts = {"train": [0, 1, 2], "validation": [3, 4], "test": [5]}
        r2g = {0: 0, 1: 0, 2: 2, 3: 3, 4: 0, 5: 5}
        a = sv.groups_disjoint_via_sets(parts, r2g)
        b = sv.groups_disjoint_bruteforce_pairs(parts, r2g)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()

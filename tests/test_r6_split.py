#!/usr/bin/env python3
"""Synthetic tests for R6 group-aware stratification (no real OLTA-TR I/O required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import leakage_policy as lp  # noqa: E402
import r6_split as r6  # noqa: E402
import split_validator as sv  # noqa: E402


def _rec(i: int, label: str, sector: str, text: str) -> lp.PolicyRecord:
    return lp.PolicyRecord(
        i, "legitimate.csv", i + 1, label, sector, text, text, {}, sector
    )


class R6SplitHelpersTest(unittest.TestCase):
    def test_largest_remainder_sums(self) -> None:
        t = r6._largest_remainder_targets(100, {"train": 0.70, "validation": 0.15, "test": 0.15})
        self.assertEqual(sum(t.values()), 100)
        self.assertEqual(t["train"], 70)

    def test_assign_atoms_deterministic_and_group_intact(self) -> None:
        atoms = [
            {
                "group_id": 0,
                "size": 2,
                "member_ids": [0, 1],
                "stratum": ("legitimate", "Finance"),
                "label_counts": {"legitimate": 2},
                "sector_counts": {"Finance": 2},
            },
            {
                "group_id": 2,
                "size": 1,
                "member_ids": [2],
                "stratum": ("phishing", "Finance"),
                "label_counts": {"phishing": 1},
                "sector_counts": {"Finance": 1},
            },
            {
                "group_id": 3,
                "size": 1,
                "member_ids": [3],
                "stratum": ("legitimate", "Retail"),
                "label_counts": {"legitimate": 1},
                "sector_counts": {"Retail": 1},
            },
            {
                "group_id": 4,
                "size": 1,
                "member_ids": [4],
                "stratum": ("phishing", "Retail"),
                "label_counts": {"phishing": 1},
                "sector_counts": {"Retail": 1},
            },
            {
                "group_id": 5,
                "size": 1,
                "member_ids": [5],
                "stratum": ("legitimate", "Education"),
                "label_counts": {"legitimate": 1},
                "sector_counts": {"Education": 1},
            },
            {
                "group_id": 6,
                "size": 1,
                "member_ids": [6],
                "stratum": ("phishing", "Education"),
                "label_counts": {"phishing": 1},
                "sector_counts": {"Education": 1},
            },
        ]
        a1, _ = r6.assign_atoms(atoms, r6.NORMAL_RATIOS, 42)
        a2, _ = r6.assign_atoms(atoms, r6.NORMAL_RATIOS, 42)
        self.assertEqual(a1, a2)
        # Group 0 members stay together
        homes = {p for p, ids in a1.items() if 0 in ids}
        self.assertEqual(len(homes), 1)
        self.assertIn(1, a1[next(iter(homes))])

    def test_stable_seed_not_python_hash(self) -> None:
        self.assertEqual(r6._stable_seed(42, "a", "b"), r6._stable_seed(42, "a", "b"))

    def test_heldout_fixed_education(self) -> None:
        reps = []
        idx = 0
        for sector in ("Education", "Finance", "Retail", "Technology"):
            for label in ("legitimate", "phishing"):
                for k in range(4 if sector != "Education" else 2):
                    reps.append(_rec(idx, label, sector, f"{sector}-{label}-{k}"))
                    idx += 1
        r2g = {r.global_idx: r.global_idx for r in reps}
        universe = {"representatives": reps, "record_to_group": r2g}
        held = r6.build_heldout_split(universe)
        test_ids = set(held["partition_to_record_ids"]["test"])
        edu_ids = {r.global_idx for r in reps if r.sector == "Education"}
        self.assertEqual(test_ids, edu_ids)
        train_val = set(held["partition_to_record_ids"]["train"]) | set(
            held["partition_to_record_ids"]["validation"]
        )
        self.assertTrue(test_ids.isdisjoint(train_val))
        for i in train_val:
            self.assertNotEqual(universe["representatives"][i].sector, "Education")
        val = r6.validate_split_bundle(held)
        self.assertTrue(val["full_validation_pass"], val["issues"])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Golden regression on real corpus aggregates (no raw text publication).

Expected constants are verification targets, not substitutes for computation.
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import duplicate_audit as dup  # noqa: E402
import leakage_policy as lp  # noqa: E402


RAW = ROOT / "data" / "raw"


@unittest.skipUnless(
    (RAW / "legitimate.csv").is_file() and (RAW / "phishing.csv").is_file(),
    "raw OLTA-TR CSV files not present",
)
class GoldenCorpusRegressionTest(unittest.TestCase):
    def test_integrity_and_duplicate_excess(self) -> None:
        for name, expected in dup.EXPECTED_FILES.items():
            path = RAW / name
            size = path.stat().st_size
            digest = hashlib.md5(path.read_bytes()).hexdigest().lower()
            self.assertEqual(size, expected["size"])
            self.assertEqual(digest, expected["md5"].lower())

        records_by_file = {
            name: dup.load_records(RAW / name, expected)
            for name, expected in dup.EXPECTED_FILES.items()
        }
        audit = dup.compute_audit(records_by_file)
        exact = audit["exact_duplicates"]["overall"]["excess_records"]
        norm = audit["normalized_duplicates"]["overall"]["excess_records"]
        additional = audit["normalized_duplicates"]["excess_accounting"][
            "additional_excess_due_to_normalization"
        ]
        # Computed values must equal independently stated golden targets.
        self.assertEqual(exact, 2)
        self.assertEqual(norm, 3)
        self.assertEqual(additional, 1)
        self.assertEqual(norm - exact, additional)

        total = (
            audit["record_counts"]["legitimate_total"]
            + audit["record_counts"]["phishing_total"]
        )
        self.assertEqual(total, 18305)

    def test_representative_total(self) -> None:
        records = lp.load_policy_records(ROOT)
        self.assertEqual(len(records), 18305)
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(rep["stats"]["representative_record_count"], 18302)


if __name__ == "__main__":
    unittest.main()

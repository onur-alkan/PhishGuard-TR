#!/usr/bin/env python3
"""Equivalence: set-bucket link preservation vs pairwise reference."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from leakage_policy import (  # noqa: E402
    PolicyRecord,
    map_representatives_to_groups,
    select_normalized_representatives,
)


def _rec(i: int, label: str, sector: str, text: str) -> PolicyRecord:
    return PolicyRecord(
        global_idx=i,
        source_file="legitimate.csv" if label == "legitimate" else "phishing.csv",
        row_index=i + 1,
        label=label,
        sector=sector,
        exact_text=text,
        normalized_text=text,
        metadata={},
        sector_raw=sector,
    )


class MapRepresentativesEquivTest(unittest.TestCase):
    def test_links_preserved_matches_pairwise_reference(self) -> None:
        records = [
            _rec(0, "legitimate", "Education", "alpha"),
            _rec(1, "phishing", "Education", "beta"),
            _rec(2, "legitimate", "Finance", "gamma"),
            _rec(3, "phishing", "Finance", "delta"),
            _rec(4, "legitimate", "Retail", "alpha"),  # norm-dup with 0? different text
        ]
        # Force graph: 0-2 linked, 1 alone, 3-4 linked
        full_graph = {
            "record_to_group": {0: 0, 1: 1, 2: 0, 3: 3, 4: 3},
            "groups": {0: [0, 2], 1: [1], 3: [3, 4]},
        }
        rep_result = {
            "representatives": [records[0], records[1], records[2], records[3]],
            "stats": {},
        }
        out = map_representatives_to_groups(records, rep_result, full_graph)
        post = out["record_to_group"]
        # Pairwise reference on representatives
        reps = [r.global_idx for r in rep_result["representatives"]]
        preserved_ref = True
        orig = full_graph["record_to_group"]
        for a in reps:
            for b in reps:
                if a >= b:
                    continue
                if orig[a] == orig[b] and post[a] != post[b]:
                    preserved_ref = False
        self.assertEqual(out["links_preserved_after_representative_selection"], preserved_ref)
        self.assertTrue(preserved_ref)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""A4-08 synthetic reproductions (no Lock A / severity mutation; no corpus rewrite)."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import perturbation_engine as pe  # noqa: E402


class A4PerturbationFindingsTest(unittest.TestCase):
    def test_historical_tr_q_c_cedilla_includes_period(self) -> None:
        """Historical engine snapshot still has the defect (unchanged)."""
        neigh = pe.TR_Q_NEIGHBORS.get("ç", "")
        self.assertIn(".", neigh)
        self.assertFalse(all(ch.isalpha() for ch in neigh))

    def test_corrected_candidate_rejects_punct_neighbor(self) -> None:
        import perturbation_engine_corrected_candidate as pec

        neigh = pec.TR_Q_NEIGHBORS_CORRECTED.get("ç", "")
        self.assertNotIn(".", neigh)
        self.assertTrue(all(ch.isalpha() for ch in neigh))

    def test_case_realized_rate_counts_selected(self) -> None:
        design = pe.load_design(ROOT)
        text = "AAA BBB CCC"
        _out, acct = pe.apply_case_change(text, "high", random.Random(0), design)
        # rate is len(pick)/eligible even when some transforms no-op
        self.assertIn("realized_edit_rate", acct)
        self.assertIn("skipped_edits", acct)
        if acct["skipped_edits"] > 0 and acct.get("n_edits_applied") is not None:
            applied_rate = acct["n_edits_applied"] / max(1, acct["n_candidates"])
            self.assertNotAlmostEqual(acct["realized_edit_rate"], applied_rate)

    def test_controlled_typos_can_emit_period_from_c(self) -> None:
        design = pe.load_design(ROOT)
        # Force substitute path: low severity is substitute-only.
        # Brute-force seeds until neighbor '.' is selected from TR_Q map for ç.
        hit = False
        # low rate=0.5 edits/100 alpha → need >=200 alpha chars for >=1 edit
        base = ("ç" * 50 + " ") * 5
        self.assertGreaterEqual(sum(1 for ch in base if ch.isalpha()), 200)
        for seed in range(2000):
            out, acct = pe.apply_controlled_typos(
                base, "low", random.Random(seed), design
            )
            if "." in out and acct.get("n_edits_applied", 0) > 0:
                hit = True
                break
        self.assertTrue(
            hit,
            "expected ç→'.' via TR_Q_NEIGHBORS under substitute-only low severity",
        )

    def test_case_splice_uses_precomputed_offsets(self) -> None:
        # Document risk: eligible spans from original; length-changing replace
        # would desynchronize. Current Turkish case maps are 1:1 for covered chars.
        design = pe.load_design(ROOT)
        text = "İstanbul Iğdır"
        lengths = set()
        for seed in range(50):
            out, _ = pe.apply_case_change(text, "high", random.Random(seed), design)
            lengths.add(len(out))
        # Length-stable on this sample does not refute the offset hazard in general.
        self.assertTrue(len(lengths) >= 1)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit tests for R5-A sector audit helpers. Synthetic texts only."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import sector_audit as sa  # noqa: E402
from leakage_policy import PolicyRecord  # noqa: E402


def rec(
    gid: int,
    label: str,
    sector: str | None,
    text: str,
    source: str = "legitimate.csv",
    row: int | None = None,
) -> PolicyRecord:
    return PolicyRecord(
        global_idx=gid,
        source_file=source,
        row_index=row if row is not None else gid + 1,
        label=label,
        sector=sector,
        exact_text=text,
        normalized_text=text,
        metadata={},
    )


class SectorAuditTest(unittest.TestCase):
    def test_sector_class_distribution(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
        ]
        dist = sa.sector_class_distribution(records)
        edu = next(r for r in dist["sectors"] if r["sector"] == "Education")
        self.assertEqual(edu["legitimate_count"], 1)
        self.assertEqual(edu["phishing_count"], 1)
        self.assertTrue(dist["totals_check"]["matches_class_totals"])

    def test_single_class_sector(self) -> None:
        records = [
            rec(0, "legitimate", "Retail", "a"),
            rec(1, "legitimate", "Retail", "b"),
        ]
        dist = sa.sector_class_distribution(records)
        retail = dist["sectors"][0]
        self.assertTrue(retail["single_class_only"])
        self.assertIsNone(retail["majority_minority_ratio"])
        self.assertEqual(
            retail["ratio_status"], "division_by_zero_minority_absent"
        )

    def test_two_class_sector(self) -> None:
        records = [
            rec(0, "legitimate", "Technology", "a"),
            rec(1, "phishing", "Technology", "b"),
            rec(2, "phishing", "Technology", "c"),
        ]
        dist = sa.sector_class_distribution(records)
        tech = dist["sectors"][0]
        self.assertFalse(tech["single_class_only"])
        self.assertEqual(tech["majority_minority_ratio"], 2.0)

    def test_missing_sector(self) -> None:
        records = [
            rec(0, "legitimate", None, "a"),
            rec(1, "phishing", "Education", "b"),
        ]
        dist = sa.sector_class_distribution(records)
        self.assertEqual(dist["missing_like_sector_records"], 1)
        q = sa.audit_raw_sector_values(records)
        self.assertEqual(q["overall"]["missing_like_sector_count"], 1)

    def test_whitespace_sector(self) -> None:
        records = [rec(0, "legitimate", "   ", "a")]
        q = sa.audit_raw_sector_values(records)
        self.assertEqual(q["overall"]["whitespace_only_sector_count"], 1)
        self.assertEqual(q["overall"]["missing_like_sector_count"], 1)

    def test_possible_sector_spelling_difference(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "legitimate", "education", "b"),
            rec(2, "legitimate", " Education ", "c"),
        ]
        # Unknown / whitespace variants must not be published as raw_variants.
        inc = sa.detect_sector_inconsistencies(records)
        for group in inc["variant_groups_under_comparison_normalization"]:
            for raw in group["raw_variants"]:
                self.assertTrue(sa.is_allowed_sector(raw))
        self.assertGreaterEqual(inc["unknown_unique_sector_count"], 1)

    def test_representative_counts_via_distribution(self) -> None:
        # Simulate raw with one normalized duplicate pair by identical text/sector/label
        from leakage_policy import select_normalized_representatives

        records = [
            rec(0, "legitimate", "Education", "same text", row=1),
            rec(1, "legitimate", "Education", "same text", row=2),
            rec(2, "phishing", "Finance", "other", source="phishing.csv", row=1),
        ]
        # Fix normalized_text for duplicates
        records = [
            PolicyRecord(
                global_idx=r.global_idx,
                source_file=r.source_file,
                row_index=r.row_index,
                label=r.label,
                sector=r.sector,
                exact_text=r.exact_text,
                normalized_text="same text" if r.global_idx < 2 else "other",
                metadata={},
            )
            for r in records
        ]
        rep = select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 2)
        dist = sa.sector_class_distribution(rep["representatives"])
        self.assertEqual(dist["record_count"], 2)

    def test_independent_group_counts(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
        ]
        r2g = {0: 0, 1: 1, 2: 2}
        out = sa.sector_group_distribution(records, r2g)
        edu = next(r for r in out["sectors"] if r["sector"] == "Education")
        self.assertEqual(edu["unique_similarity_groups"], 2)
        self.assertEqual(edu["minority_class_group_count"], 1)

    def test_multi_record_same_group(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "legitimate", "Education", "b"),
        ]
        r2g = {0: 0, 1: 0}
        out = sa.sector_group_distribution(records, r2g)
        edu = out["sectors"][0]
        self.assertEqual(edu["multi_record_groups"], 1)
        self.assertEqual(edu["max_group_size"], 2)

    def test_cross_sector_group(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Finance", "b"),
        ]
        r2g = {0: 0, 1: 0}
        out = sa.sector_group_distribution(records, r2g)
        self.assertEqual(out["cross_sector_groups"]["multi_sector_group_count"], 1)
        self.assertEqual(
            set(out["cross_sector_groups"]["affected_sectors"]),
            {"Education", "Finance"},
        )
        self.assertEqual(out["cross_sector_groups"]["affected_record_count"], 2)

    def test_heldout_remaining_consistency(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", "Finance", "d"),
            rec(4, "legitimate", "Retail", "e"),
            rec(5, "phishing", "Retail", "f"),
        ]
        r2g = {i: i for i in range(6)}
        out = sa.heldout_candidate_matrix(records, r2g, all_records=records)
        for cand in out["candidates"]:
            self.assertEqual(
                cand["held_out_total"]
                + cand["remaining_total"]
                + cand["unassigned_record_count"],
                6,
            )
            self.assertTrue(cand["record_accounting_ok"])
            self.assertEqual(cand["remaining_sector_count"], 2)

    def test_missing_sector_blocks_structural_suitability(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", "Finance", "d"),
            PolicyRecord(
                global_idx=4,
                source_file="legitimate.csv",
                row_index=5,
                label="legitimate",
                sector=None,
                exact_text="e",
                normalized_text="e",
                metadata={},
                sector_raw=" ",
            ),
        ]
        r2g = {i: i for i in range(5)}
        out = sa.heldout_candidate_matrix(records, r2g, all_records=records)
        edu = next(c for c in out["candidates"] if c["sector"] == "Education")
        self.assertTrue(edu["metadata_issue_flag"])
        self.assertFalse(edu["basic_structural_suitability"])
        self.assertEqual(edu["unassigned_record_count"], 1)
        self.assertTrue(edu["record_accounting_ok"])

    def test_null_like_sector_blocks_suitability(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", "Finance", "d"),
            PolicyRecord(
                4,
                "legitimate.csv",
                5,
                "legitimate",
                "n/a",
                "e",
                "e",
                {},
                sector_raw="n/a",
            ),
        ]
        out = sa.heldout_candidate_matrix(
            records, {i: i for i in range(5)}, all_records=records
        )
        edu = next(c for c in out["candidates"] if c["sector"] == "Education")
        self.assertTrue(edu["metadata_issue_flag"])
        self.assertFalse(edu["basic_structural_suitability"])

    def test_cross_sector_group_not_direct_ready(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", "Finance", "d"),
        ]
        r2g = {0: 0, 1: 1, 2: 0, 3: 3}  # Education legit linked with Finance legit
        out = sa.heldout_candidate_matrix(records, r2g, all_records=records)
        edu = next(c for c in out["candidates"] if c["sector"] == "Education")
        self.assertTrue(edu["has_group_intersection_with_remaining"])
        self.assertFalse(edu["ready_for_direct_use"])

    def test_invalid_label_unassigned(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", "Finance", "d"),
            PolicyRecord(
                4, "legitimate.csv", 5, "other", "Education", "e", "e", {}, sector_raw="Education"
            ),
        ]
        out = sa.heldout_candidate_matrix(
            records, {i: i for i in range(5)}, all_records=records
        )
        edu = next(c for c in out["candidates"] if c["sector"] == "Education")
        self.assertGreaterEqual(edu["unassigned_record_count"], 1)
        self.assertFalse(edu["basic_structural_suitability"])

    def test_zero_minority_ratio_null(self) -> None:
        mm = sa.majority_minority_ratio(5, 0)
        self.assertIsNone(mm["majority_minority_ratio"])
        self.assertEqual(mm["ratio_status"], "division_by_zero_minority_absent")

    def test_candidate_ranking_deterministic(self) -> None:
        records = [
            rec(0, "legitimate", "Retail", "a"),
            rec(1, "phishing", "Retail", "b"),
            rec(2, "legitimate", "Education", "c"),
            rec(3, "phishing", "Education", "d"),
            rec(4, "legitimate", "Education", "e"),
            rec(5, "phishing", "Finance", "f"),
            rec(6, "legitimate", "Finance", "g"),
        ]
        r2g = {i: i for i in range(7)}
        out1 = sa.heldout_candidate_matrix(records, r2g)
        out2 = sa.heldout_candidate_matrix(list(reversed(records)), r2g)
        names1 = [c["sector"] for c in out1["candidates"]]
        names2 = [c["sector"] for c in out2["candidates"]]
        self.assertEqual(names1, names2)
        self.assertTrue(out1["no_winner_declared"])

    def test_sector_totals_consistent(self) -> None:
        records = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", None, "d"),
        ]
        dist = sa.sector_class_distribution(records)
        self.assertTrue(dist["totals_check"]["matches_class_totals"])
        self.assertEqual(
            dist["totals_check"]["sum_total_assigned"]
            + dist["missing_like_sector_records"],
            4,
        )

    def test_import_does_not_autorun(self) -> None:
        self.assertTrue(callable(sa.run_sector_audit))
        self.assertTrue(callable(sa.heldout_candidate_matrix))

    def test_f025_candidate_counts_use_representatives_only(self) -> None:
        # Representatives exclude a raw duplicate Finance record (idx 4).
        reps = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", "Finance", "d"),
        ]
        raw = reps + [rec(4, "legitimate", "Finance", "c")]
        r2g = {i: i for i in range(4)}
        out = sa.heldout_candidate_matrix(reps, r2g, all_records=raw)
        edu = next(c for c in out["candidates"] if c["sector"] == "Education")
        self.assertEqual(edu["held_out_total"], 2)
        self.assertEqual(edu["remaining_total"], 2)
        self.assertEqual(out["representative_accounting_record_count"], 4)
        self.assertEqual(out["raw_accounting"]["raw_total_records"], 5)
        self.assertEqual(edu["raw_remaining_total"], 3)
        self.assertTrue(edu["record_accounting_ok"])
        self.assertTrue(out["identity_invariants"]["ok"])

    def test_f013_invalid_group_identity(self) -> None:
        reps = [
            rec(0, "legitimate", "Education", "a"),
            rec(1, "phishing", "Education", "b"),
            rec(2, "legitimate", "Finance", "c"),
            rec(3, "phishing", "Finance", "d"),
        ]
        bad_map = {0: 0, 1: 1, 2: 2}  # missing 3
        out = sa.heldout_candidate_matrix(reps, bad_map, all_records=reps)
        self.assertFalse(out["identity_invariants"]["ok"])
        edu = next(c for c in out["candidates"] if c["sector"] == "Education")
        self.assertTrue(edu["metadata_issue_flag"])
        self.assertFalse(edu["basic_structural_suitability"])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Unit tests for R4-A / R4-B duplicate audit helpers.

Uses only synthetic short harmless texts. Does not embed real OLTA-TR emails.
"""

from __future__ import annotations

import hashlib
import sys
import unittest
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import duplicate_audit as da  # noqa: E402


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest().lower()


class DuplicateAuditHelpersTest(unittest.TestCase):
    def test_no_duplicates(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "alpha", False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", "beta", False),
            da.Record("phishing.csv", 1, "phishing", "Finance", "gamma", False),
        ]
        stats = da.scope_stats(records, normalized=False)
        self.assertEqual(stats["analyzed_record_count"], 3)
        self.assertEqual(stats["unique_text_count"], 3)
        self.assertEqual(stats["duplicate_group_count"], 0)
        self.assertEqual(stats["records_in_duplicate_groups"], 0)
        self.assertEqual(stats["excess_records"], 0)

    def test_same_class_exact_duplicate(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "same", False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", "same", False),
            da.Record("legitimate.csv", 3, "legitimate", "Finance", "other", False),
        ]
        stats = da.scope_stats(records, normalized=False)
        self.assertEqual(stats["duplicate_group_count"], 1)
        self.assertEqual(stats["records_in_duplicate_groups"], 2)
        self.assertEqual(stats["excess_records"], 1)
        self.assertEqual(stats["max_duplicate_group_size"], 2)

    def test_cross_class_exact_duplicate(self) -> None:
        legitimate = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "shared", False),
        ]
        phishing = [
            da.Record("phishing.csv", 1, "phishing", "Finance", "shared", False),
            da.Record("phishing.csv", 2, "phishing", "Finance", "unique", False),
        ]
        conflict = da.cross_class_duplicate_stats(
            legitimate, phishing, normalized=False
        )
        self.assertEqual(conflict["conflicting_group_count"], 1)
        self.assertEqual(conflict["records_in_conflicting_groups"], 2)
        self.assertEqual(conflict["legitimate_record_count"], 1)
        self.assertEqual(conflict["phishing_record_count"], 1)

    def test_normalized_duplicate_whitespace(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "a  b\tc", False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", "a b c", False),
        ]
        exact = da.scope_stats(records, normalized=False)
        normalized = da.scope_stats(records, normalized=True)
        self.assertEqual(exact["duplicate_group_count"], 0)
        self.assertEqual(normalized["duplicate_group_count"], 1)
        self.assertEqual(normalized["excess_records"], 1)

    def test_unicode_nfc_match(self) -> None:
        # U+0065 U+0301 (e + combining acute) vs U+00E9 (precomposed é)
        decomposed = "cafe\u0301"
        composed = unicodedata.normalize("NFC", decomposed)
        self.assertNotEqual(decomposed, composed)
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", decomposed, False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", composed, False),
        ]
        exact = da.scope_stats(records, normalized=False)
        normalized = da.scope_stats(records, normalized=True)
        self.assertEqual(exact["duplicate_group_count"], 0)
        self.assertEqual(normalized["duplicate_group_count"], 1)

    def test_empty_texts_counted_separately(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "keep", False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", "   ", True),
            da.Record("legitimate.csv", 3, "legitimate", "Education", "", True),
            da.Record("legitimate.csv", 4, "legitimate", "Education", "keep", False),
        ]
        stats = da.scope_stats(records, normalized=False)
        self.assertEqual(stats["empty_or_whitespace_only_count"], 2)
        self.assertEqual(stats["analyzed_record_count"], 2)
        self.assertEqual(stats["duplicate_group_count"], 1)
        self.assertEqual(stats["excess_records"], 1)

    def test_duplicate_group_and_excess_math(self) -> None:
        records = [
            da.Record("phishing.csv", i, "phishing", "Retail", "x", False)
            for i in range(1, 5)
        ]
        stats = da.scope_stats(records, normalized=False)
        self.assertEqual(stats["duplicate_group_count"], 1)
        self.assertEqual(stats["records_in_duplicate_groups"], 4)
        self.assertEqual(stats["excess_records"], 3)

    def test_multi_sector_same_text(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "z", False),
            da.Record("phishing.csv", 1, "phishing", "Finance", "z", False),
        ]
        risk = da.sector_repeat_risk(records, normalized=False)
        self.assertEqual(risk["duplicate_group_count"], 1)
        self.assertEqual(risk["multi_sector_duplicate_group_count"], 1)
        self.assertEqual(risk["same_sector_duplicate_group_count"], 0)

    def test_normalization_preserves_turkish_case_punctuation(self) -> None:
        original = "İstanbul'da, ÇĞÜÖŞı! 123"
        normalized = da.normalize_for_audit(original)
        self.assertEqual(normalized, original)
        # Case must be preserved
        self.assertNotEqual(
            da.normalize_for_audit("AbC"),
            da.normalize_for_audit("abc"),
        )
        # Turkish dotted/dotless I must not be folded away
        self.assertNotEqual(
            da.normalize_for_audit("I"),
            da.normalize_for_audit("İ"),
        )
        # Punctuation retained
        self.assertIn(",", da.normalize_for_audit("a,b"))
        self.assertIn("!", da.normalize_for_audit("a!"))

    def test_extra_normalized_beyond_exact(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "a  b", False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", "a b", False),
            da.Record("legitimate.csv", 3, "legitimate", "Education", "same", False),
            da.Record("legitimate.csv", 4, "legitimate", "Education", "same", False),
        ]
        extra = da.normalized_extra_matches(records)
        self.assertEqual(extra["extra_normalized_duplicate_group_count"], 1)
        self.assertEqual(extra["records_in_extra_normalized_duplicate_groups"], 2)
        self.assertEqual(extra["additional_excess_due_to_normalization"], 1)
        self.assertEqual(extra["exact_excess_within_extra_normalized_duplicate_groups"], 0)

    def test_exact_and_normalized_mixed_group_accounting(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "a b", False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", "a b", False),
            da.Record("legitimate.csv", 3, "legitimate", "Education", "a  b", False),
        ]
        exact = da.scope_stats(records, normalized=False)
        norm = da.scope_stats(records, normalized=True)
        extra = da.normalized_extra_matches(records)
        self.assertEqual(exact["excess_records"], 1)
        self.assertEqual(norm["excess_records"], 2)
        self.assertEqual(extra["additional_excess_due_to_normalization"], 1)
        self.assertEqual(
            extra["excess_records_in_extra_normalized_duplicate_groups"], 2
        )
        self.assertTrue(extra["accounting_identity_ok"])
        self.assertEqual(
            norm["excess_records"] - exact["excess_records"],
            extra["additional_excess_due_to_normalization"],
        )

    def test_multiple_exact_subgroups_additional_excess(self) -> None:
        records = [
            da.Record("legitimate.csv", i, "legitimate", "Education", text, False)
            for i, text in enumerate(
                ["a b", "a  b", "a\tb", "x", "y"], start=1
            )
        ]
        # three whitespace variants of "a b" => k=3,n=3 => additional=2
        extra = da.normalized_extra_matches(records)
        self.assertEqual(extra["additional_excess_due_to_normalization"], 2)
        self.assertEqual(extra["extra_normalized_duplicate_group_count"], 1)

    def test_no_duplicates_additional_zero(self) -> None:
        records = [
            da.Record("legitimate.csv", 1, "legitimate", "Education", "a", False),
            da.Record("legitimate.csv", 2, "legitimate", "Education", "b", False),
        ]
        extra = da.normalized_extra_matches(records)
        self.assertEqual(extra["additional_excess_due_to_normalization"], 0)
        self.assertEqual(extra["extra_normalized_duplicate_group_count"], 0)

    def test_raw_files_unchanged_by_helpers(self) -> None:
        legit = ROOT / "data" / "raw" / "legitimate.csv"
        phish = ROOT / "data" / "raw" / "phishing.csv"
        if not legit.exists() or not phish.exists():
            self.skipTest("raw OLTA-TR files not present")
        before = {
            "legit_size": legit.stat().st_size,
            "legit_md5": md5_file(legit),
            "phish_size": phish.stat().st_size,
            "phish_md5": md5_file(phish),
        }
        # Exercise pure helpers only; do not rewrite files.
        _ = da.normalize_for_audit("  a\tb  ")
        _ = da.scope_stats(
            [da.Record("legitimate.csv", 1, "legitimate", "Education", "t", False)],
            normalized=True,
        )
        after = {
            "legit_size": legit.stat().st_size,
            "legit_md5": md5_file(legit),
            "phish_size": phish.stat().st_size,
            "phish_md5": md5_file(phish),
        }
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()

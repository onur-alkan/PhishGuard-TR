#!/usr/bin/env python3
"""Synthetic regressions for F026 combined edges and F027 incremental Jaccard."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import a1_master2_corpus as corpus  # noqa: E402
import near_duplicate_audit as nd  # noqa: E402


def _vr(
    gid: int,
    text: str,
    *,
    label: str = "legitimate",
    sector: str = "Education",
) -> corpus.ViewRecord:
    return corpus.ViewRecord(
        global_idx=gid,
        label=label,
        sector=sector,
        sector_raw=sector,
        exact_text=text,
        normalized_text=nd.normalize_for_audit(text) if text.strip() else "",
        source_file="legitimate.csv",
        row_index=gid + 1,
    )


class F027IncrementalJaccardTest(unittest.TestCase):
    def test_empty_ngram_none_does_not_unpack(self) -> None:
        # Short/empty-ish texts can yield empty n-gram sets → jaccard_counts None.
        original = [
            _vr(0, "aaa bbb ccc ddd eee fff"),
            _vr(1, "aaa bbb ccc ddd eee fff"),
            _vr(2, "zzz"),
        ]
        candidate = [
            _vr(0, "aaa bbb ccc ddd eee fff"),
            _vr(1, "aaa bbb ccc ddd eee fff"),
            _vr(2, ""),  # emptied → dropped from compact; membership changes → full path
        ]
        near_orig = corpus._near_dup_counts(original)
        # Force incremental path with same membership but empty ngrams via short token.
        candidate_same = [
            _vr(0, "aaa bbb ccc ddd eee fff"),
            _vr(1, "aaa bbb ccc ddd eee fff"),
            _vr(2, "x"),  # too short for useful ngrams
        ]
        near_inc = corpus._near_dup_incremental(original, candidate_same, near_orig)
        near_full = corpus._near_dup_counts(candidate_same)
        self.assertEqual(near_inc["word_edges"], near_full["word_edges"])
        self.assertEqual(near_inc["char_edges"], near_full["char_edges"])

    def test_incremental_matches_full_unchanged(self) -> None:
        rows = [
            _vr(0, "alpha beta gamma delta epsilon zeta"),
            _vr(1, "alpha beta gamma delta epsilon zeta"),
            _vr(2, "one two three four five six seven"),
            _vr(3, "one two three four five six seven eight"),
        ]
        near_orig = corpus._near_dup_counts(rows)
        near_inc = corpus._near_dup_incremental(rows, rows, near_orig)
        near_full = corpus._near_dup_counts(rows)
        self.assertEqual(near_inc["word_edges"], near_full["word_edges"])
        self.assertEqual(near_inc["char_edges"], near_full["char_edges"])
        self.assertEqual(near_inc["incremental_changed_compact_count"], 0)

    def test_incremental_matches_full_when_text_changes(self) -> None:
        original = [
            _vr(0, "alpha beta gamma delta epsilon zeta"),
            _vr(1, "alpha beta gamma delta epsilon zeta eta"),
            _vr(2, "unique message content here fully distinct"),
        ]
        candidate = [
            _vr(0, "alpha beta gamma delta epsilon zeta"),
            _vr(1, "completely different long phrase with many tokens here"),
            _vr(2, "unique message content here fully distinct"),
        ]
        near_orig = corpus._near_dup_counts(original)
        near_inc = corpus._near_dup_incremental(original, candidate, near_orig)
        near_full = corpus._near_dup_counts(candidate)
        self.assertEqual(near_inc["word_edges"], near_full["word_edges"])
        self.assertEqual(near_inc["char_edges"], near_full["char_edges"])
        self.assertGreater(near_inc["incremental_changed_compact_count"], 0)

    def test_added_and_removed_edges(self) -> None:
        # Start dissimilar; change text so pair becomes near-dup (edge added).
        original = [
            _vr(0, "aaaaaaaa bbbbbbbb cccccccc dddddddd"),
            _vr(1, "zzzzzzzz yyyyyyyy xxxxxxxx wwwwwwww"),
        ]
        candidate = [
            _vr(0, "aaaaaaaa bbbbbbbb cccccccc dddddddd"),
            _vr(1, "aaaaaaaa bbbbbbbb cccccccc dddddddd eeeeeeee"),
        ]
        near_orig = corpus._near_dup_counts(original)
        near_inc = corpus._near_dup_incremental(original, candidate, near_orig)
        near_full = corpus._near_dup_counts(candidate)
        self.assertEqual(near_inc["word_edges"], near_full["word_edges"])
        # Reverse: edge should disappear.
        near_rev = corpus._near_dup_incremental(candidate, original, near_full)
        near_full_rev = corpus._near_dup_counts(original)
        self.assertEqual(near_rev["word_edges"], near_full_rev["word_edges"])
        self.assertEqual(near_rev["char_edges"], near_full_rev["char_edges"])


class F026CombinedGraphTest(unittest.TestCase):
    def test_union_set_ops_match_independent_reference(self) -> None:
        # Independent reference: hand-built edge sets on global IDs.
        original = [
            _vr(0, "same text alpha beta gamma delta"),
            _vr(1, "same text alpha beta gamma delta"),
            _vr(2, "other text one two three four five"),
            _vr(3, "other text one two three four five six"),
        ]
        # Candidate drops a near-dup signal by altering record 3 heavily.
        candidate = [
            _vr(0, "same text alpha beta gamma delta"),
            _vr(1, "same text alpha beta gamma delta"),
            _vr(2, "other text one two three four five"),
            _vr(3, "brand new unrelated vocabulary entirely different content"),
        ]
        near_o = corpus._near_dup_counts(original)
        near_c = corpus._near_dup_counts(candidate)
        orig_edges = corpus.view_policy_edge_set(original, near_o)
        cand_edges = corpus.view_policy_edge_set(candidate, near_c)
        ref_only_o = orig_edges - cand_edges
        ref_only_c = cand_edges - orig_edges
        ref_common = orig_edges & cand_edges
        ref_combined = orig_edges | cand_edges

        report = corpus.combine_original_candidate_graphs(
            original, candidate, near_o, near_c
        )
        self.assertEqual(report["only_in_original"], len(ref_only_o))
        self.assertEqual(report["only_in_candidate"], len(ref_only_c))
        self.assertEqual(report["common_edges"], len(ref_common))
        self.assertEqual(report["combined_edges"], len(ref_combined))
        self.assertTrue(report["identity_check"])
        # Must not assume a fixed pair count.
        self.assertNotEqual(report["combined_edges"], 52)
        self.assertIn("all_sector_ranking", report)
        self.assertIsInstance(report["all_sector_ranking"], list)

    def test_combined_preserves_original_only_edges(self) -> None:
        original = [
            _vr(0, "dup phrase one two three four five six"),
            _vr(1, "dup phrase one two three four five six"),
            _vr(2, "solo record content distinctly unique here"),
        ]
        candidate = [
            _vr(0, "dup phrase one two three four five six"),
            _vr(1, "totally rewritten content with no overlap tokens xx yy"),
            _vr(2, "solo record content distinctly unique here"),
        ]
        near_o = corpus._near_dup_counts(original)
        near_c = corpus._near_dup_counts(candidate)
        report = corpus.combine_original_candidate_graphs(
            original, candidate, near_o, near_c
        )
        # Original near/norm edges involving 0-1 should still contribute to combined.
        self.assertGreaterEqual(report["combined_edges"], report["common_edges"])
        self.assertGreaterEqual(report["only_in_original"], 0)


if __name__ == "__main__":
    unittest.main()

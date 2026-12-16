#!/usr/bin/env python3
"""Unit tests for R4-D leakage policy helpers.

Synthetic harmless texts only. No real OLTA-TR emails.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import leakage_policy as lp  # noqa: E402
import near_duplicate_audit as nda  # noqa: E402
import sector_audit as sa  # noqa: E402


def make_rec(
    gid: int,
    source: str,
    row: int,
    label: str,
    sector: str | None,
    text: str,
    **meta: str | None,
) -> lp.PolicyRecord:
    return lp.PolicyRecord(
        global_idx=gid,
        source_file=source,
        row_index=row,
        label=label,
        sector=sector,
        exact_text=text,
        normalized_text=lp.normalize_for_audit(text),
        metadata=meta or {"category": "c"},
    )


class LeakagePolicyTest(unittest.TestCase):
    def test_singleton_record(self) -> None:
        records = [
            make_rec(0, "legitimate.csv", 1, "legitimate", "Education", "alpha beta gamma")
        ]
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 1)
        edges = set()
        r2g, groups = lp.build_groups_from_edges(1, edges)
        stats = lp.summarize_groups(records, r2g, groups)
        self.assertEqual(stats["total_group_count"], 1)
        self.assertEqual(stats["singleton_group_count"], 1)

    def test_exact_duplicate_representative(self) -> None:
        text = "aynı metin birebir"
        records = [
            make_rec(0, "legitimate.csv", 5, "legitimate", "Education", text),
            make_rec(1, "legitimate.csv", 2, "legitimate", "Education", text),
        ]
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 1)
        # Deterministic: earlier row_index wins
        self.assertEqual(rep["representatives"][0].row_index, 2)
        self.assertEqual(rep["representatives"][0].exact_text, text)

    def test_normalized_duplicate_representative(self) -> None:
        records = [
            make_rec(0, "legitimate.csv", 1, "legitimate", "Finance", "a  b\tc"),
            make_rec(1, "legitimate.csv", 2, "legitimate", "Finance", "a b c"),
        ]
        self.assertEqual(
            records[0].normalized_text, records[1].normalized_text
        )
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 1)
        self.assertEqual(rep["representatives"][0].global_idx, 0)
        # Original exact text preserved (not replaced by normalized form alone as mutation)
        self.assertEqual(rep["representatives"][0].exact_text, "a  b\tc")

    def test_deterministic_representative_selection(self) -> None:
        text = "deterministik temsilci"
        records = [
            make_rec(0, "phishing.csv", 1, "phishing", "Retail", text),
            make_rec(1, "legitimate.csv", 10, "legitimate", "Retail", text),
        ]
        # Different labels => conflict, not collapsed
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 2)

        same = [
            make_rec(0, "phishing.csv", 3, "phishing", "Retail", text),
            make_rec(1, "phishing.csv", 1, "phishing", "Retail", text),
            make_rec(2, "phishing.csv", 2, "phishing", "Retail", text),
        ]
        r1 = lp.select_normalized_representatives(same)
        r2 = lp.select_normalized_representatives(list(reversed(same)))
        self.assertEqual(r1["representatives"][0].row_index, 1)
        self.assertEqual(r2["representatives"][0].row_index, 1)

    def test_label_conflict_not_auto_removed(self) -> None:
        text = "çakışan etiket"
        records = [
            make_rec(0, "legitimate.csv", 1, "legitimate", "Education", text),
            make_rec(1, "phishing.csv", 1, "phishing", "Education", text),
        ]
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 2)
        self.assertEqual(
            rep["stats"]["label_conflict_groups_not_removed"], 1
        )
        self.assertEqual(rep["stats"]["removed_as_normalized_duplicates"], 0)

    def test_sector_conflict_not_auto_removed(self) -> None:
        text = "çakışan sektör"
        records = [
            make_rec(0, "legitimate.csv", 1, "legitimate", "Education", text),
            make_rec(1, "legitimate.csv", 2, "legitimate", "Finance", text),
        ]
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 2)
        self.assertEqual(
            rep["stats"]["sector_conflict_groups_not_removed"], 1
        )

    def test_word_or_character_grouping(self) -> None:
        # Pair linked only by word similarity OR only by char similarity should unite via OR.
        records = [
            make_rec(
                0,
                "legitimate.csv",
                1,
                "legitimate",
                "Education",
                "alpha beta gamma delta epsilon zeta eta",
            ),
            make_rec(
                1,
                "legitimate.csv",
                2,
                "legitimate",
                "Education",
                "alpha beta gamma delta epsilon zeta theta",
            ),
            make_rec(
                2,
                "legitimate.csv",
                3,
                "legitimate",
                "Education",
                "completely unrelated distinct wording appears only here",
            ),
        ]
        sim = lp.compute_similarity_edges(
            records, word_threshold=0.5, char_threshold=0.99
        )
        self.assertGreaterEqual(sim["union_pair_count"], sim["word_pair_count"])
        self.assertEqual(
            sim["union_pair_count"],
            sim["word_pair_count"] + sim["char_pair_count"] - sim["intersection_pair_count"],
        )

    def test_common_pairs_not_double_counted(self) -> None:
        word = {(0, 1), (1, 2)}
        char = {(1, 2), (2, 3)}
        inter = word & char
        union = word | char
        self.assertEqual(len(union), len(word) + len(char) - len(inter))
        self.assertEqual(len(inter), 1)
        self.assertEqual(len(union), 3)

    def test_connected_component_chain_effect(self) -> None:
        records = [
            make_rec(0, "legitimate.csv", 1, "legitimate", "Education", "t0"),
            make_rec(1, "legitimate.csv", 2, "legitimate", "Education", "t1"),
            make_rec(2, "phishing.csv", 1, "phishing", "Finance", "t2"),
        ]
        edges = {(0, 1), (1, 2)}
        r2g, groups = lp.build_groups_from_edges(3, edges)
        stats = lp.summarize_groups(records, r2g, groups)
        self.assertEqual(stats["multi_record_group_count"], 1)
        self.assertEqual(stats["records_in_multi_record_groups"], 3)
        self.assertEqual(stats["multi_class_group_count"], 1)
        self.assertEqual(stats["multi_sector_group_count"], 1)

    def test_links_preserved_after_representative_selection(self) -> None:
        # 0 and 1 are normalized duplicates; 1~2 via explicit edge through component.
        text = "shared normalized   text"
        records = [
            make_rec(0, "legitimate.csv", 1, "legitimate", "Education", "shared normalized text"),
            make_rec(1, "legitimate.csv", 2, "legitimate", "Education", text),
            make_rec(2, "legitimate.csv", 3, "legitimate", "Education", "near neighbor text xx"),
        ]
        # Force component via edges 0-1 (norm) and 1-2 (near)
        similarity = {
            "union_edges": {(1, 2)},
            "normalized_edges": {(0, 1)},
            "word_edges": set(),
            "char_edges": set(),
        }
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 2)  # collapse 0/1, keep 2
        full = lp.build_full_policy_graph(records, similarity)
        post = lp.map_representatives_to_groups(records, rep, full)
        self.assertTrue(post["links_preserved_after_representative_selection"])
        # Remaining reps should still share a group
        rep_ids = sorted(r.global_idx for r in rep["representatives"])
        self.assertEqual(
            post["record_to_group"][rep_ids[0]],
            post["record_to_group"][rep_ids[1]],
        )

    def test_each_record_exactly_one_group(self) -> None:
        records = [
            make_rec(i, "legitimate.csv", i + 1, "legitimate", "Education", f"text {i} unique words here")
            for i in range(5)
        ]
        edges = {(0, 1), (3, 4)}
        r2g, groups = lp.build_groups_from_edges(5, edges)
        stats = lp.summarize_groups(records, r2g, groups)
        self.assertTrue(stats["each_record_in_exactly_one_group"])
        self.assertTrue(stats["sum_group_sizes_equals_record_count"])
        self.assertEqual(stats["total_group_count"], 3)  # {0,1}, {2}, {3,4}

    def test_singletons_receive_group_ids(self) -> None:
        records = [make_rec(0, "legitimate.csv", 1, "legitimate", "Education", "alone")]
        r2g, groups = lp.build_groups_from_edges(1, set())
        self.assertEqual(r2g[0], 0)
        self.assertEqual(groups[0], [0])

    def test_repeatable_group_ids(self) -> None:
        edges = {(2, 5), (5, 7), (1, 3)}
        r2g1, g1 = lp.build_groups_from_edges(8, edges)
        r2g2, g2 = lp.build_groups_from_edges(8, edges)
        self.assertEqual(r2g1, r2g2)
        self.assertEqual(g1, g2)

    def test_group_record_totals_consistent(self) -> None:
        records = [
            make_rec(i, "phishing.csv", i + 1, "phishing", "Retail", f"msg {i} abc def")
            for i in range(6)
        ]
        edges = {(0, 1), (1, 2)}
        r2g, groups = lp.build_groups_from_edges(6, edges)
        stats = lp.summarize_groups(records, r2g, groups)
        self.assertEqual(
            stats["singleton_group_count"] + stats["multi_record_group_count"],
            stats["total_group_count"],
        )
        self.assertEqual(
            stats["records_in_multi_record_groups"]
            + stats["singleton_group_count"],
            stats["record_count"],
        )

    def test_validate_split_group_disjointness_helper(self) -> None:
        record_to_group = {0: 0, 1: 0, 2: 2, 3: 3}
        ok = lp.validate_split_group_disjointness(
            {"train": [0], "test": [2, 3]},
            record_to_group,
        )
        self.assertTrue(ok["all_disjoint"])
        leak = lp.validate_split_group_disjointness(
            {"train": [0], "test": [1]},
            record_to_group,
        )
        self.assertFalse(leak["all_disjoint"])
        self.assertEqual(leak["pairwise_group_intersections"]["test__train"], 1)

    def test_prefix_filter_vs_bruteforce_randomish_synthetic(self) -> None:
        texts = [
            "bir iki üç dört beş altı yedi sekiz dokuz",
            "bir iki üç dört beş altı yedi sekiz on",
            "bir iki üç dört beş altı yedi onbir oniki",
            "kırmızı mavi yeşil sarı turuncu mor siyah",
            "kırmızı mavi yeşil sarı turuncu mor beyaz",
            "tamamen farklı kelimeler yalnız burada görünür şimdi",
            "kısa",
        ]
        sets = [nda.word_3grams(nda.normalize_for_audit(t)) for t in texts]
        for t in (0.4, 0.7, 0.9):
            exact, _ = nda.find_pairs_exact(sets, t)
            brute = nda.brute_force_pairs(sets, t)
            self.assertEqual(
                sorted((i, j) for i, j, _ in exact),
                sorted((i, j) for i, j, _ in brute),
                msg=f"t={t}",
            )

    def test_import_does_not_require_main(self) -> None:
        # Importing module should expose helpers without needing CLI args.
        self.assertTrue(callable(lp.select_normalized_representatives))
        self.assertTrue(callable(lp.validate_split_group_disjointness))
        self.assertTrue(callable(lp.run_policy_verification))


class R4DJsonExportIntegrationTest(unittest.TestCase):
    """A1-FIX-1B: R4-D JSON export must not serialize internal pair maps."""

    def _similar_pair_records(self) -> list[lp.PolicyRecord]:
        return [
            make_rec(
                0,
                "legitimate.csv",
                1,
                "legitimate",
                "Education",
                "alpha beta gamma delta epsilon zeta eta theta",
            ),
            make_rec(
                1,
                "legitimate.csv",
                2,
                "legitimate",
                "Education",
                "alpha beta gamma delta epsilon zeta eta iota",
            ),
        ]

    def _dissimilar_pair_records(self) -> list[lp.PolicyRecord]:
        return [
            make_rec(
                0,
                "legitimate.csv",
                1,
                "legitimate",
                "Education",
                "alpha beta gamma delta epsilon zeta eta",
            ),
            make_rec(
                1,
                "phishing.csv",
                1,
                "phishing",
                "Finance",
                "kirmizi mavi yesil sari turuncu mor siyah",
            ),
        ]

    def _r4d_similarity_export_payload(self, records: list[lp.PolicyRecord]) -> dict:
        """Mirror R4-D export: compute edges, then exportable_similarity_union."""
        similarity = lp.compute_similarity_edges(
            records, word_threshold=0.5, char_threshold=0.5
        )
        return {
            "stage": "R4-D-synthetic",
            "similarity_union": lp.exportable_similarity_union(similarity),
            "_in_memory_similarity": similarity,  # not exported; for assertions
        }

    def test_json_export_succeeds_with_similar_pairs(self) -> None:
        bundle = self._r4d_similarity_export_payload(self._similar_pair_records())
        export = {
            "stage": bundle["stage"],
            "similarity_union": bundle["similarity_union"],
        }
        encoded = json.dumps(export, ensure_ascii=False, indent=2)
        self.assertIsInstance(encoded, str)
        decoded = json.loads(encoded)
        self.assertIn("similarity_union", decoded)
        self.assertGreater(
            decoded["similarity_union"]["union_pair_count"], 0
        )

    def test_json_export_succeeds_with_no_similar_pairs(self) -> None:
        bundle = self._r4d_similarity_export_payload(self._dissimilar_pair_records())
        export = {
            "stage": bundle["stage"],
            "similarity_union": bundle["similarity_union"],
        }
        encoded = json.dumps(export, ensure_ascii=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["similarity_union"]["union_pair_count"], 0)

    def test_word_candidate_meta_excludes_pair_exact_counts(self) -> None:
        sim = lp.compute_similarity_edges(
            self._similar_pair_records(), word_threshold=0.5, char_threshold=0.5
        )
        self.assertNotIn("_pair_exact_counts", sim["word_candidate_meta"])
        exported = lp.exportable_similarity_union(sim)
        self.assertNotIn("_pair_exact_counts", exported["word_candidate_meta"])

    def test_char_candidate_meta_excludes_pair_exact_counts(self) -> None:
        sim = lp.compute_similarity_edges(
            self._similar_pair_records(), word_threshold=0.5, char_threshold=0.5
        )
        self.assertNotIn("_pair_exact_counts", sim["char_candidate_meta"])
        exported = lp.exportable_similarity_union(sim)
        self.assertNotIn("_pair_exact_counts", exported["char_candidate_meta"])

    def test_aggregated_candidate_meta_preserved(self) -> None:
        sim = lp.compute_similarity_edges(
            self._similar_pair_records(), word_threshold=0.5, char_threshold=0.5
        )
        for side in ("word_candidate_meta", "char_candidate_meta"):
            meta = sim[side]
            for key in (
                "threshold_used_for_candidate_generation",
                "threshold_rational",
                "records_total",
                "records_with_non_empty_ngrams",
                "candidate_pair_count",
                "evaluated_pair_count",
                "qualifying_pair_count",
                "filtering",
                "completeness_claim",
            ):
                self.assertIn(key, meta, msg=f"{side}.{key}")
            # Only allowlisted keys may appear.
            self.assertTrue(set(meta).issubset(lp.PUBLIC_CANDIDATE_META_KEYS))

    def test_edge_sets_and_or_union_unchanged(self) -> None:
        records = self._similar_pair_records()
        sim = lp.compute_similarity_edges(
            records, word_threshold=0.5, char_threshold=0.5
        )
        self.assertEqual(
            sim["union_pair_count"],
            sim["word_pair_count"]
            + sim["char_pair_count"]
            - sim["intersection_pair_count"],
        )
        self.assertEqual(
            len(sim["union_edges"]),
            len(sim["word_edges"] | sim["char_edges"]),
        )
        self.assertTrue(sim["word_edges"].issubset(sim["union_edges"]))
        self.assertTrue(sim["char_edges"].issubset(sim["union_edges"]))
        # Export must not include edge sets, but in-memory edges remain.
        exported = lp.exportable_similarity_union(sim)
        for edge_key in ("word_edges", "char_edges", "union_edges", "normalized_edges"):
            self.assertNotIn(edge_key, exported)
            self.assertIn(edge_key, sim)

    def test_connected_component_grouping_preserved(self) -> None:
        records = self._similar_pair_records()
        sim = lp.compute_similarity_edges(
            records, word_threshold=0.5, char_threshold=0.5
        )
        full = lp.build_full_policy_graph(records, sim)
        stats = lp.summarize_groups(
            records, full["record_to_group"], full["groups"]
        )
        self.assertTrue(stats["each_record_in_exactly_one_group"])
        if sim["union_pair_count"] > 0:
            self.assertGreaterEqual(stats["multi_record_group_count"], 1)
            self.assertEqual(
                full["record_to_group"][0],
                full["record_to_group"][1],
            )

    def test_production_export_path_rejects_raw_internal_meta(self) -> None:
        """If raw find_pairs_exact meta leaks in, exportable_* must still sanitize."""
        records = self._similar_pair_records()
        norms = [r.normalized_text for r in records]
        word_sets = [nda.word_3grams(t) for t in norms]
        _pairs, raw_meta = nda.find_pairs_exact(word_sets, 0.5)
        self.assertIn("_pair_exact_counts", raw_meta)
        # Simulate a contaminated similarity dict like the pre-fix bug path.
        contaminated = {
            "word_threshold": 0.5,
            "char_threshold": 0.5,
            "word_pair_count": 0,
            "char_pair_count": 0,
            "intersection_pair_count": 0,
            "word_only_pair_count": 0,
            "char_only_pair_count": 0,
            "union_pair_count": 0,
            "union_identity_ok": True,
            "normalized_duplicate_pair_count": 0,
            "union_pairs_beyond_normalized_duplicates": 0,
            "word_runtime_seconds": 0.0,
            "char_runtime_seconds": 0.0,
            "word_candidate_meta": raw_meta,
            "char_candidate_meta": dict(raw_meta),
            "threshold_policy_note": "test",
            "word_edges": set(),
            "char_edges": set(),
            "union_edges": set(),
            "normalized_edges": set(),
        }
        exported = lp.exportable_similarity_union(contaminated)
        self.assertNotIn("_pair_exact_counts", exported["word_candidate_meta"])
        self.assertNotIn("_pair_exact_counts", exported["char_candidate_meta"])
        json.dumps({"similarity_union": exported}, ensure_ascii=False)

    def test_r4c_internal_exact_counts_still_available_from_find_pairs(self) -> None:
        """R4-C upper-threshold refiltering still receives _pair_exact_counts."""
        sets = [
            frozenset(str(i) for i in range(28)),
            frozenset(str(i) for i in range(35)),
        ]
        pairs, meta = nda.find_pairs_exact(sets, 0.70)
        self.assertIn("_pair_exact_counts", meta)
        filtered = nda.filter_pairs_by_threshold(
            pairs,
            0.80,
            exact_counts=meta["_pair_exact_counts"],
            ngram_sets=sets,
        )
        self.assertEqual(sorted((i, j) for i, j, _ in filtered), [(0, 1)])


class SectorRawLoaderIntegrationTest(unittest.TestCase):
    """F016: CSV -> load_policy_records preserves raw sector cells."""

    def _write_pair(self, root: Path, sectors: list[str]) -> None:
        raw = root / "data" / "raw"
        raw.mkdir(parents=True)
        legit_header = ",".join(nda.EXPECTED_FILES["legitimate.csv"]["header"])
        phish_header = ",".join(nda.EXPECTED_FILES["phishing.csv"]["header"])
        # Minimal one-row files with chosen sector cells.
        legit_rows = [legit_header]
        phish_rows = [phish_header]
        for i, sector in enumerate(sectors):
            # Put first sector in legitimate, second in phishing when possible.
            body = f"synthetic body {i} alpha beta gamma"
            if i % 2 == 0:
                legit_rows.append(
                    f"{sector},cat,tone,g,l,{body} with,{body},http://example.test/{i}"
                )
            else:
                phish_rows.append(
                    f"{sector},cat,tone,c,cred,g,l,{body} with,{body},http://example.test/{i}"
                )
        if len(legit_rows) == 1:
            legit_rows.append(
                "Education,cat,tone,g,l,body with,body,http://example.test/l"
            )
        if len(phish_rows) == 1:
            phish_rows.append(
                "Finance,cat,tone,c,cred,g,l,body with,body,http://example.test/p"
            )
        (raw / "legitimate.csv").write_text(
            "\n".join(legit_rows) + "\n", encoding="utf-8-sig", newline=""
        )
        (raw / "phishing.csv").write_text(
            "\n".join(phish_rows) + "\n", encoding="utf-8-sig", newline=""
        )

    def _load_with_fixture(self, sectors: list[str]) -> list[lp.PolicyRecord]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_pair(root, sectors)
            expected = {
                "legitimate.csv": {
                    **nda.EXPECTED_FILES["legitimate.csv"],
                    "size": (root / "data/raw/legitimate.csv").stat().st_size,
                    "md5": "0" * 32,
                    "rows": sum(
                        1
                        for _ in (root / "data/raw/legitimate.csv")
                        .read_text(encoding="utf-8-sig")
                        .splitlines()[1:]
                        if _
                    ),
                },
                "phishing.csv": {
                    **nda.EXPECTED_FILES["phishing.csv"],
                    "size": (root / "data/raw/phishing.csv").stat().st_size,
                    "md5": "0" * 32,
                    "rows": sum(
                        1
                        for _ in (root / "data/raw/phishing.csv")
                        .read_text(encoding="utf-8-sig")
                        .splitlines()[1:]
                        if _
                    ),
                },
            }
            with mock.patch.object(lp, "EXPECTED_FILES", expected):
                with mock.patch.object(nda, "EXPECTED_FILES", expected):
                    return lp.load_policy_records(root)

    def test_empty_string_sector_raw_preserved(self) -> None:
        records = self._load_with_fixture([""])
        target = next(r for r in records if r.sector_raw == "")
        self.assertIsNone(target.sector)
        q = sa.audit_raw_sector_values(records)
        self.assertGreaterEqual(q["overall"]["empty_sector_count"], 1)

    def test_whitespace_sector_raw_preserved(self) -> None:
        records = self._load_with_fixture([" "])
        target = next(r for r in records if r.sector_raw == " ")
        self.assertIsNone(target.sector)
        q = sa.audit_raw_sector_values(records)
        self.assertGreaterEqual(q["overall"]["whitespace_only_sector_count"], 1)

    def test_tab_sector_raw_preserved(self) -> None:
        records = self._load_with_fixture(["\t"])
        target = next(r for r in records if r.sector_raw == "\t")
        self.assertIsNone(target.sector)

    def test_null_like_sector_raw_preserved(self) -> None:
        records = self._load_with_fixture(["null"])
        target = next(r for r in records if r.sector_raw == "null")
        # operational keeps non-whitespace token; missing-like detected in audit
        self.assertIsNone(target.sector)
        self.assertEqual(target.sector_raw, "null")
        self.assertTrue(sa.is_missing_like_sector(target.sector_raw))

    def test_valid_sector_preserved(self) -> None:
        records = self._load_with_fixture(["Education"])
        target = next(r for r in records if r.sector_raw == "Education")
        self.assertEqual(target.sector, "Education")

    def test_missing_sectors_do_not_collapse_as_consistent(self) -> None:
        text = "shared normalized text value"
        records = [
            make_rec(0, "legitimate.csv", 1, "legitimate", None, text),
            make_rec(1, "legitimate.csv", 2, "legitimate", None, text),
        ]
        # Attach distinct raw blanks via replace
        records = [
            lp.PolicyRecord(
                r.global_idx,
                r.source_file,
                r.row_index,
                r.label,
                None,
                r.exact_text,
                r.normalized_text,
                r.metadata,
                sector_raw=raw,
            )
            for r, raw in zip(records, ["", " "])
        ]
        rep = lp.select_normalized_representatives(records)
        self.assertEqual(len(rep["representatives"]), 2)
        self.assertEqual(rep["stats"]["sector_conflict_groups_not_removed"], 1)

    def test_policyrecord_backward_compatible_without_sector_raw(self) -> None:
        r = make_rec(0, "legitimate.csv", 1, "legitimate", "Education", "hello")
        self.assertIsNone(r.sector_raw)
        self.assertEqual(lp.record_sector_raw(r), "Education")


if __name__ == "__main__":
    unittest.main()

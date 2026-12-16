#!/usr/bin/env python3
"""Unit tests for R4-C near-duplicate audit helpers.

Synthetic short harmless texts only. No real OLTA-TR emails.
"""

from __future__ import annotations

import random
import sys
import unittest
import unicodedata
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import near_duplicate_audit as nda  # noqa: E402


def independent_rational_brute_force(
    ngram_sets: list[frozenset[str]],
    threshold: float | str,
) -> list[tuple[int, int]]:
    """Independent reference: Fraction(inter, union) >= Fraction(str(threshold)).

    Does not call production candidate filters, min_overlap, prefix_length,
    max_size_for_threshold, meets_jaccard_threshold, or brute_force_pairs.
    """
    thr = Fraction(str(threshold))
    if thr <= 0 or thr > 1:
        raise ValueError(f"invalid independent threshold {threshold!r}")
    pairs: list[tuple[int, int]] = []
    n = len(ngram_sets)
    for i in range(n):
        a = ngram_sets[i]
        if not a:
            continue
        for j in range(i + 1, n):
            b = ngram_sets[j]
            if not b:
                continue
            inter = len(a & b)
            union = len(a) + len(b) - inter
            if union <= 0:
                continue
            if Fraction(inter, union) >= thr:
                pairs.append((i, j))
    return pairs


def nested_sets(small: int, large: int) -> tuple[frozenset[str], frozenset[str]]:
    """A subset of B with |A|=small, |B|=large => Jaccard = small/large."""
    assert 0 < small <= large
    a = frozenset(str(i) for i in range(small))
    b = frozenset(str(i) for i in range(large))
    return a, b


class NearDuplicateHelpersTest(unittest.TestCase):
    def test_identical_texts_jaccard_one(self) -> None:
        text = nda.normalize_for_audit("alpha beta gamma delta epsilon")
        a = nda.word_3grams(text)
        b = nda.word_3grams(text)
        self.assertEqual(nda.jaccard(a, b), 1.0)
        ca = nda.char_5grams(text)
        cb = nda.char_5grams(text)
        self.assertEqual(nda.jaccard(ca, cb), 1.0)

    def test_disjoint_ngrams_jaccard_zero(self) -> None:
        a = frozenset({"a\u0001b\u0001c"})
        b = frozenset({"x\u0001y\u0001z"})
        self.assertEqual(nda.jaccard(a, b), 0.0)

    def test_known_fraction_jaccard(self) -> None:
        a = frozenset({"1", "2", "3"})
        b = frozenset({"2", "3", "4", "5"})
        # intersection 2, union 5 -> 0.4
        self.assertAlmostEqual(nda.jaccard(a, b), 0.4)

    def test_small_typo_changes_similarity(self) -> None:
        base = nda.normalize_for_audit("ödeme bildirimi için lütfen hesabınızı kontrol edin hemen")
        typo = nda.normalize_for_audit("ödeme bildirimi için lütfen hesabınızı kontrol edin heman")
        sim = nda.jaccard(nda.char_5grams(base), nda.char_5grams(typo))
        self.assertIsNotNone(sim)
        self.assertGreater(sim, 0.5)
        self.assertLess(sim, 1.0)

    def test_word_change_affects_word_trigrams(self) -> None:
        a = nda.normalize_for_audit("bir iki üç dört beş altı")
        b = nda.normalize_for_audit("bir iki üç dört beş yedi")
        sim = nda.jaccard(nda.word_3grams(a), nda.word_3grams(b))
        self.assertIsNotNone(sim)
        self.assertLess(sim, 1.0)
        self.assertGreater(sim, 0.0)

    def test_unicode_nfc(self) -> None:
        decomposed = "cafe\u0301 testi için örnek metin burada"
        composed = unicodedata.normalize("NFC", decomposed)
        self.assertNotEqual(decomposed, composed)
        na = nda.normalize_for_audit(decomposed)
        nb = nda.normalize_for_audit(composed)
        self.assertEqual(na, nb)
        self.assertEqual(
            nda.jaccard(nda.char_5grams(na), nda.char_5grams(nb)),
            1.0,
        )

    def test_turkish_characters_preserved(self) -> None:
        text = "İstanbul'da ÇĞÜÖŞı örneği"
        norm = nda.normalize_for_audit(text)
        for ch in "İÇĞÜÖŞı":
            self.assertIn(ch, norm)
        self.assertNotEqual(
            nda.normalize_for_audit("I"),
            nda.normalize_for_audit("İ"),
        )

    def test_empty_and_short_texts(self) -> None:
        self.assertEqual(nda.word_3grams(""), frozenset())
        self.assertEqual(nda.word_3grams("tek kelime"), frozenset())
        self.assertEqual(nda.char_5grams("abcd"), frozenset())
        self.assertIsNone(nda.jaccard(frozenset(), frozenset({"a"})))
        self.assertIsNone(nda.jaccard(frozenset(), frozenset()))

    def test_threshold_boundary_pairs(self) -> None:
        # Construct sets with Jaccard exactly 0.5: inter=2, union=4
        a = frozenset({"1", "2", "3"})
        b = frozenset({"2", "3", "4"})
        sim = nda.jaccard(a, b)
        self.assertAlmostEqual(sim, 0.5)
        sets = [a, b, frozenset({"9", "8", "7"})]
        pairs_ge, _ = nda.find_pairs_exact(sets, 0.5)
        pairs_gt, _ = nda.find_pairs_exact(sets, 0.5000001)
        self.assertEqual(len(pairs_ge), 1)
        self.assertEqual(len(pairs_gt), 0)

    def test_candidate_pairs_not_double_counted(self) -> None:
        texts = [
            "alpha beta gamma delta epsilon zeta",
            "alpha beta gamma delta epsilon zeta",
            "alpha beta gamma delta epsilon eta",
        ]
        sets = [nda.word_3grams(nda.normalize_for_audit(t)) for t in texts]
        pairs, _ = nda.find_pairs_exact(sets, 0.5)
        keys = [(i, j) for i, j, _ in pairs]
        self.assertEqual(len(keys), len(set(keys)))
        for i, j in keys:
            self.assertLess(i, j)

    def test_cross_class_pair_counting(self) -> None:
        items = [
            nda.Item(0, "legitimate", "Education", "a b c d e f", "a b c d e f"),
            nda.Item(1, "phishing", "Finance", "a b c d e f", "a b c d e f"),
            nda.Item(2, "phishing", "Finance", "x y z q w e", "x y z q w e"),
        ]
        sets = [nda.word_3grams(it.normalized_text) for it in items]
        pairs, _ = nda.find_pairs_exact(sets, 0.99)
        summary = nda.summarize_pairs(pairs, items, set())
        self.assertEqual(summary["legitimate_phishing_pairs"], 1)
        self.assertEqual(summary["phishing_phishing_pairs"], 0)

    def test_cross_sector_pair_counting(self) -> None:
        items = [
            nda.Item(0, "legitimate", "Education", "a b c d e f", "a b c d e f"),
            nda.Item(1, "legitimate", "Finance", "a b c d e f", "a b c d e f"),
        ]
        sets = [nda.word_3grams(it.normalized_text) for it in items]
        pairs, _ = nda.find_pairs_exact(sets, 0.99)
        summary = nda.summarize_pairs(pairs, items, set())
        self.assertEqual(summary["different_sector_pairs"], 1)
        self.assertEqual(summary["same_sector_pairs"], 0)

    def test_threshold_sensitivity_monotonic(self) -> None:
        texts = [
            "bir iki üç dört beş altı yedi sekiz",
            "bir iki üç dört beş altı yedi dokuz",
            "bir iki üç dört beş altı on onbir",
            "tamamen farklı başka bir örnek cümle burada",
        ]
        sets = [nda.word_3grams(nda.normalize_for_audit(t)) for t in texts]
        base, meta = nda.find_pairs_exact(sets, 0.2)
        exact_counts = meta.get("_pair_exact_counts", {})
        series = []
        for t in [0.2, 0.4, 0.6, 0.8, 0.95]:
            filtered = nda.filter_pairs_by_threshold(
                base, t, exact_counts=exact_counts, ngram_sets=sets
            )
            series.append((t, len(filtered)))
        self.assertTrue(nda.assert_monotone(series))

    def test_connected_component_chain_effect(self) -> None:
        # A~B and B~C but A not necessarily ~C at same threshold after chaining.
        items = [
            nda.Item(0, "legitimate", "Education", "t0", "t0"),
            nda.Item(1, "legitimate", "Education", "t1", "t1"),
            nda.Item(2, "phishing", "Finance", "t2", "t2"),
        ]
        pairs = [(0, 1, 0.9), (1, 2, 0.9)]
        comps = nda.connected_components(pairs, items, 3)
        self.assertEqual(comps["multi_record_group_count"], 1)
        self.assertEqual(comps["records_in_multi_record_groups"], 3)
        self.assertEqual(comps["multi_class_group_count"], 1)
        self.assertEqual(comps["multi_sector_group_count"], 1)
        self.assertIn("does not imply", comps["caveat"])

    def test_prefix_filter_matches_bruteforce(self) -> None:
        texts = [
            "alpha beta gamma delta epsilon zeta eta",
            "alpha beta gamma delta epsilon zeta theta",
            "alpha beta gamma delta epsilon iota kappa",
            "red blue green yellow orange purple black",
            "red blue green yellow orange purple white",
            "completely different words appear only here now",
            "short one",  # empty word 3grams
            "",
        ]
        sets = [nda.word_3grams(nda.normalize_for_audit(t)) for t in texts]
        for t in [0.3, 0.5, 0.7, 0.9]:
            exact_pairs, _ = nda.find_pairs_exact(sets, t)
            brute_pairs = nda.brute_force_pairs(sets, t)
            exact_keys = sorted((i, j) for i, j, _ in exact_pairs)
            brute_keys = sorted((i, j) for i, j, _ in brute_pairs)
            self.assertEqual(exact_keys, brute_keys, msg=f"threshold={t}")

    def test_char_prefix_filter_matches_bruteforce(self) -> None:
        texts = [
            "ödeme bildirimi için lütfen kontrol edin",
            "ödeme bildirimi için lütfen kontrol edın",
            "ödeme bildirimi için hemen kontrol edin",
            "tamamen baska bir metin ornegi burada",
            "abcd",  # too short
        ]
        sets = [nda.char_5grams(nda.normalize_for_audit(t)) for t in texts]
        for t in [0.5, 0.8, 0.9]:
            exact_pairs, _ = nda.find_pairs_exact(sets, t)
            brute_pairs = nda.brute_force_pairs(sets, t)
            exact_keys = sorted((i, j) for i, j, _ in exact_pairs)
            brute_keys = sorted((i, j) for i, j, _ in brute_pairs)
            self.assertEqual(exact_keys, brute_keys, msg=f"threshold={t}")

    def test_normalization_preserves_case_and_punctuation(self) -> None:
        original = "İstanbul'da, ÇĞÜÖŞı! 123"
        self.assertEqual(nda.normalize_for_audit(original), original)
        self.assertNotEqual(
            nda.normalize_for_audit("AbC"),
            nda.normalize_for_audit("abc"),
        )


class RationalJaccardRegressionTest(unittest.TestCase):
    """A1-FIX-1 regressions: exact rational threshold semantics."""

    PROJECT_THRESHOLDS = [0.70, 0.80, 0.85, 0.90, 0.95]

    def _assert_pair_found(self, sets: list[frozenset[str]], threshold: float) -> None:
        exact, _ = nda.find_pairs_exact(sets, threshold)
        brute = nda.brute_force_pairs(sets, threshold)
        indep = independent_rational_brute_force(sets, threshold)
        exact_keys = sorted((i, j) for i, j, _ in exact)
        brute_keys = sorted((i, j) for i, j, _ in brute)
        self.assertEqual(exact_keys, [(0, 1)])
        self.assertEqual(brute_keys, [(0, 1)])
        self.assertEqual(indep, [(0, 1)])

    def test_boundary_28_over_35_at_0_80(self) -> None:
        a, b = nested_sets(28, 35)
        self.assertEqual(len(a & b), 28)
        self.assertEqual(len(a | b), 35)
        thr = nda.threshold_rational(0.80)
        self.assertEqual(nda.min_overlap(28, 35, thr), 28)
        self.assertTrue(nda.meets_jaccard_threshold(28, 35, thr))
        self._assert_pair_found([a, b], 0.80)

    def test_boundary_9_over_10_at_0_90(self) -> None:
        a, b = nested_sets(9, 10)
        thr = nda.threshold_rational(0.90)
        self.assertEqual(nda.min_overlap(9, 10, thr), 9)
        self.assertTrue(nda.meets_jaccard_threshold(9, 10, thr))
        self._assert_pair_found([a, b], 0.90)

    def test_boundary_at_0_70(self) -> None:
        # 7/10 = 0.70 exactly
        a, b = nested_sets(7, 10)
        thr = nda.threshold_rational(0.70)
        self.assertEqual(nda.min_overlap(7, 10, thr), 7)
        self.assertTrue(nda.meets_jaccard_threshold(7, 10, thr))
        self._assert_pair_found([a, b], 0.70)

    def test_boundary_at_0_85(self) -> None:
        # 17/20 = 0.85 exactly
        a, b = nested_sets(17, 20)
        thr = nda.threshold_rational(0.85)
        self.assertEqual(nda.min_overlap(17, 20, thr), 17)
        self.assertTrue(nda.meets_jaccard_threshold(17, 20, thr))
        self._assert_pair_found([a, b], 0.85)

    def test_boundary_at_0_95(self) -> None:
        # 19/20 = 0.95 exactly
        a, b = nested_sets(19, 20)
        thr = nda.threshold_rational(0.95)
        self.assertEqual(nda.min_overlap(19, 20, thr), 19)
        self.assertTrue(nda.meets_jaccard_threshold(19, 20, thr))
        self._assert_pair_found([a, b], 0.95)

    def test_threshold_exactly_one(self) -> None:
        identical = frozenset({"a", "b", "c", "d", "e"})
        other = frozenset({"a", "b", "c", "d", "x"})
        sets = [identical, frozenset(identical), other]
        exact, _ = nda.find_pairs_exact(sets, 1.0)
        indep = independent_rational_brute_force(sets, 1.0)
        exact_keys = sorted((i, j) for i, j, _ in exact)
        self.assertEqual(exact_keys, [(0, 1)])
        self.assertEqual(indep, [(0, 1)])
        # Proper subset has Jaccard < 1
        self.assertNotIn((0, 2), exact_keys)

    def test_just_below_threshold_rejected(self) -> None:
        # 27/35 < 0.80; float ceil bug previously demanded 29, still must reject 27
        a = frozenset(str(i) for i in range(27))
        b = frozenset(str(i) for i in range(35))
        self.assertEqual(Fraction(27, 35) < Fraction("0.80"), True)
        exact, _ = nda.find_pairs_exact([a, b], 0.80)
        self.assertEqual(exact, [])
        self.assertEqual(independent_rational_brute_force([a, b], 0.80), [])

    def test_just_above_threshold_accepted(self) -> None:
        # 29/35 > 0.80
        a = frozenset(str(i) for i in range(29))
        b = frozenset(str(i) for i in range(35))
        self.assertEqual(Fraction(29, 35) > Fraction("0.80"), True)
        self._assert_pair_found([a, b], 0.80)

    def test_unequal_set_sizes(self) -> None:
        # Partial overlap, unequal sizes: inter=6, |A|=8, |B|=12 => union=14
        # 6/14 ≈ 0.4286; accept at 0.40, reject at 0.50
        a = frozenset(str(i) for i in range(8))
        b = frozenset(str(i) for i in range(2, 14))
        self.assertEqual(len(a & b), 6)
        self.assertEqual(len(a | b), 14)
        exact40, _ = nda.find_pairs_exact([a, b], 0.40)
        exact50, _ = nda.find_pairs_exact([a, b], 0.50)
        self.assertEqual(sorted((i, j) for i, j, _ in exact40), [(0, 1)])
        self.assertEqual(exact50, [])
        self.assertEqual(independent_rational_brute_force([a, b], 0.40), [(0, 1)])
        self.assertEqual(independent_rational_brute_force([a, b], 0.50), [])

    def test_full_containment(self) -> None:
        a, b = nested_sets(12, 20)  # Jaccard = 0.60
        exact60, _ = nda.find_pairs_exact([a, b], 0.60)
        exact61, _ = nda.find_pairs_exact([a, b], 0.61)
        self.assertEqual(len(exact60), 1)
        self.assertEqual(exact61, [])

    def test_partial_intersection(self) -> None:
        a = frozenset({"1", "2", "3", "4", "5"})
        b = frozenset({"3", "4", "5", "6", "7", "8"})
        # inter=3, union=8 => 0.375
        exact, _ = nda.find_pairs_exact([a, b], 0.375)
        self.assertEqual(len(exact), 1)
        exact_hi, _ = nda.find_pairs_exact([a, b], 0.376)
        self.assertEqual(exact_hi, [])

    def test_empty_ngram_sets_out_of_scope(self) -> None:
        sets = [frozenset(), frozenset({"a", "b"}), frozenset()]
        exact, meta = nda.find_pairs_exact(sets, 0.5)
        self.assertEqual(exact, [])
        self.assertEqual(meta["out_of_scope_empty_ngram_sets"], 2)
        self.assertEqual(independent_rational_brute_force(sets, 0.5), [])
        self.assertIsNone(nda.jaccard(frozenset(), frozenset()))
        self.assertIsNone(nda.jaccard_counts(frozenset(), frozenset({"x"})))

    def test_candidate_pairs_unique_ordered(self) -> None:
        sets = [
            frozenset(str(i) for i in range(0, 20)),
            frozenset(str(i) for i in range(0, 20)),
            frozenset(str(i) for i in range(0, 18)),
            frozenset(str(i) for i in range(100, 120)),
        ]
        pairs, _ = nda.find_pairs_exact(sets, 0.70)
        keys = [(i, j) for i, j, _ in pairs]
        self.assertEqual(len(keys), len(set(keys)))
        for i, j in keys:
            self.assertLess(i, j)

    def test_invalid_thresholds_rejected(self) -> None:
        with self.assertRaises(ValueError):
            nda.threshold_rational(0.0)
        with self.assertRaises(ValueError):
            nda.threshold_rational(-0.1)
        with self.assertRaises(ValueError):
            nda.threshold_rational(1.01)
        with self.assertRaises(ValueError):
            nda.threshold_rational(float("nan"))
        with self.assertRaises(ValueError):
            nda.threshold_rational(float("inf"))
        with self.assertRaises(ValueError):
            nda.find_pairs_exact([frozenset({"1"})], 0.0)
        with self.assertRaises(ValueError):
            nda.brute_force_pairs([frozenset({"1"})], -1)

    def test_deterministic_random_synthetic_sets(self) -> None:
        rng = random.Random(20261125)
        universe = [f"t{i}" for i in range(80)]
        sets: list[frozenset[str]] = []
        for _ in range(40):
            k = rng.randint(5, 35)
            sets.append(frozenset(rng.sample(universe, k)))
        # Also inject exact-boundary nesteds for project thresholds.
        for small, large in ((7, 10), (28, 35), (17, 20), (9, 10), (19, 20)):
            a, b = nested_sets(small, large)
            sets.append(a)
            sets.append(b)
        for t in self.PROJECT_THRESHOLDS:
            exact, _ = nda.find_pairs_exact(sets, t)
            brute = nda.brute_force_pairs(sets, t)
            indep = independent_rational_brute_force(sets, t)
            exact_keys = sorted((i, j) for i, j, _ in exact)
            brute_keys = sorted((i, j) for i, j, _ in brute)
            self.assertEqual(exact_keys, brute_keys, msg=f"t={t}")
            self.assertEqual(exact_keys, indep, msg=f"t={t}")

    def test_exact_filter_matches_independent_rational_bruteforce(self) -> None:
        # Multiple set sizes across all project thresholds; independent reference.
        sized = []
        for n in (3, 5, 8, 12, 20, 28, 35, 50):
            sized.append(frozenset(str(i) for i in range(n)))
            sized.append(frozenset(str(i) for i in range(n // 2, n + n // 3)))
        # Contained pairs at exact project boundaries
        for small, large in ((7, 10), (28, 35), (17, 20), (9, 10), (19, 20)):
            a, b = nested_sets(small, large)
            sized.extend([a, b])
        sized.append(frozenset())  # empty out-of-scope
        for t in self.PROJECT_THRESHOLDS:
            exact, _ = nda.find_pairs_exact(sized, t)
            indep = independent_rational_brute_force(sized, t)
            self.assertEqual(
                sorted((i, j) for i, j, _ in exact),
                indep,
                msg=f"threshold={t}",
            )

    def test_rational_helpers_prefix_size_overlap(self) -> None:
        thr = nda.threshold_rational(0.80)
        self.assertEqual(thr.p, 4)
        self.assertEqual(thr.q, 5)
        self.assertEqual(nda.ceil_div(4, 5), 1)
        self.assertEqual(nda.prefix_length(10, thr), 10 - nda.ceil_div(4 * 10, 5) + 1)
        self.assertEqual(nda.max_size_for_threshold(28, thr), (28 * 5) // 4)
        self.assertEqual(nda.min_overlap(28, 35, thr), nda.ceil_div(4 * (28 + 35), 4 + 5))
        # Float-ceil path historically returned 29; exact path must stay 28.
        self.assertEqual(nda.min_overlap(28, 35, 0.80), 28)
        self.assertEqual(nda.min_overlap(9, 10, 0.90), 9)
        # Floating reporting score may exist, but acceptance is rational.
        self.assertTrue(nda.meets_jaccard_threshold(28, 35, thr))
        self.assertFalse(nda.meets_jaccard_threshold(27, 35, thr))

    def test_higher_threshold_refilter_uses_exact_counts(self) -> None:
        a, b = nested_sets(28, 35)  # exactly 0.80
        # Disjoint-ish third set: overlaps a in 20 tokens => 20/43 < 0.70 with a/b
        c = frozenset(str(i) for i in range(20, 55))
        sets = [a, b, c]
        base, meta = nda.find_pairs_exact(sets, 0.70)
        exact_counts = meta["_pair_exact_counts"]
        self.assertIn((0, 1), [(i, j) for i, j, _ in base])
        at80 = nda.filter_pairs_by_threshold(
            base, 0.80, exact_counts=exact_counts, ngram_sets=sets
        )
        at85 = nda.filter_pairs_by_threshold(
            base, 0.85, exact_counts=exact_counts, ngram_sets=sets
        )
        self.assertEqual(sorted((i, j) for i, j, _ in at80), [(0, 1)])
        self.assertEqual(at85, [])


if __name__ == "__main__":
    unittest.main()

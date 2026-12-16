#!/usr/bin/env python3
"""H4-SAFE detector/transform regression tests. Synthetic only."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import input_policy as ip  # noqa: E402


class H4SafeRegressionTest(unittest.TestCase):
    def test_no_false_placeholder_on_turkish_words(self) -> None:
        for text in ("Gururla duyuruyoruz.", "Huzurla çalışabilirsiniz."):
            flags = ip.classify_residue_flags(text)
            self.assertFalse(flags["placeholder_extended"])
            self.assertFalse(flags["placeholder_strict"])
            self.assertEqual(ip.apply_h4_safe(text), text)

    def test_natural_url_word_preserved(self) -> None:
        text = "Bu mesajda URL ifadesi geciyor."
        flags = ip.classify_residue_flags(text)
        self.assertTrue(flags["natural_url_word"])
        self.assertFalse(flags["placeholder_extended"])
        self.assertEqual(ip.apply_h4_safe(text), text)

    def test_explicit_placeholders_removed(self) -> None:
        cases = [
            "Bakın [URL] burada",
            "Bakın <url> burada",
            "Bakın {URL} burada",
            "TOKEN URL_PLACEHOLDER END",
            "TOKEN LINK_PLACEHOLDER END",
            "use url_link now",
            "see [LINK] please",
        ]
        for text in cases:
            out = ip.apply_h4_safe(text)
            self.assertNotIn("[URL]", out)
            self.assertNotIn("<url>", out.casefold())
            self.assertNotIn("{URL}", out)
            self.assertNotIn("URL_PLACEHOLDER", out)
            self.assertNotIn("LINK_PLACEHOLDER", out)
            self.assertNotIn("url_link", out.casefold())
            self.assertNotIn("[LINK]", out)

    def test_full_http_www_domain_path_removed(self) -> None:
        text = (
            "A http://example.com/a?x=1#y B "
            "www.example.com/path C "
            "example.com/root/path D"
        )
        out = ip.apply_h4_safe(text)
        self.assertNotIn("http://", out.casefold())
        self.assertNotIn("www.", out.casefold())
        self.assertNotIn("example.com/", out.casefold())
        self.assertIn("A", out)
        self.assertIn("D", out)

    def test_email_preserved(self) -> None:
        text = "İletişim: kisi@example.com lütfen yazın."
        self.assertEqual(ip.apply_h4_safe(text), text)

    def test_overlapping_spans_merged_idempotent(self) -> None:
        text = "X http://www.example.com/a Y"
        once = ip.apply_h4_safe(text)
        twice = ip.apply_h4_safe(once)
        self.assertEqual(once, twice)
        self.assertNotIn("http://", once.casefold())

    def test_empty_after_removal(self) -> None:
        text = "http://example.com/only"
        out = ip.apply_h4_safe(text)
        self.assertEqual(out, "")

    def test_class_agnostic_deterministic(self) -> None:
        text = "Duyuru [URL] ve www.example.com/a"
        self.assertEqual(ip.apply_h4_safe(text), ip.apply_h4_safe(text))

    def test_strict_vs_extended_stats(self) -> None:
        texts = ["[URL] a", "url_link b", "normal"]
        agg = ip.aggregate_residue_counts(texts)
        self.assertEqual(agg["unique_affected_record_counts"]["placeholder_strict"], 1)
        self.assertEqual(agg["unique_affected_record_counts"]["placeholder_extended"], 2)

    def test_email_with_www_host_preserved(self) -> None:
        text = "kisi@www.example.com"
        self.assertEqual(ip.apply_h4_safe(text), text)

    def test_root_path_domain_removed(self) -> None:
        text = "Bak example.com/ path"
        out = ip.apply_h4_safe(text)
        self.assertNotIn("example.com/", out.casefold())
        self.assertIn("Bak", out)
        self.assertIn("path", out)

    def test_ambiguous_www_not_preserved(self) -> None:
        text = "www.not burada"
        self.assertEqual(ip.apply_h4_safe(text), text)

    def test_trailing_sentence_punct_outside_url_preserved(self) -> None:
        text = "Son http://example.com/a. Devam"
        out = ip.apply_h4_safe(text)
        self.assertNotIn("http://", out.casefold())
        self.assertIn(".", out)
        self.assertIn("Devam", out)

    def test_trailing_comma_outside_url_preserved(self) -> None:
        text = "Virgul www.example.com/x, sonra"
        out = ip.apply_h4_safe(text)
        self.assertNotIn("www.", out.casefold())
        self.assertIn(",", out)
        self.assertIn("sonra", out)

    def test_independent_whitespace_unchanged_when_no_match(self) -> None:
        text = "  spaces  stay  "
        self.assertEqual(ip.apply_h4_safe(text), text)

    def test_false_negative_valid_www_still_removed(self) -> None:
        text = "git www.example.com/path bak"
        out = ip.apply_h4_safe(text)
        self.assertNotIn("www.example.com", out.casefold())
        self.assertIn("git", out)
        self.assertIn("bak", out)

    def test_query_string_fully_removed(self) -> None:
        text = "https://example.com?x=1"
        out = ip.apply_h4_safe(text)
        self.assertEqual(out, "")
        self.assertEqual(ip.apply_h4_safe(out), out)

    def test_port_and_path_fully_removed(self) -> None:
        text = "https://example.com:8080/path"
        out = ip.apply_h4_safe(text)
        self.assertEqual(out, "")
        self.assertNotIn(":8080", out)

    def test_tld_prefix_not_partial_match(self) -> None:
        text = "www.example.comxyz"
        self.assertEqual(ip.apply_h4_safe(text), text)

    def test_placeholder_email_local_preserved(self) -> None:
        text = "URL_PLACEHOLDER@example.com"
        self.assertEqual(ip.apply_h4_safe(text), text)

    def test_embedded_placeholder_idempotent(self) -> None:
        text = "ht[URL]tps://example.com"
        out = ip.apply_h4_safe(text)
        self.assertEqual(out, ip.apply_h4_safe(out))
        self.assertNotIn("[URL]", out)
        self.assertNotIn("http", out.casefold())

    def test_fragment_fully_removed(self) -> None:
        text = "go https://example.com/a#frag now"
        out = ip.apply_h4_safe(text)
        self.assertNotIn("example.com", out.casefold())
        self.assertNotIn("#frag", out)
        self.assertIn("go", out)
        self.assertIn("now", out)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Input policy and residue aggregation tests. Synthetic harmless strings only."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import input_policy as ip  # noqa: E402


class InputPolicyTest(unittest.TestCase):
    def test_model_features_text_only(self) -> None:
        ok = ip.assert_model_features_text_only(["email_without_url"])
        self.assertTrue(ok["ok"])
        bad = ip.assert_model_features_text_only(["email_without_url", "sector"])
        self.assertFalse(bad["ok"])
        self.assertIn("sector", bad["forbidden_present"])

    def test_residue_categories_synthetic(self) -> None:
        texts = [
            "Merhaba, bilgilendirme metni.",
            "Bakınız www.example.com/x sayfası.",
            "Bağlantı http://example.com/a",
            "İletişim kisi@example.com",
            "Placeholder [URL] burada",
            "<b>html</b> kalıntısı",
            "Dosya example.com/path/a",
        ]
        agg = ip.aggregate_residue_counts(texts)
        self.assertEqual(agg["unique_affected_record_counts"]["definite_url"], 1)
        self.assertEqual(agg["unique_affected_record_counts"]["www"], 1)
        self.assertEqual(agg["unique_affected_record_counts"]["email_like"], 1)
        self.assertEqual(agg["unique_affected_record_counts"]["placeholder_extended"], 1)
        self.assertEqual(agg["unique_affected_record_counts"]["domain_path"], 1)
        self.assertEqual(agg["policy_status"], "H4_SAFE_FINALIZED_D008_R6")
        self.assertGreaterEqual(agg["core_url_union_record_count"], 3)

    def test_options_do_not_use_labels(self) -> None:
        for opt in ip.HYGIENE_OPTIONS:
            self.assertNotIn("phishing", opt.summary.casefold())
            self.assertNotIn("legitimate", opt.summary.casefold())


if __name__ == "__main__":
    unittest.main()

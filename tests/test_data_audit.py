#!/usr/bin/env python3
"""Unit tests for R3 data_audit privacy and acceptance helpers.

Synthetic fixtures only. No real OLTA-TR emails/URLs.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import data_audit as da  # noqa: E402


def _write_csv(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    path.write_text(text, encoding=encoding, newline="")


class DataAuditPrivacyTest(unittest.TestCase):
    def test_low_cardinality_url_column_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.csv"
            _write_csv(
                path,
                "sector,url\nEducation,http://example.test/a\nFinance,http://example.test/b\n",
            )
            audit = da.audit_csv(path, "utf-8", ",")
            self.assertFalse(any(f["column"] == "url" for f in audit["low_cardinality_fields"]))
            blob = json.dumps(audit)
            self.assertNotIn("http://example.test", blob)
            integrity_stub = {
                "tiny.csv": {
                    "byte_size": 1,
                    "expected_byte_size": 1,
                    "md5": "0",
                    "expected_md5": "0",
                    "match": True,
                }
            }
            md = da.build_markdown(
                {
                    "integrity": integrity_stub,
                    "files": {"legitimate.csv": audit, "phishing.csv": audit},
                    "schema_comparison": {
                        "shared_columns": ["sector"],
                        "only_in_legitimate": [],
                        "only_in_phishing": [],
                        "column_order_differs_for_shared": False,
                        "identical_headers": True,
                    },
                    "r3b_result": "FAIL",
                }
            )
            self.assertNotIn("http://example.test", md)

    def test_single_url_value_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.csv"
            _write_csv(path, "sector,url\nEducation,https://only.test/x\n")
            audit = da.audit_csv(path, "utf-8", ",")
            self.assertFalse(any(f["column"] == "url" for f in audit["low_cardinality_fields"]))

    def test_unknown_sensitive_column_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sec.csv"
            _write_csv(path, "sector,api_key\nEducation,abcd\nFinance,efgh\n")
            audit = da.audit_csv(path, "utf-8", ",")
            self.assertFalse(
                any(f["column"] == "api_key" for f in audit["low_cardinality_fields"])
            )
            self.assertNotIn("abcd", json.dumps(audit))

    def test_allowlisted_categorical_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ok.csv"
            _write_csv(path, "sector,tone\nEducation,Formal\nFinance,Urgent\n")
            audit = da.audit_csv(path, "utf-8", ",")
            cols = {f["column"]: f for f in audit["low_cardinality_fields"]}
            self.assertIn("sector", cols)
            self.assertIn("tone", cols)
            values = {item["value"] for item in cols["sector"]["value_frequencies"]}
            self.assertEqual(values, {"Education", "Finance"})
            tones = {item["value"] for item in cols["tone"]["value_frequencies"]}
            self.assertEqual(tones, {"Formal", "Urgent"})

    def test_allowlisted_with_url_like_value_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mix.csv"
            _write_csv(
                path,
                "sector,category\nEducation,Announcement\nFinance,http://bad.test/x\n",
            )
            audit = da.audit_csv(path, "utf-8", ",")
            cat = next(f for f in audit["low_cardinality_fields"] if f["column"] == "category")
            published = {item["value"] for item in cat["value_frequencies"]}
            self.assertIn("Announcement", published)
            self.assertNotIn("http://bad.test/x", published)
            self.assertGreater(cat["redacted_sensitive_value_count"], 0)

    def test_unknown_categorical_value_not_published(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unk.csv"
            _write_csv(path, "sector,tone\nEducation,Formal\nFinance,TotallyNewTone\n")
            audit = da.audit_csv(path, "utf-8", ",")
            tone = next(f for f in audit["low_cardinality_fields"] if f["column"] == "tone")
            published = {item["value"] for item in tone["value_frequencies"]}
            self.assertEqual(published, {"Formal"})
            self.assertNotIn("TotallyNewTone", published)
            self.assertGreater(tone["redacted_unknown_value_count"], 0)

    def test_ftp_phone_token_patterns_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sens.csv"
            _write_csv(
                path,
                "sector,tone\nEducation,ftp://files.test/a\nFinance,+90 555 000 1122\n",
            )
            blob = json.dumps(da.audit_csv(path, "utf-8", ","))
            self.assertNotIn("ftp://files.test/a", blob)
            self.assertNotIn("+90 555 000 1122", blob)


class DataAuditAcceptanceTest(unittest.TestCase):
    LEGIT_HEADER = ",".join(da.EXPECTED["legitimate.csv"]["header"])
    PHISH_HEADER = ",".join(da.EXPECTED["phishing.csv"]["header"])

    def _legit_row(self, sector: str = "Education") -> str:
        # sector,category,tone,grammar_level,length_level,email_with_url,email_without_url,url
        return f"{sector},cat,tone,g,l,body with url,body without,http://x.test"

    def test_valid_schema_and_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            rows = [self.LEGIT_HEADER, self._legit_row(), self._legit_row("Finance")]
            _write_csv(path, "\n".join(rows) + "\n", encoding="utf-8-sig")
            audit = da.audit_csv(
                path,
                "utf-8-sig",
                ",",
                expected_header=da.EXPECTED["legitimate.csv"]["header"],
                expected_rows=2,
            )
            self.assertTrue(audit["schema_valid"])
            self.assertTrue(audit["row_count_valid"])
            self.assertTrue(audit["modeling_record_acceptance_ok"])

    def test_wrong_row_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            _write_csv(
                path,
                self.LEGIT_HEADER + "\n" + self._legit_row() + "\n",
                encoding="utf-8-sig",
            )
            audit = da.audit_csv(
                path,
                "utf-8-sig",
                ",",
                expected_header=da.EXPECTED["legitimate.csv"]["header"],
                expected_rows=3,
            )
            self.assertFalse(audit["row_count_valid"])
            self.assertFalse(audit["modeling_record_acceptance_ok"])

    def test_missing_required_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            bad_header = [
                c for c in da.EXPECTED["legitimate.csv"]["header"] if c != "tone"
            ]
            _write_csv(
                path,
                ",".join(bad_header) + "\n" + "Education,cat,g,l,a,b,http://x.test\n",
                encoding="utf-8-sig",
            )
            with self.assertRaises(RuntimeError):
                da.audit_csv(
                    path,
                    "utf-8-sig",
                    ",",
                    expected_header=da.EXPECTED["legitimate.csv"]["header"],
                    expected_rows=1,
                )

    def test_unexpected_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            header = da.EXPECTED["legitimate.csv"]["header"] + ["extra"]
            _write_csv(
                path,
                ",".join(header) + "\n" + self._legit_row() + ",x\n",
                encoding="utf-8-sig",
            )
            with self.assertRaises(RuntimeError):
                da.audit_csv(
                    path,
                    "utf-8-sig",
                    ",",
                    expected_header=da.EXPECTED["legitimate.csv"]["header"],
                    expected_rows=1,
                )

    def test_duplicate_header(self) -> None:
        errs = da.validate_header(
            "x.csv",
            ["sector", "sector", "tone"],
            ["sector", "category", "tone"],
        )
        types = {e["type"] for e in errs}
        self.assertIn("duplicate_header", types)

    def test_empty_header_name(self) -> None:
        errs = da.validate_header("x.csv", ["sector", "", "tone"], ["sector", "category", "tone"])
        self.assertTrue(any(e["type"] == "empty_header_name" for e in errs))

    def test_wrong_column_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            header = list(da.EXPECTED["legitimate.csv"]["header"])
            header[0], header[1] = header[1], header[0]
            _write_csv(path, ",".join(header) + "\n" + self._legit_row() + "\n", encoding="utf-8-sig")
            with self.assertRaises(RuntimeError):
                da.audit_csv(
                    path,
                    "utf-8-sig",
                    ",",
                    expected_header=da.EXPECTED["legitimate.csv"]["header"],
                    expected_rows=1,
                )

    def test_field_count_mismatch_not_coerced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            # second data row missing fields
            content = (
                self.LEGIT_HEADER
                + "\n"
                + self._legit_row()
                + "\n"
                + "Education,cat,tone\n"
            )
            _write_csv(path, content, encoding="utf-8-sig")
            audit = da.audit_csv(
                path,
                "utf-8-sig",
                ",",
                expected_header=da.EXPECTED["legitimate.csv"]["header"],
                expected_rows=2,
            )
            self.assertGreater(audit["field_count_mismatch_count"], 0)
            self.assertFalse(audit["modeling_record_acceptance_ok"])
            # Valid first row still counted; mismatched row skipped for column stats.
            self.assertEqual(audit["data_row_count"], 2)

    def test_completely_empty_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            empty_fields = "," * (len(da.EXPECTED["legitimate.csv"]["header"]) - 1)
            content = self.LEGIT_HEADER + "\n" + empty_fields + "\n" + self._legit_row() + "\n"
            _write_csv(path, content, encoding="utf-8-sig")
            audit = da.audit_csv(
                path,
                "utf-8-sig",
                ",",
                expected_header=da.EXPECTED["legitimate.csv"]["header"],
                expected_rows=2,
            )
            self.assertGreaterEqual(audit["completely_empty_row_count"], 1)
            self.assertFalse(audit["modeling_record_acceptance_ok"])

    def test_empty_required_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            # empty email_without_url
            row = "Education,cat,tone,g,l,with url,,http://x.test"
            _write_csv(path, self.LEGIT_HEADER + "\n" + row + "\n", encoding="utf-8-sig")
            audit = da.audit_csv(
                path,
                "utf-8-sig",
                ",",
                expected_header=da.EXPECTED["legitimate.csv"]["header"],
                expected_rows=1,
            )
            self.assertGreaterEqual(audit["empty_required_text_count"], 1)
            self.assertFalse(audit["modeling_record_acceptance_ok"])

    def test_utf8_sig_bom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            _write_csv(
                path,
                self.LEGIT_HEADER + "\n" + self._legit_row() + "\n",
                encoding="utf-8-sig",
            )
            enc = da.detect_encoding(path)
            self.assertEqual(enc, "utf-8-sig")

    def test_multiline_quoted_cell(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legitimate.csv"
            # quoted multiline email_without_url
            content = (
                self.LEGIT_HEADER
                + "\n"
                + 'Education,cat,tone,g,l,with,"line1\nline2",http://x.test\n'
            )
            _write_csv(path, content, encoding="utf-8-sig")
            audit = da.audit_csv(
                path,
                "utf-8-sig",
                ",",
                expected_header=da.EXPECTED["legitimate.csv"]["header"],
                expected_rows=1,
            )
            self.assertEqual(audit["data_row_count"], 1)
            self.assertTrue(audit["modeling_record_acceptance_ok"])
            self.assertEqual(audit["email_without_url"]["non_missing_count"], 1)


if __name__ == "__main__":
    unittest.main()

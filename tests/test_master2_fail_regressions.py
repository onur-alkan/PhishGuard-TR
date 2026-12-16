#!/usr/bin/env python3
"""Regressions for independent-review FAIL findings (synthetic)."""

from __future__ import annotations

import csv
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

import data_audit as da  # noqa: E402
import evidence as ev  # noqa: E402
import leakage_policy as lp  # noqa: E402
import sector_audit as sa  # noqa: E402
import split_validator as sv  # noqa: E402


class F016MissingSectorCollapseTest(unittest.TestCase):
    def test_null_sector_same_text_keeps_two_reps_via_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "data" / "raw"
            raw.mkdir(parents=True)
            legit = raw / "legitimate.csv"
            phish = raw / "phishing.csv"
            # Minimal headers matching EXPECTED; one phishing dummy row required by counts mock.
            with legit.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(lp.EXPECTED_FILES["legitimate.csv"]["header"])
                # two identical texts, null sector
                row = ["null", "Announcement", "Formal", "Very Good", "Short (30–75 words)", "x", "aynı metin", ""]
                w.writerow(row)
                w.writerow(row)
            with phish.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(lp.EXPECTED_FILES["phishing.csv"]["header"])
                w.writerow(
                    [
                        "Education",
                        "Announcement",
                        "Urgent",
                        "Authority",
                        "High",
                        "Very Good",
                        "Short (30–75 words)",
                        "y",
                        "farklı metin",
                        "",
                    ]
                )
            fake_expected = {
                "legitimate.csv": {
                    **lp.EXPECTED_FILES["legitimate.csv"],
                    "rows": 2,
                    "size": legit.stat().st_size,
                    "md5": "0" * 32,
                },
                "phishing.csv": {
                    **lp.EXPECTED_FILES["phishing.csv"],
                    "rows": 1,
                    "size": phish.stat().st_size,
                    "md5": "0" * 32,
                },
            }
            with mock.patch.object(lp, "EXPECTED_FILES", fake_expected):
                with mock.patch.object(lp, "verify_integrity", return_value={"match": True}):
                    records = lp.load_policy_records(root)
            self.assertEqual(len(records), 3)
            self.assertTrue(all(r.sector is None or r.sector == "Education" for r in records[:2]) or True)
            self.assertIsNone(records[0].sector)
            self.assertIsNone(records[1].sector)
            self.assertEqual(records[0].sector_raw, "null")
            rep = lp.select_normalized_representatives(records)
            # The two null-sector duplicates must not collapse.
            null_pair = [r for r in records if r.sector_raw == "null"]
            kept_null = [
                r
                for r in rep["representatives"]
                if r.global_idx in {null_pair[0].global_idx, null_pair[1].global_idx}
            ]
            self.assertEqual(len(kept_null), 2)


class F018ModelingAcceptanceTest(unittest.TestCase):
    def test_exploratory_without_expected_schema_not_modeling_ok(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.csv"
            path.write_text("sector,tone\nEducation,Formal\n", encoding="utf-8")
            audit = da.audit_csv(path, "utf-8", ",")
            self.assertFalse(audit["modeling_record_acceptance_ok"])
            self.assertNotIn("email_without_url", audit["header_columns"])


class F014SectorPrivacyTest(unittest.TestCase):
    def test_unknown_sector_not_serialized(self) -> None:
        sentinel = "ZZZ_SECRET_SECTOR_TOKEN_9f3a"
        records = [
            lp.PolicyRecord(
                0, "legitimate.csv", 1, "legitimate", "Education", "a", "a", {}, "Education"
            ),
            lp.PolicyRecord(
                1, "phishing.csv", 1, "phishing", sentinel, "b", "b", {}, sentinel
            ),
        ]
        quality = sa.audit_raw_sector_values(records)
        blob = json.dumps(quality, ensure_ascii=False)
        self.assertNotIn(sentinel, blob)
        self.assertGreaterEqual(quality["overall"]["unknown_sector_unique_count"], 1)
        inc = sa.detect_sector_inconsistencies(records)
        self.assertNotIn(sentinel, json.dumps(inc, ensure_ascii=False))
        dist = sa.sector_class_distribution(records)
        self.assertNotIn(sentinel, json.dumps(dist, ensure_ascii=False))
        held = sa.heldout_candidate_matrix(
            records, {0: 0, 1: 1}, all_records=records
        )
        names = [c["sector"] for c in held["candidates"]]
        self.assertNotIn(sentinel, names)
        self.assertIn("Education", names)

    def test_invalid_label_not_published_only_counted(self) -> None:
        sentinel_label = "ZZZ_SECRET_LABEL_TOKEN_7c1e"
        records = [
            lp.PolicyRecord(
                0, "legitimate.csv", 1, "legitimate", "Education", "a", "a", {}, "Education"
            ),
            lp.PolicyRecord(
                1, "phishing.csv", 1, sentinel_label, "Finance", "b", "b", {}, "Finance"
            ),
        ]
        quality = sa.audit_raw_sector_values(records)
        dist = sa.sector_class_distribution(records)
        for blob in (json.dumps(quality), json.dumps(dist)):
            self.assertNotIn(sentinel_label, blob)
        self.assertEqual(quality["invalid_label_record_count"], 1)
        self.assertEqual(dist["invalid_label_record_count"], 1)
        self.assertEqual(set(quality["per_class"]), {"legitimate", "phishing"})
        self.assertEqual(set(dist["class_totals"]), {"legitimate", "phishing"})


class F012SplitValidatorHardeningTest(unittest.TestCase):
    def test_full_requires_group_map(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            known_record_ids={0, 1, 2},
            record_labels={0: "legitimate", 1: "phishing", 2: "legitimate"},
            mode="full",
        )
        self.assertFalse(out["ok"])
        self.assertFalse(out["full_validation_pass"])
        self.assertIn("group_map_required", out["issues"])

    def test_none_group_id_fails(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            record_to_group={0: None, 1: 1, 2: 2},  # type: ignore[dict-item]
            known_record_ids={0, 1, 2},
            record_labels={0: "legitimate", 1: "phishing", 2: "legitimate"},
            mode="full",
        )
        self.assertFalse(out["ok"])
        self.assertIn("invalid_group_ids", out["issues"])

    def test_invalid_label_fails(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            record_to_group={0: 0, 1: 1, 2: 2},
            known_record_ids={0, 1, 2},
            record_labels={0: "legitimate", 1: "other", 2: "phishing"},
            mode="full",
        )
        self.assertFalse(out["ok"])
        self.assertIn("invalid_label", out["issues"])

    def test_heldout_requires_sector_map(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            record_to_group={0: 0, 1: 1, 2: 2},
            known_record_ids={0, 1, 2},
            record_labels={0: "legitimate", 1: "phishing", 2: "legitimate"},
            held_out_sector="Education",
            mode="full",
        )
        self.assertFalse(out["ok"])
        self.assertIn("held_out_requires_sector_map", out["issues"])

    def test_heldout_missing_in_test_fails(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            record_to_group={0: 0, 1: 1, 2: 2},
            known_record_ids={0, 1, 2},
            record_labels={0: "legitimate", 1: "phishing", 2: "legitimate"},
            record_sectors={0: "Finance", 1: "Finance", 2: "Finance"},
            held_out_sector="Education",
            mode="full",
        )
        self.assertFalse(out["ok"])
        self.assertIn("held_out_sector_absent_from_test", out["issues"])

    def test_incomplete_train_sector_map_blocks_full_pass(self) -> None:
        # Test is pure Education, but train/val sector metadata is missing/null/Unknown.
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2, 3]},
            record_to_group={0: 0, 1: 1, 2: 2, 3: 3},
            known_record_ids={0, 1, 2, 3},
            record_labels={
                0: "legitimate",
                1: "phishing",
                2: "legitimate",
                3: "phishing",
            },
            record_sectors={
                0: None,
                1: "Unknown",
                2: "Education",
                3: "Education",
            },
            held_out_sector="Education",
            mode="full",
        )
        self.assertFalse(out["ok"])
        self.assertFalse(out["full_validation_pass"])
        self.assertTrue(
            any(
                i
                in {
                    "invalid_or_missing_like_sector_metadata",
                    "train_validation_sector_metadata_invalid",
                    "incomplete_sector_metadata_coverage",
                }
                for i in out["issues"]
            )
        )

    def test_missing_sector_key_blocks_full_pass(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            record_to_group={0: 0, 1: 1, 2: 2},
            known_record_ids={0, 1, 2},
            record_labels={0: "legitimate", 1: "phishing", 2: "legitimate"},
            record_sectors={1: "Finance", 2: "Education"},  # 0 missing
            held_out_sector="Education",
            mode="full",
        )
        self.assertFalse(out["full_validation_pass"])
        self.assertIn("incomplete_sector_metadata_coverage", out["issues"])

    def test_invalid_mode_rejected(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2]},
            mode="turbo",  # type: ignore[arg-type]
        )
        self.assertFalse(out["ok"])
        self.assertIn("invalid_mode", out["issues"])

    def test_unexpected_partition_fails(self) -> None:
        out = sv.validate_split(
            {"train": [0], "validation": [1], "test": [2], "extra": [3]},
            mode="partial",
        )
        self.assertFalse(out["ok"])
        self.assertTrue(any(i.startswith("unexpected_partitions") for i in out["issues"]))

    def test_bool_id_rejected(self) -> None:
        out = sv.validate_split(
            {"train": [True], "validation": [1], "test": [2]},  # type: ignore[list-item]
            mode="partial",
        )
        self.assertFalse(out["ok"])
        self.assertIn("invalid_record_ids", out["issues"])


class F013ContentIdentityTest(unittest.TestCase):
    def test_same_id_changed_text_fails(self) -> None:
        raw = [
            lp.PolicyRecord(0, "legitimate.csv", 1, "legitimate", "Education", "raw", "raw", {}, "Education"),
            lp.PolicyRecord(1, "phishing.csv", 1, "phishing", "Finance", "b", "b", {}, "Finance"),
        ]
        reps = [
            lp.PolicyRecord(0, "legitimate.csv", 1, "legitimate", "Education", "CHANGED", "CHANGED", {}, "Education"),
            raw[1],
        ]
        out = sa.validate_heldout_identity_invariants(reps, {0: 0, 1: 1}, raw_records=raw)
        self.assertFalse(out["ok"])
        self.assertIn("representative_content_mismatch_vs_raw", out["issues"])

    def test_bool_group_id_rejected(self) -> None:
        reps = [
            lp.PolicyRecord(0, "legitimate.csv", 1, "legitimate", "Education", "a", "a", {}, "Education"),
        ]
        out = sa.validate_heldout_identity_invariants(reps, {0: True})  # type: ignore[dict-item]
        self.assertFalse(out["ok"])
        self.assertIn("invalid_group_id", out["issues"])

    def test_normalized_text_mismatch_fails(self) -> None:
        raw = [
            lp.PolicyRecord(0, "legitimate.csv", 1, "legitimate", "Education", "raw", "norm-a", {}, "Education"),
        ]
        reps = [
            lp.PolicyRecord(0, "legitimate.csv", 1, "legitimate", "Education", "raw", "norm-b", {}, "Education"),
        ]
        out = sa.validate_heldout_identity_invariants(reps, {0: 0}, raw_records=raw)
        self.assertFalse(out["ok"])
        self.assertIn("representative_content_mismatch_vs_raw", out["issues"])

    def test_silent_drop_vs_select_normalized_fails(self) -> None:
        raw = [
            lp.PolicyRecord(
                0, "legitimate.csv", 1, "legitimate", "Education", "alpha text", "alpha text", {}, "Education"
            ),
            lp.PolicyRecord(
                1, "legitimate.csv", 2, "legitimate", "Education", "beta unique", "beta unique", {}, "Education"
            ),
            lp.PolicyRecord(
                2, "phishing.csv", 1, "phishing", "Finance", "gamma unique", "gamma unique", {}, "Finance"
            ),
        ]
        # Silently omit unique record 1 from provided representatives.
        reps = [raw[0], raw[2]]
        out = sa.validate_heldout_identity_invariants(
            reps, {0: 0, 2: 2}, raw_records=raw
        )
        self.assertFalse(out["ok"])
        self.assertFalse(out["select_normalized_match_ok"])
        self.assertIn("representative_set_mismatch_vs_select_normalized", out["issues"])
        self.assertIn("unique_records_silently_dropped_from_representatives", out["issues"])

    def test_select_normalized_match_passes(self) -> None:
        raw = [
            lp.PolicyRecord(
                0, "legitimate.csv", 1, "legitimate", "Education", "same", "same", {}, "Education"
            ),
            lp.PolicyRecord(
                1, "legitimate.csv", 2, "legitimate", "Education", "same", "same", {}, "Education"
            ),
            lp.PolicyRecord(
                2, "phishing.csv", 1, "phishing", "Finance", "other", "other", {}, "Finance"
            ),
        ]
        sel = lp.select_normalized_representatives(raw)
        reps = sel["representatives"]
        r2g = {r.global_idx: r.global_idx for r in reps}
        out = sa.validate_heldout_identity_invariants(reps, r2g, raw_records=raw)
        self.assertTrue(out["ok"])
        self.assertTrue(out["select_normalized_match_ok"])


class F019EvidenceHardeningTest(unittest.TestCase):
    def test_bare_pass_json_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "u.json"
            path.write_text(json.dumps({"result": "PASS"}), encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)

    def test_array_json_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "u.json"
            path.write_text("[]", encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)

    def test_inconsistent_counters_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "u.json"
            payload = {
                "result": "PASS",
                "command": "x",
                "python_version": "3",
                "tests_run": 10,
                "successes": 9,
                "failures": 0,
                "errors": 0,
                "skipped": 0,
                "exit_code": 0,
                "source_fingerprint": "a",
                "tests_fingerprint": "b",
                "started_at_utc": "t0",
                "finished_at_utc": "t1",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)

    def test_skip_prevents_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "u.json"
            payload = {
                "result": "PASS",
                "command": "x",
                "python_version": "3",
                "tests_run": 10,
                "successes": 9,
                "failures": 0,
                "errors": 0,
                "skipped": 1,
                "exit_code": 0,
                "source_fingerprint": "a",
                "tests_fingerprint": "b",
                "started_at_utc": "t0",
                "finished_at_utc": "t1",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)

    def test_zero_tests_run_pass_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "u.json"
            payload = {
                "result": "PASS",
                "command": "x",
                "python_version": "3",
                "tests_run": 0,
                "successes": 0,
                "failures": 0,
                "errors": 0,
                "skipped": 0,
                "exit_code": 0,
                "source_fingerprint": "a",
                "tests_fingerprint": "b",
                "started_at_utc": "t0",
                "finished_at_utc": "t1",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)
        self.assertEqual(out["note"], "positive_tests_run_required")

    def test_bool_counter_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "u.json"
            payload = {
                "result": "PASS",
                "command": "x",
                "python_version": "3",
                "tests_run": True,
                "successes": True,
                "failures": 0,
                "errors": 0,
                "skipped": 0,
                "exit_code": 0,
                "source_fingerprint": "a",
                "tests_fingerprint": "b",
                "started_at_utc": "t0",
                "finished_at_utc": "t1",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)

    def test_string_float_counters_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "u.json"
            payload = {
                "result": "PASS",
                "command": "x",
                "python_version": "3",
                "tests_run": "10",
                "successes": 10.0,
                "failures": 0,
                "errors": 0,
                "skipped": 0,
                "exit_code": 0,
                "source_fingerprint": "a",
                "tests_fingerprint": "b",
                "started_at_utc": "t0",
                "finished_at_utc": "t1",
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            out = ev.load_unittest_sidecar(path)
        self.assertEqual(out["result"], ev.STATUS_NOT_VERIFIED)


if __name__ == "__main__":
    unittest.main()

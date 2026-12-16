#!/usr/bin/env python3
"""Fail-closed import regressions (synthetic; no corpus training)."""

from __future__ import annotations

import io
import json
import struct
import sys
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import r9_colab_import as imp  # noqa: E402
import training_metrics as tm  # noqa: E402


def _consistent_cm(n: int) -> list[list[int]]:
    """Build a trivial balanced 2x2 CM summing to n."""
    a = n // 2
    b = n - a
    return [[a, 0], [0, b]]


def _minimal_report(protocol: str = "normal", **over) -> dict:
    n = imp.EXPECTED_COUNTS[protocol]["validation"]
    cm = _consistent_cm(n)
    recomputed = tm.metrics_from_confusion_matrix(cm)
    base = {
        "status": "TRAINED",
        "scope": "VALIDATION",
        "protocol": protocol,
        "package_protocol": protocol,
        "final_test_used": False,
        "selection": {"macro_f1": recomputed["macro_f1"]},
        "validation_metrics": {
            "n": n,
            "macro_f1": recomputed["macro_f1"],
            "accuracy": recomputed["accuracy"],
            "phishing_class_f1": recomputed["phishing_class_f1"],
            "legitimate_class_f1": recomputed["legitimate_class_f1"],
            "per_class": recomputed["per_class"],
            "confusion_matrix": {"matrix": cm},
        },
        "selected_hyperparameters": {
            "learning_rate": 3e-5,
            "max_seq_length": 128,
            "physical_batch_size": 8,
            "gradient_accumulation_steps": 1,
        },
        "checkpoint": "/content/out/train/trials/lr3e-05_bs8_acc1/best.pt",
        "trials": [
            {"trial_id": "lr2e-05_bs8_acc1", "status": "ok", "macro_f1": 0.5},
            {
                "trial_id": "lr3e-05_bs8_acc1",
                "status": "ok",
                "macro_f1": recomputed["macro_f1"],
            },
        ],
    }
    base.update(over)
    return base


def _minimal_manifest(protocol: str = "normal", **over) -> dict:
    counts = imp.EXPECTED_COUNTS[protocol]
    fp = (
        "afb1572bacc07f1ab3549bc6c264baa2a23e7fdd55e1afbbb19dcce44df37249"
        if protocol == "normal"
        else "288b4d672a9dc8ebeda72f736d70954b351ecfacb7f782a96d045bce4a37af4e"
    )
    base = {
        "protocol": protocol,
        "final_test_access": "FORBIDDEN",
        "partitions_included": ["train", "validation"],
        "partitions_excluded": ["test"],
        "counts": {
            "train": counts["train"],
            "validation": counts["validation"],
            "test_excluded_expected": counts["test"],
        },
        "lock_a_partition_fingerprint_expected": fp,
        "lock_a_partition_fingerprint_verified": fp,
    }
    base.update(over)
    return base


def _zip_with_real_duplicates(path: Path) -> None:
    """Create a ZIP that contains two entries with the same filename."""
    name = b"a.txt"
    data = b"one"

    def local_file(n: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return (
            b"PK\x03\x04"
            + struct.pack("<HHHHHIIIHH", 20, 0, 0, 0, 0, crc, len(payload), len(payload), len(n), 0)
            + n
            + payload
        )

    def central(n: bytes, payload: bytes, offset: int) -> bytes:
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return (
            b"PK\x01\x02"
            + struct.pack(
                "<HHHHHHIIIHHHHHII",
                20,
                20,
                0,
                0,
                0,
                0,
                crc,
                len(payload),
                len(payload),
                len(n),
                0,
                0,
                0,
                0,
                0,
                offset,
            )
            + n
        )

    loc1 = local_file(name, data)
    loc2 = local_file(name, b"two")
    c1 = central(name, data, 0)
    c2 = central(name, b"two", len(loc1))
    central_dir = c1 + c2
    eocd = (
        b"PK\x05\x06"
        + struct.pack("<HHHHIIH", 0, 0, 2, 2, len(central_dir), len(loc1) + len(loc2), 0)
    )
    path.write_bytes(loc1 + loc2 + central_dir + eocd)


class RequireFieldsTest(unittest.TestCase):
    def test_missing_final_test_used(self) -> None:
        r = _minimal_report()
        del r["final_test_used"]
        with self.assertRaises(imp.ImportErrorClosed):
            imp._require_report_fields(r, "normal")

    def test_final_test_used_true(self) -> None:
        with self.assertRaises(imp.ImportErrorClosed):
            imp._require_report_fields(_minimal_report(final_test_used=True), "normal")

    def test_wrong_protocol(self) -> None:
        with self.assertRaises(imp.ImportErrorClosed):
            imp._require_report_fields(_minimal_report(protocol="heldout"), "normal")

    def test_missing_validation_metrics(self) -> None:
        r = _minimal_report()
        del r["validation_metrics"]
        with self.assertRaises(imp.ImportErrorClosed) as ctx:
            imp._require_report_fields(r, "normal")
        self.assertIn("selection_report_missing_validation_metrics", str(ctx.exception))

    def test_cm_sum_mismatch_rejected(self) -> None:
        r = _minimal_report()
        r["validation_metrics"]["confusion_matrix"] = {"matrix": [[1, 0], [0, 1]]}
        with self.assertRaises(imp.ImportErrorClosed) as ctx:
            imp._require_report_fields(r, "normal")
        self.assertIn("metric_consistency_failed", str(ctx.exception))

    def test_bad_manifest_counts(self) -> None:
        with self.assertRaises(imp.ImportErrorClosed):
            imp._require_package_manifest(
                _minimal_manifest(counts={"train": 1, "validation": 1}), "normal"
            )


class CheckpointPathTest(unittest.TestCase):
    def test_wrong_checkpoint_path_rejected(self) -> None:
        report = _minimal_report(
            checkpoint="/content/out/train/trials/lr2e-05_bs8_acc1/best.pt"
        )
        names = [
            "train/selection_report.json",
            "train/trials/lr3e-05_bs8_acc1/best.pt",
            "train/trials/lr2e-05_bs8_acc1/best.pt",
        ]
        with self.assertRaises(imp.ImportErrorClosed) as ctx:
            imp.map_colab_checkpoint_path(report, names)
        self.assertIn("checkpoint_path_trial_mismatch", str(ctx.exception))

    def test_derived_trial_maps_correct_member(self) -> None:
        report = _minimal_report()
        names = [
            "train/selection_report.json",
            "train/trials/lr3e-05_bs8_acc1/best.pt",
            "train/trials/lr2e-05_bs8_acc1/best.pt",
        ]
        member = imp.map_colab_checkpoint_path(report, names)
        self.assertEqual(member, "train/trials/lr3e-05_bs8_acc1/best.pt")


class TransferManifestTest(unittest.TestCase):
    def test_empty_files_rejected(self) -> None:
        with self.assertRaises(imp.ImportErrorClosed) as ctx:
            imp.verify_transfer_manifest_against_extracted({"files": {}}, path_map={})
        self.assertIn("transfer_manifest_files_empty", str(ctx.exception))


class ZipSecurityTest(unittest.TestCase):
    def test_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "bad.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("../evil.txt", "x")
            with self.assertRaises(imp.ImportErrorClosed) as ctx:
                imp.verify_source_archive(zpath, compute_full_sha256=False)
            self.assertIn("path_traversal", str(ctx.exception))

    def test_duplicate_entries_rejected_real_zip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "dup.zip"
            _zip_with_real_duplicates(zpath)
            with self.assertRaises(imp.ImportErrorClosed) as ctx:
                imp.verify_source_archive(zpath, compute_full_sha256=False)
            self.assertIn("duplicate_zip_entries", str(ctx.exception))

    def test_good_zip_crc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zpath = Path(td) / "good.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("train/selection_report.json", "{}")
            out = imp.verify_source_archive(zpath, compute_full_sha256=True)
            self.assertTrue(out["crc_ok"])
            self.assertEqual(len(out["sha256"]), 64)


class DirectoryImportFailClosedTest(unittest.TestCase):
    def test_missing_manifest_dir_import(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "train").mkdir()
            (base / "train" / "selection_report.json").write_text(
                json.dumps(_minimal_report()), encoding="utf-8"
            )
            with self.assertRaises(imp.ImportErrorClosed):
                imp.import_colab_protocol_results(
                    "normal", base, expected_package_manifest=None
                )

    def test_missing_checkpoint_no_dest_pollution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / "colab_tree"
            fake_root = Path(td) / "project_root"
            base.mkdir()
            (base / "train").mkdir()
            (base / "pilot").mkdir()
            man = Path(td) / "man.json"
            man.write_text(json.dumps(_minimal_manifest()), encoding="utf-8")
            (base / "train" / "selection_report.json").write_text(
                json.dumps(_minimal_report()), encoding="utf-8"
            )
            (base / "pilot" / "t4_pilot_revision.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(imp.ftg, "verify_lock_a_integrity", return_value={"ok": True}):
                with self.assertRaises(imp.ImportErrorClosed) as ctx:
                    imp.import_colab_protocol_results(
                        "normal",
                        base,
                        root=fake_root,
                        expected_package_manifest=man,
                    )
            self.assertIn("checkpoint_missing", str(ctx.exception))
            polluted = (
                fake_root
                / "results"
                / "r7_r9"
                / "berturk"
                / "colab_normal"
                / "selection_report.json"
            )
            self.assertFalse(polluted.exists())


class RealReportMetricConsistencyTest(unittest.TestCase):
    def test_six_real_reports_pass_consistency(self) -> None:
        paths = [
            ROOT / "results/r7_r9/word_tfidf_logreg/normal/selection_report.json",
            ROOT / "results/r7_r9/word_tfidf_logreg/heldout/selection_report.json",
            ROOT / "results/r7_r9/char_tfidf_linearsvc/normal/selection_report.json",
            ROOT / "results/r7_r9/char_tfidf_linearsvc/heldout/selection_report.json",
            ROOT / "results/r7_r9/berturk/colab_normal/selection_report.json",
            ROOT / "results/r7_r9/berturk/colab_heldout/selection_report.json",
        ]
        for path in paths:
            with self.subTest(path=str(path)):
                report = json.loads(path.read_text(encoding="utf-8"))
                out = tm.assert_report_metrics_consistent(report)
                self.assertTrue(out["ok"])


if __name__ == "__main__":
    unittest.main()

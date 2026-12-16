#!/usr/bin/env python3
"""Unit tests for r9_colab_runtime.verify_package_manifest."""

from __future__ import annotations

import gzip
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

import r9_colab_runtime as rt  # noqa: E402


def _sha256_jsonl_content(rows: list[dict]) -> str:
    return rt._sha256_jsonl_content(rows)


def _sha256_text_lines(lines: list[str]) -> str:
    return rt._sha256_text_lines(lines)


def _write_jsonl_gz(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            handle.write(line + "\n")
    return {
        "path": path.name,
        "sha256": _sha256_jsonl_content(rows),
        "n": len(rows),
    }


def _base_manifest(
    *,
    partitions_included: list[str] | None = None,
    partitions_excluded: list[str] | None = None,
    train_rows: list[dict],
    val_rows: list[dict],
) -> dict:
    train_meta = {"path": "train.jsonl.gz", "sha256": _sha256_jsonl_content(train_rows), "n": len(train_rows)}
    val_meta = {
        "path": "validation.jsonl.gz",
        "sha256": _sha256_jsonl_content(val_rows),
        "n": len(val_rows),
    }
    return {
        "protocol": "normal",
        "partitions_included": partitions_included if partitions_included is not None else ["train", "validation"],
        "partitions_excluded": partitions_excluded if partitions_excluded is not None else ["test"],
        "final_test_access": "FORBIDDEN",
        "counts": {
            "train": len(train_rows),
            "validation": len(val_rows),
            "test_excluded_expected": 2743,
        },
        "lock_a_partition_fingerprint_verified": rt.LOCK_A_PARTITION_FINGERPRINTS["normal"],
        "group_map_fingerprint": "0000000000000000000000000000000000000000000000000000000000000000",
        "train_texts_sha256": _sha256_text_lines([r["text"] for r in train_rows]),
        "validation_texts_sha256": _sha256_text_lines([r["text"] for r in val_rows]),
        "train_labels_sha256": _sha256_text_lines([str(r["label"]) for r in train_rows]),
        "validation_labels_sha256": _sha256_text_lines([str(r["label"]) for r in val_rows]),
        "files": {"train": train_meta, "validation": val_meta},
    }


class VerifyPackageManifestRejectTest(unittest.TestCase):
    def _pkg_root_with_manifest(
        self,
        *,
        partitions_included: list[str] | None = None,
        partitions_excluded: list[str] | None = None,
    ) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data = root / "data"
        data.mkdir(parents=True)
        train_rows = [{"ord": 0, "label": 0, "text": "hello"}, {"ord": 1, "label": 1, "text": "world"}]
        val_rows = [{"ord": 0, "label": 1, "text": "val"}]
        _write_jsonl_gz(data / "train.jsonl.gz", train_rows)
        _write_jsonl_gz(data / "validation.jsonl.gz", val_rows)
        manifest = _base_manifest(
            partitions_included=partitions_included,
            partitions_excluded=partitions_excluded,
            train_rows=train_rows,
            val_rows=val_rows,
        )
        manifest["counts"]["test_excluded_expected"] = 2743
        (data / "partition_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return root

    @mock.patch.dict(
        rt.PACKAGE_COUNTS_EXPECTED,
        {"normal": {"train": 2, "validation": 1, "test_excluded_expected": 2743}},
    )
    def test_wrong_partitions_excluded_rejected(self) -> None:
        for exc in ([], ["test", "foo"], ["foo"]):
            root = self._pkg_root_with_manifest(partitions_excluded=exc)
            with self.assertRaises(RuntimeError) as ctx:
                rt.verify_package_manifest(root)
            self.assertIn("package_partitions_excluded_invalid", str(ctx.exception))

    @mock.patch.dict(
        rt.PACKAGE_COUNTS_EXPECTED,
        {"normal": {"train": 2, "validation": 1, "test_excluded_expected": 2743}},
    )
    def test_wrong_partitions_included_rejected(self) -> None:
        root = self._pkg_root_with_manifest(partitions_included=["train"])
        with self.assertRaises(RuntimeError) as ctx:
            rt.verify_package_manifest(root)
        self.assertIn("package_partitions_included_invalid", str(ctx.exception))


class VerifyPackageManifestAcceptTest(unittest.TestCase):
    @mock.patch.dict(
        rt.PACKAGE_COUNTS_EXPECTED,
        {"normal": {"train": 2, "validation": 1, "test_excluded_expected": 99}},
    )
    def test_synthetic_tiny_package_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            data.mkdir(parents=True)
            train_rows = [
                {"ord": 0, "label": 0, "text": "hello"},
                {"ord": 1, "label": 1, "text": "world"},
            ]
            val_rows = [{"ord": 0, "label": 1, "text": "val only"}]
            _write_jsonl_gz(data / "train.jsonl.gz", train_rows)
            _write_jsonl_gz(data / "validation.jsonl.gz", val_rows)
            man = _base_manifest(train_rows=train_rows, val_rows=val_rows)
            man["counts"]["test_excluded_expected"] = 99
            (data / "partition_manifest.json").write_text(
                json.dumps(man, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            out = rt.verify_package_manifest(root)
        self.assertEqual(len(out["train"]), 2)
        self.assertEqual(len(out["validation"]), 1)
        self.assertTrue(out["verification"]["file_content_sha256_ok"]["train"])
        self.assertTrue(out["verification"]["group_map_fingerprint_present"])


if __name__ == "__main__":
    unittest.main()
#!/usr/bin/env python3
"""Regression: ZIP CRC must be checked after close, not during write mode."""

from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import r9_colab_export as ex  # noqa: E402


class FinalizeVerifiedZipTest(unittest.TestCase):
    def test_synthetic_zip_crc_and_sha_match(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            staging = td_path / "staging"
            (staging / "code").mkdir(parents=True)
            (staging / "data").mkdir(parents=True)
            (staging / "code" / "r9_colab_runtime.py").write_text(
                "print('synthetic runtime')\n", encoding="utf-8"
            )
            (staging / "data" / "partition_manifest.json").write_text(
                '{"protocol":"normal","final_test_access":"FORBIDDEN"}\n',
                encoding="utf-8",
            )
            zip_path = td_path / "R9_COLAB_SYNTH.zip"
            out = ex.finalize_verified_zip(staging, zip_path)
            self.assertTrue(zip_path.is_file())
            self.assertFalse(zip_path.with_suffix(".zip.tmp").exists())
            self.assertEqual(out["n_entries"], 2)
            self.assertIn("code/r9_colab_runtime.py", out["entry_sha256_matches"])
            with zipfile.ZipFile(zip_path, "r") as zf:
                self.assertIsNone(zf.testzip())

    def test_sha_mismatch_rejects_and_no_final_zip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            staging = td_path / "staging"
            staging.mkdir()
            target = staging / "a.txt"
            target.write_text("hello\n", encoding="utf-8")
            zip_path = td_path / "out.zip"

            # Monkeypatch: after writing zip, corrupt staging file before verify read
            # by wrapping finalize internals — simpler: write zip manually then call
            # verify path via tampered staging after zip write is harder.
            # Instead create zip with wrong content by temporarily replacing file
            # between write and check using a custom path:
            real_write = zipfile.ZipFile

            class _TamperZip(real_write):
                def __exit__(self, *args):
                    ret = super().__exit__(*args)
                    # After close of write handle, mutate staging so SHA fails on re-read
                    if self.mode == "w":
                        target.write_text("TAMPERED\n", encoding="utf-8")
                    return ret

            orig = zipfile.ZipFile
            try:
                zipfile.ZipFile = _TamperZip  # type: ignore[misc,assignment]
                with self.assertRaises(RuntimeError) as ctx:
                    ex.finalize_verified_zip(staging, zip_path)
                self.assertIn("zip_entry_sha256_mismatch", str(ctx.exception))
            finally:
                zipfile.ZipFile = orig  # type: ignore[misc,assignment]
            self.assertFalse(zip_path.exists())
            self.assertFalse(zip_path.with_suffix(zip_path.suffix + ".tmp").exists())

    def test_gitignore_covers_colab_zips_and_staging(self) -> None:
        gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("artifacts/R9_COLAB/*_staging/", gi)
        self.assertIn("artifacts/R9_COLAB/R9_COLAB_NORMAL.zip", gi)
        self.assertIn("artifacts/R9_COLAB/R9_COLAB_HELDOUT.zip", gi)
        self.assertIn("artifacts/R9_COLAB/**/train.jsonl.gz", gi)
        self.assertIn("artifacts/R9_COLAB/**/validation.jsonl.gz", gi)


if __name__ == "__main__":
    unittest.main()

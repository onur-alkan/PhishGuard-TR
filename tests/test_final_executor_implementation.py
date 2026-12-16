#!/usr/bin/env python3
"""Synthetic end-to-end final executor + binding/cache regressions."""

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

import final_test_guard as ftg  # noqa: E402
import run_final_evaluation_corrected_v2 as runner  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402
import experiment_data as ed  # noqa: E402


class FinalExecutorSyntheticE2ETest(unittest.TestCase):
    def test_synthetic_execute_completes_186(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="final_e2e_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        result = runner.execute_synthetic(out_dir=td)
        self.assertEqual(result["completed"], 186)
        self.assertEqual(result["n_conditions"], 186)
        self.assertFalse(result["real_final_test_texts_accessed"])
        self.assertGreaterEqual(result["identity_reused"], 1)
        evidence = json.loads(
            (td / "FINAL_EVALUATION_COMPLETION_EVIDENCE.json").read_text(encoding="utf-8")
        )
        self.assertEqual(evidence["status"], "FINAL_EVALUATION_COMPLETE")
        # All condition files present
        n_files = len(list((td / "conditions").glob("*.json")))
        self.assertEqual(n_files, 186)

    def test_production_execute_blocked_without_lock_b(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            runner.main(["--execute"])
        self.assertIn("requires Lock B unlock", str(ctx.exception))

    def test_training_loader_still_refuses_test(self) -> None:
        with self.assertRaises(ftg.FinalTestAccessError):
            ed.load_partition_examples("normal", ["test"], root=ROOT)

    def test_final_loader_blocked_without_lock_b(self) -> None:
        with self.assertRaises(ftg.FinalTestAccessError):
            ed.load_final_partition_examples("normal", root=ROOT)


class EmptyBindingAndZeroHashRegressions(unittest.TestCase):
    def test_predcache_rejects_empty_equal_bindings(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="empty_bind_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        path = td / "c.json"
        h = base.PredCache.thash("z")
        path.write_text(
            json.dumps({"text_pred": {h: 0}, "cache_binding": {}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            base.PredCache(
                path,
                binding={},
                require_complete_binding=True,
                forbid_historical_namespace=True,
            )

    def test_lock_b_rejects_all_zero_plan_hash(self) -> None:
        tok = ftg._actual_tokenizer_fingerprints()
        if tok is None:
            self.skipTest("tokenizer missing")
        # Ensure registry present
        runner.build_condition_registry()
        runner.save_json(
            runner.OUT / "FINAL_CONDITION_REGISTRY.json",
            runner.build_condition_registry(),
        )
        payload = runner.build_coherent_lock_b_payload_for_validation(ROOT, tok=tok)
        payload["final_evaluation_plan_fingerprint"] = "0" * 64
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["unlocked_for_final_test"])
        self.assertTrue(
            any("final_evaluation_plan_fingerprint_all_zero_rejected" in i for i in out["issues"])
        )


if __name__ == "__main__":
    unittest.main()

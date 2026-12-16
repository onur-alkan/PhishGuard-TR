#!/usr/bin/env python3
"""FINAL_EXECUTOR_RUNTIME_FIX local acceptance."""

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
import perturbation_engine as pe  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402
import run_final_evaluation_corrected_v2 as runner  # noqa: E402


class PerturbationAccountingTest(unittest.TestCase):
    def test_mean_realized_edit_rate_is_mean_of_per_record_rates(self) -> None:
        design = pe.load_design(ROOT)
        texts = ["Merhaba Dünya Test", "Ödeme linki tıklayın", "x"]
        ids = [1, 2, 3]
        out, pa = runner.perturb_texts(
            texts,
            ids,
            protocol="normal",
            method_id="case_change",
            severity="low",
            design=design,
        )
        self.assertEqual(len(out), 3)
        rates = []
        for text, rid in zip(texts, ids):
            _nt, meta = pec.perturb_record_corrected(
                text=text,
                record_id=rid,
                protocol="normal",
                method_id="case_change",
                severity="low",
                design=design,
            )
            rates.append(float(meta["realized_edit_rate"]))
        expected_mean = sum(rates) / len(rates)
        self.assertAlmostEqual(pa["mean_realized_edit_rate"], expected_mean)
        # Changed-record fraction is separate and may differ from mean rate.
        self.assertIn("changed_record_fraction", pa)
        self.assertEqual(pa["n_changed"] + pa["n_unchanged"], 3)


class SequentialGpuLifecycleTest(unittest.TestCase):
    def test_ordered_keys_classical_then_berturk(self) -> None:
        keys = runner.ordered_model_protocol_keys()
        self.assertEqual(keys[0][0], "word_tfidf_logreg")
        self.assertEqual(keys[2][0], "char_tfidf_linearsvc")
        self.assertEqual(keys[4], ("berturk", "normal"))
        self.assertEqual(keys[5], ("berturk", "heldout"))
        acquired: list[str] = []
        released: list[str] = []
        concurrent = 0
        peak = 0

        def acq(m: str, p: str):
            nonlocal concurrent, peak
            if m == "berturk":
                concurrent += 1
                peak = max(peak, concurrent)
                acquired.append(f"{m}|{p}")
            return runner._dummy_predict, "b" * 64

        def rel(m: str, p: str):
            nonlocal concurrent
            if m == "berturk":
                concurrent -= 1
                released.append(f"{m}|{p}")

        td = Path(tempfile.mkdtemp(prefix="gpu_life_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        registry = runner.build_condition_registry()
        # Tiny subset: filter registry to one clean per model/protocol to keep fast
        slim = dict(registry)
        slim["conditions"] = [r for r in registry["conditions"] if r["kind"] == "clean"]
        slim["n_conditions"] = len(slim["conditions"])
        protocol_data = {
            "normal": {"texts": ["a", "bb"], "labels": [0, 1], "ids": [1, 2]},
            "heldout": {"texts": ["c", "dd"], "labels": [0, 1], "ids": [3, 4]},
        }
        evidence = runner.run_final_condition_loop(
            registry=slim,
            out_dir=td,
            protocol_data=protocol_data,
            acquire_predictor=acq,
            release_predictor=rel,
            final_cfg_fp="d" * 64,
            tokenizer_artifact_fp="c" * 64,
            use_pred_cache=False,
            cache_bindings=None,
            thermal=False,
        )
        self.assertEqual(evidence["completed"], 6)
        self.assertEqual(acquired, ["berturk|normal", "berturk|heldout"])
        self.assertEqual(released, ["berturk|normal", "berturk|heldout"])
        self.assertLessEqual(peak, 1)


class FinalRuntimePreflightTest(unittest.TestCase):
    def test_preflight_matches_frozen_fingerprint(self) -> None:
        out = runner.final_runtime_preflight(root=ROOT)
        self.assertTrue(out["ok"])
        self.assertEqual(out["validation_n_conditions"], 666)
        self.assertEqual(
            out["validation_condition_set_fingerprint"],
            ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
        )
        self.assertEqual(
            out["registry_sha256"], ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256
        )
        for key in (
            "experiment_data_py",
            "training_metrics_py",
            "thermal_guard_py",
            "run_r10_r11_validation_py",
            "run_final_evaluation_corrected_v2_py",
        ):
            self.assertIn(key, out["runtime_dependency_hashes"])
        self.assertTrue(out["disk_budget"]["sufficient_vs_8gib_floor"])

    def test_thermal_tick_writes_final_namespace(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="therm_ns_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        guard = mock.Mock()
        decision = mock.Mock(action="continue", reason="ok", celsius=40.0)
        guard.check_batch_boundary.return_value = decision
        with mock.patch.object(runner, "get_final_thermal", return_value=guard):
            runner.final_thermal_boundary_tick(where="condition:x", out_dir=td)
        # No pause file written on continue
        self.assertFalse((td / "PAUSE_REQUESTED.json").is_file())
        # Historical validation OUT must not be used by final tick helper path
        self.assertNotEqual(str(runner.OUT), str(Path("results/r10_r11_validation")))


class SyntheticResumeAndAccessTest(unittest.TestCase):
    def test_synthetic_then_full_resume(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="synth_resume_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        first = runner.execute_synthetic(out_dir=td)
        self.assertEqual(first["completed"], 186)
        second = runner.execute_synthetic(out_dir=td)
        self.assertEqual(second["completed"], 186)
        self.assertEqual(second["resumed"], 186)
        self.assertEqual(second["identity_reused"], 0)

    def test_production_blocked_without_lock_b(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            runner.main(["--execute"])
        self.assertIn("requires Lock B unlock", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

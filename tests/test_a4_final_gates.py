#!/usr/bin/env python3
"""Targeted regressions for A4 final-gate defects (synthetic + staging checks)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import a4_condition_integrity as aci  # noqa: E402
import a4_gate_remediation as agr  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402

try:
    import run_r10_r11_validation as base  # noqa: E402
except ImportError:  # standalone package may omit heavy runner deps
    base = None  # type: ignore[assignment]


STAGE_COND = ROOT / "results/r10_r11_validation_corrected_v2/conditions"
UNAVAILABLE_STANDALONE_DEPS = (
    "run_r10_r11_validation (+ experiment_data transitive deps) when omitted from review ZIP"
)


def _minimal_r10_payload(**overrides):
    payload = {
        "condition_id": "word_tfidf_logreg|normal|controlled_typos|low",
        "model_id": "word_tfidf_logreg",
        "protocol": "normal",
        "method_id": "controlled_typos",
        "severity": "low",
        "normalization": None,
        "model_artifact_sha256": "a" * 64,
        "input_fingerprint": "b" * 64,
        "input_fingerprint_v2": "c" * 64,
        "engine_version": pec.ENGINE_VERSION,
        "reevaluation": True,
        "perturbation_accounting": {
            "n_changed": 2,
            "n_unchanged": 0,
            "mean_realized_edit_rate": 0.5,
            "skipped_edits_sum": 0,
        },
        "metrics": {
            "scope": "VALIDATION",
            "final_test_used": False,
            "n": 2,
            "macro_f1": 1.0,
            "accuracy": 1.0,
            "confusion_matrix": {
                "order": ["legitimate", "phishing"],
                "matrix": [[1, 0], [0, 1]],
                "fp_legitimate_to_phishing": 0,
                "fn_phishing_to_legitimate": 0,
            },
            "per_class": {
                "legitimate": {
                    "tp": 1,
                    "fp": 0,
                    "fn": 0,
                    "support": 1,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                },
                "phishing": {
                    "tp": 1,
                    "fp": 0,
                    "fn": 0,
                    "support": 1,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                },
            },
        },
    }
    payload.update(overrides)
    return payload


class TryLoadCompletedStrictTest(unittest.TestCase):
    def _write(self, obj: dict) -> Path:
        td = Path(tempfile.mkdtemp(prefix="a4_try_load_"))
        path = td / "cond.json"
        path.write_text(json.dumps(obj), encoding="utf-8")
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        return path

    def test_accepts_complete_payload(self):
        obj = _minimal_r10_payload()
        path = self._write(obj)
        got = agr.try_load_completed_strict(path, obj["condition_id"])
        self.assertIsNotNone(got)

    def test_rejects_bad_scope(self):
        obj = _minimal_r10_payload()
        obj["metrics"]["scope"] = "TEST"
        path = self._write(obj)
        self.assertIsNone(agr.try_load_completed_strict(path, obj["condition_id"]))

    def test_rejects_nonfinite_metric(self):
        obj = _minimal_r10_payload()
        obj["metrics"]["macro_f1"] = float("nan")
        # CM recompute will also fail; either way must reject
        path = self._write(obj)
        self.assertIsNone(agr.try_load_completed_strict(path, obj["condition_id"]))

    def test_rejects_missing_accounting(self):
        obj = _minimal_r10_payload()
        del obj["perturbation_accounting"]
        path = self._write(obj)
        self.assertIsNone(agr.try_load_completed_strict(path, obj["condition_id"]))

    def test_rejects_wrong_model_sha(self):
        obj = _minimal_r10_payload()
        path = self._write(obj)
        self.assertIsNone(
            agr.try_load_completed_strict(
                path, obj["condition_id"], expected_model_sha256="d" * 64
            )
        )

    def test_rejects_wrong_class_support(self):
        obj = _minimal_r10_payload()
        path = self._write(obj)
        self.assertIsNone(
            agr.try_load_completed_strict(
                path, obj["condition_id"], expected_class_support=(9, 9)
            )
        )


class PredCacheBindingEqualityTest(unittest.TestCase):
    @unittest.skipIf(base is None, f"skip: {UNAVAILABLE_STANDALONE_DEPS}")
    def test_load_requires_full_binding_equality(self):
        td = Path(tempfile.mkdtemp(prefix="a4_cache_bind_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        path = td / "cache.json"
        binding = base.make_cache_binding(
            checkpoint_sha256="a" * 64,
            protocol="normal",
            tokenizer_config_fingerprint="b" * 64,
            max_seq_length=128,
            padding="max_length",
            truncation=True,
            fp16=False,
            batch_size=2,
            device="cuda",
            engine_version=pec.ENGINE_VERSION,
            schema="berturk_pred_cache_binding_v2_corrected",
        )
        path.write_text(
            json.dumps({"text_pred": {}, "cache_binding": binding}),
            encoding="utf-8",
        )
        # Exact match OK
        base.PredCache(path, binding=dict(binding))
        # Any field mismatch fails
        bad = dict(binding)
        bad["batch_size"] = 8
        with self.assertRaises(ValueError) as ctx:
            base.PredCache(path, binding=bad)
        self.assertIn("cache_binding_mismatch", str(ctx.exception))


class StagingAccountingGateTest(unittest.TestCase):
    @unittest.skipUnless(STAGE_COND.is_dir(), "staging conditions unavailable")
    def test_all_controlled_typos_r10_have_accounting(self):
        missing = []
        for p in STAGE_COND.glob("*__controlled_typos__*.json"):
            if "__norm_" in p.name:
                continue
            o = json.loads(p.read_text(encoding="utf-8"))
            if o.get("normalization") is not None:
                continue
            try:
                agr.require_perturbation_accounting(o)
            except aci.ConditionIntegrityError:
                missing.append(o.get("condition_id"))
        self.assertEqual(missing, [])

    @unittest.skipUnless(STAGE_COND.is_dir(), "staging conditions unavailable")
    def test_case_change_accounting_refreshed_rate(self):
        # After refresh, mean rate should match corrected engine (not historical 0.689...)
        p = STAGE_COND / "berturk__normal__case_change__high.json"
        if not p.is_file():
            self.skipTest("missing case_change condition")
        o = json.loads(p.read_text(encoding="utf-8"))
        rate = float(o["perturbation_accounting"]["mean_realized_edit_rate"])
        self.assertTrue(math.isfinite(rate))
        self.assertNotAlmostEqual(rate, 0.6896972075110273, places=6)


class LockBPrepSchemaTest(unittest.TestCase):
    def test_schema_prep_exists_and_lock_b_absent(self):
        schema = ROOT / "results/r6/r6_final_evaluation_lock_B_SCHEMA_PREP.json"
        if not schema.is_file():
            self.skipTest("schema prep not written yet")
        obj = json.loads(schema.read_text(encoding="utf-8"))
        self.assertTrue(obj.get("do_not_create_yet"))
        self.assertEqual(obj.get("create_lock_b_now"), False)
        self.assertFalse(ftg.lock_b_status(ROOT).get("present"))

    def test_malformed_lock_b_payload_fail_closed(self):
        payload = {
            "status": "LOCKED",
            "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
            "unlock_final_test": True,
            "selected_hyperparameters": {},
            "checkpoint_fingerprints": {},
            "validation_selection_evidence": {},
        }
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["unlocked_for_final_test"])
        self.assertFalse(out["ok"])


class TokenizerFingerprintTest(unittest.TestCase):
    def test_config_fingerprint_stable(self):
        a = agr.tokenizer_artifact_fingerprint(None, checkpoint_id="dbmdz/bert-base-turkish-cased", max_len=128)
        b = agr.tokenizer_artifact_fingerprint(None, checkpoint_id="dbmdz/bert-base-turkish-cased", max_len=128)
        self.assertEqual(a["tokenizer_config_fingerprint"], b["tokenizer_config_fingerprint"])
        self.assertFalse(a["tokenizer_artifacts_available"])


if __name__ == "__main__":
    unittest.main()

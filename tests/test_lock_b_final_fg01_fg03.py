#!/usr/bin/env python3
"""FG-01 / FG-02 / FG-03 targeted regressions (synthetic fixtures only)."""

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

import a4_gate_remediation as agr  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402
import training_common as tc  # noqa: E402


def _sha_file(path: Path) -> str:
    return ftg._sha256_file(path)


def _real_selection_hps(root: Path) -> dict:
    out = {}
    for key, meta in ftg.LOCK_B_ARTIFACT_PATHS.items():
        report = json.loads((root / meta["selection_report"]).read_text(encoding="utf-8"))
        hp = report.get("selected_hyperparameters") or report.get("selected_config")
        out[key] = hp
    return out


def _real_checkpoint_fps(root: Path) -> dict:
    auth = json.loads(
        (root / "results/r7_r9/a3_artifact_fingerprints.json").read_text(encoding="utf-8")
    )
    return {k: auth[k]["sha256"] for k in ftg.REQUIRED_LOCK_B_SELECTION_KEYS}


def _real_validation_evidence(root: Path) -> dict:
    out = {}
    for key, meta in ftg.LOCK_B_ARTIFACT_PATHS.items():
        report_path = root / meta["selection_report"]
        report = json.loads(report_path.read_text(encoding="utf-8"))
        vm = report.get("validation_metrics") or {}
        macro = (report.get("selection") or {}).get("macro_f1")
        if macro is None:
            macro = vm.get("macro_f1")
        cm = vm.get("confusion_matrix")
        if isinstance(cm, dict):
            matrix = cm.get("matrix")
        else:
            matrix = cm
        out[key] = {
            "macro_f1": macro,
            "n": vm.get("n"),
            "confusion_matrix": matrix,
            "selection_report_sha256": _sha_file(report_path),
        }
    return out


def _policy_blocks(root: Path) -> tuple[dict, dict]:
    cfg = root / "results/r6/r6_protocol_config.json"
    pert = root / "results/r6/r6_perturbation_design.json"
    cfg_o = json.loads(cfg.read_text(encoding="utf-8"))
    pert_o = json.loads(pert.read_text(encoding="utf-8"))
    return (
        {
            "sha256": _sha_file(cfg),
            "content": {
                "input_policy": cfg_o.get("input_policy"),
                "split_seed": cfg_o.get("split_seed"),
                "models": cfg_o.get("models"),
            },
        },
        {
            "sha256": _sha_file(pert),
            "content": {
                "methods": pert_o.get("methods"),
                "design_status": pert_o.get("design_status"),
            },
        },
    )


def _coherent_lock_b_payload(root: Path) -> dict:
    norm_pol, pert_pol = _policy_blocks(root)
    tok = ftg._actual_tokenizer_fingerprints()
    if tok is None:
        raise unittest.SkipTest("tokenizer_artifacts_missing_on_disk")
    # Ensure registry artifact exists for on-disk comparison.
    reg_path = root / "results/final_evaluation_corrected_v2/FINAL_CONDITION_REGISTRY.json"
    if not reg_path.is_file():
        raise unittest.SkipTest("final_condition_registry_missing")
    return {
        "status": "LOCKED",
        "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
        "schema": ftg.LOCK_B_SCHEMA_CORRECTED_V2,
        "validation_stage_status": "COMPLETED_CORRECTED_V2",
        "selected_hyperparameters": _real_selection_hps(root),
        "checkpoint_fingerprints": _real_checkpoint_fps(root),
        "validation_selection_evidence": _real_validation_evidence(root),
        "normalization_policy": norm_pol,
        "perturbation_severity_config": pert_pol,
        "lock_a_config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
        "lock_a_perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
        "corrected_validation_evidence_fingerprint": ftg.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
        "corrected_engine_source_sha256": agr.engine_source_sha256(root),
        "runtime_dependency_hashes": ftg._actual_runtime_dependency_hashes(root),
        "normalization_winners": dict(ftg.EXPECTED_NORMALIZATION_WINNERS),
        "partition_fingerprints": dict(ftg.EXPECTED_PARTITION_FINGERPRINTS),
        "final_evaluation_plan_fingerprint": ftg.EXPECTED_FINAL_EVALUATION_PLAN_SHA256,
        "final_condition_registry_fingerprint": ftg.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
        "final_evaluation_tokenizer_artifacts": {
            "tokenizer_config_fingerprint": tok["tokenizer_config_fingerprint"],
            "tokenizer_artifact_fingerprint": tok["tokenizer_artifact_fingerprint"],
        },
        "independent_a4_approval_evidence": {
            "status": "APPROVED",
            "review_zip_sha256": ftg.EXPECTED_INDEPENDENT_A4_APPROVAL_REVIEW_ZIP_SHA256,
        },
        "final_test_authorization": {
            "authorize_final_test": True,
            "training_paths_remain_blocked": True,
        },
        "final_evaluation_config": {
            "engine_version": pec.ENGINE_VERSION,
            "use_only_selected_normalization": True,
            "repeat_full_candidate_search_on_final_test": False,
            "final_test_scored": False,
            "scope": "FINAL_TEST",
        },
    }


class FG01LockBValidatorTest(unittest.TestCase):
    def test_coherent_evidence_unlocks_final_path_only(self) -> None:
        payload = _coherent_lock_b_payload(ROOT)
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertTrue(out["ok"], out["issues"][:12])
        self.assertTrue(out["unlocked_for_final_test"])
        # Training still blocked even if Lock B would unlock final path.
        with mock.patch.object(ftg, "lock_b_status", return_value=out | {"present": True}):
            with self.assertRaises(ftg.FinalTestAccessError):
                ftg.assert_training_partitions_only(["test"], root=ROOT)
        with mock.patch.object(
            ftg,
            "lock_b_status",
            return_value={
                "present": True,
                "unlocked_for_final_test": True,
                "issues": [],
            },
        ):
            allowed = ftg.assert_final_evaluation_access(["test"], root=ROOT)
            self.assertTrue(allowed["ok"])

    def test_missing_approval_blocked(self) -> None:
        payload = _coherent_lock_b_payload(ROOT)
        payload["independent_a4_approval_evidence"] = {"status": "PENDING", "review_zip_sha256": "a" * 64}
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["unlocked_for_final_test"])
        self.assertTrue(any("independent_a4_approval_not_approved" in i for i in out["issues"]))

    def test_tampered_evidence_fingerprint_blocked(self) -> None:
        payload = _coherent_lock_b_payload(ROOT)
        payload["corrected_validation_evidence_fingerprint"] = "0" * 64
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["ok"])
        self.assertTrue(
            any(
                ("corrected_validation_evidence_fingerprint_mismatch" in i)
                or ("corrected_validation_evidence_fingerprint_all_zero_rejected" in i)
                for i in out["issues"]
            )
        )

    def test_all_zero_runtime_and_plan_hashes_rejected(self) -> None:
        payload = _coherent_lock_b_payload(ROOT)
        payload["runtime_dependency_hashes"] = {
            k: "0" * 64 for k in ftg.RUNTIME_DEPENDENCY_REL_PATHS
        }
        payload["final_evaluation_plan_fingerprint"] = "0" * 64
        payload["final_evaluation_tokenizer_artifacts"] = {
            "tokenizer_config_fingerprint": "0" * 64,
            "tokenizer_artifact_fingerprint": "0" * 64,
        }
        payload["independent_a4_approval_evidence"] = {
            "status": "APPROVED",
            "review_zip_sha256": "0" * 64,
        }
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["unlocked_for_final_test"])
        blob = " ".join(out["issues"])
        self.assertIn("all_zero_rejected", blob)

    def test_stale_winner_blocked(self) -> None:
        payload = _coherent_lock_b_payload(ROOT)
        payload["normalization_winners"]["berturk_normal"] = "identity"
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["unlocked_for_final_test"])
        self.assertTrue(any("normalization_winner_mismatch:berturk_normal" in i for i in out["issues"]))


class FG02FinalPredCacheTest(unittest.TestCase):
    def test_missing_binding_rejected_before_consume(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="fg02_miss_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        path = td / "cache.json"
        # Legacy-style cache without binding (would be accepted by non-final PredCache).
        h = base.PredCache.thash("hello")
        path.write_text(json.dumps({"text_pred": {h: 1}}), encoding="utf-8")
        binding = {
            "schema": "berturk_final_pred_cache_binding_v1",
            "scope": "FINAL_TEST",
            "checkpoint_sha256": "a" * 64,
            "protocol": "normal",
            "tokenizer_config_fingerprint": "b" * 64,
            "tokenizer_artifact_fingerprint": "c" * 64,
            "final_evaluation_config_fingerprint": "d" * 64,
            "engine_version": pec.ENGINE_VERSION,
            "max_seq_length": 128,
            "padding": "max_length",
            "truncation": True,
            "fp16": False,
            "batch_size": 2,
            "device": "cuda",
            "tokenizer_revision_pinned": False,
        }
        with self.assertRaises(ValueError) as ctx:
            base.PredCache(
                path,
                binding=binding,
                require_complete_binding=True,
                forbid_historical_namespace=True,
            )
        self.assertIn("final_cache_missing_binding", str(ctx.exception))

    def test_mismatched_binding_rejected(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="fg02_mis_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        path = td / "cache.json"
        binding = {
            "schema": "berturk_final_pred_cache_binding_v1",
            "scope": "FINAL_TEST",
            "checkpoint_sha256": "a" * 64,
            "protocol": "normal",
            "tokenizer_config_fingerprint": "b" * 64,
            "tokenizer_artifact_fingerprint": "c" * 64,
            "final_evaluation_config_fingerprint": "d" * 64,
            "engine_version": pec.ENGINE_VERSION,
            "max_seq_length": 128,
            "padding": "max_length",
            "truncation": True,
            "fp16": False,
            "batch_size": 2,
            "device": "cuda",
            "tokenizer_revision_pinned": False,
        }
        path.write_text(
            json.dumps({"text_pred": {}, "cache_binding": binding}),
            encoding="utf-8",
        )
        bad = dict(binding)
        bad["batch_size"] = 8
        with self.assertRaises(ValueError) as ctx:
            base.PredCache(
                path,
                binding=bad,
                require_complete_binding=True,
                forbid_historical_namespace=True,
            )
        self.assertIn("cache_binding_mismatch", str(ctx.exception))

    def test_valid_binding_loads(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="fg02_ok_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        path = td / "cache.json"
        binding = {
            "schema": "berturk_final_pred_cache_binding_v1",
            "scope": "FINAL_TEST",
            "checkpoint_sha256": "a" * 64,
            "protocol": "normal",
            "tokenizer_config_fingerprint": "b" * 64,
            "tokenizer_artifact_fingerprint": "c" * 64,
            "final_evaluation_config_fingerprint": "d" * 64,
            "engine_version": pec.ENGINE_VERSION,
            "max_seq_length": 128,
            "padding": "max_length",
            "truncation": True,
            "fp16": False,
            "batch_size": 2,
            "device": "cuda",
            "tokenizer_revision_pinned": False,
        }
        h = base.PredCache.thash("x")
        path.write_text(
            json.dumps({"text_pred": {h: 0}, "cache_binding": binding}),
            encoding="utf-8",
        )
        cache = base.PredCache(
            path,
            binding=binding,
            require_complete_binding=True,
            forbid_historical_namespace=True,
        )
        preds, missing = cache.lookup_many(["x"])
        self.assertEqual(preds, [0])
        self.assertEqual(missing, [])

    def test_empty_cache_binding_rejected_before_consume(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="fg02_empty_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        path = td / "cache.json"
        h = base.PredCache.thash("hello")
        path.write_text(
            json.dumps({"text_pred": {h: 1}, "cache_binding": {}}),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError) as ctx:
            base.PredCache(
                path,
                binding={},
                require_complete_binding=True,
                forbid_historical_namespace=True,
            )
        self.assertIn("final_cache_binding_empty_or_not_dict", str(ctx.exception))


def _final_r11_payload(**over) -> dict:
    payload = {
        "condition_id": "word_tfidf_logreg|normal|controlled_typos|low|norm:turkish_lower",
        "model_id": "word_tfidf_logreg",
        "protocol": "normal",
        "method_id": "controlled_typos",
        "severity": "low",
        "normalization": "turkish_lower",
        "model_artifact_sha256": "a" * 64,
        "input_fingerprint": "b" * 64,
        "input_fingerprint_v2": "c" * 64,
        "engine_version": pec.ENGINE_VERSION,
        "normalization_gain_pp": 0.0,
        "metrics": {
            "scope": "FINAL_TEST",
            "final_test_used": True,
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
    payload.update(over)
    return payload


class FG03FinalResumeTest(unittest.TestCase):
    def test_rejects_absurd_gain_even_if_file_exists(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="fg03_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        obj = _final_r11_payload(normalization_gain_pp=999.0)
        path = td / "c.json"
        path.write_text(json.dumps(obj), encoding="utf-8")
        got = agr.try_load_final_completed(
            path,
            obj["condition_id"],
            expected_model_id="word_tfidf_logreg",
            expected_protocol="normal",
            expected_model_sha256="a" * 64,
            expected_input_fingerprint="b" * 64,
            expected_input_fingerprint_v2="c" * 64,
            expected_class_support=(1, 1),
            identity_clean_macro_f1=1.0,
            pert_macro_f1_for_gain=1.0,
        )
        self.assertIsNone(got)

    def test_accepts_consistent_gain(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="fg03ok_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        obj = _final_r11_payload(normalization_gain_pp=0.0)
        path = td / "c.json"
        path.write_text(json.dumps(obj), encoding="utf-8")
        got = agr.try_load_final_completed(
            path,
            obj["condition_id"],
            expected_model_id="word_tfidf_logreg",
            expected_protocol="normal",
            expected_model_sha256="a" * 64,
            expected_input_fingerprint="b" * 64,
            expected_input_fingerprint_v2="c" * 64,
            expected_class_support=(1, 1),
            identity_clean_macro_f1=1.0,
            pert_macro_f1_for_gain=1.0,
        )
        self.assertIsNotNone(got)

    def test_rejects_validation_scope_on_final_resume(self) -> None:
        td = Path(tempfile.mkdtemp(prefix="fg03scope_"))
        self.addCleanup(lambda: __import__("shutil").rmtree(td, ignore_errors=True))
        obj = _final_r11_payload()
        obj["metrics"]["scope"] = "VALIDATION"
        obj["metrics"]["final_test_used"] = False
        path = td / "c.json"
        path.write_text(json.dumps(obj), encoding="utf-8")
        got = agr.try_load_final_completed(
            path,
            obj["condition_id"],
            expected_model_id="word_tfidf_logreg",
            expected_protocol="normal",
            expected_model_sha256="a" * 64,
            expected_input_fingerprint="b" * 64,
            expected_input_fingerprint_v2="c" * 64,
            expected_class_support=(1, 1),
            identity_clean_macro_f1=1.0,
            pert_macro_f1_for_gain=1.0,
        )
        self.assertIsNone(got)


class LegacyLockBNegativeStillBlocked(unittest.TestCase):
    def test_bare_unlock_without_schema_blocked(self) -> None:
        payload = {
            "status": "LOCKED",
            "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
            "unlock_final_test": True,
            "selected_hyperparameters": {},
            "checkpoint_fingerprints": {},
            "validation_selection_evidence": {},
            "final_evaluation_config": {"note": "x"},
            "lock_a_config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
            "lock_a_perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
        }
        out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["unlocked_for_final_test"])
        self.assertTrue(
            any("unlock_final_test_forbidden_without_corrected_v2_schema" in i for i in out["issues"])
        )


if __name__ == "__main__":
    unittest.main()

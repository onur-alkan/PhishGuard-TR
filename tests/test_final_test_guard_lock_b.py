#!/usr/bin/env python3
"""A3-01 Lock B fail-closed regressions (synthetic Lock B payloads)."""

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


def _fake_lock_b(**over) -> dict:
    selected = {
        k: {"learning_rate": 3e-5, "max_seq_length": 128, "physical_batch_size": 8, "gradient_accumulation_steps": 1}
        if "berturk" in k
        else (
            {
                "word_ngram_range": [1, 2],
                "min_df": 5,
                "max_features": 50000,
                "C": 4.0,
                "class_weight": "balanced",
            }
            if "word_" in k
            else {
                "char_ngram_range": [3, 5],
                "min_df": 2,
                "max_features": 150000,
                "C": 1.0,
                "class_weight": None,
            }
        )
        for k in ftg.REQUIRED_LOCK_B_SELECTION_KEYS
    }
    base = {
        "status": "LOCKED",
        "unlock_final_test": True,
        "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
        "selected_hyperparameters": selected,
        "checkpoint_fingerprints": {k: "x" * 32 for k in ftg.REQUIRED_LOCK_B_SELECTION_KEYS},
        "validation_selection_evidence": {
            k: {"macro_f1": 0.9, "n": 10, "confusion_matrix": [[1, 0], [0, 1]]}
            for k in ftg.REQUIRED_LOCK_B_SELECTION_KEYS
        },
        "perturbation_severity_config": {"note": "nonempty"},
        "normalization_policy": {"note": "nonempty"},
        "final_evaluation_config": {"note": "nonempty"},
        "lock_a_config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
        "lock_a_perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
    }
    base.update(over)
    return base


class LockBFailClosedTest(unittest.TestCase):
    def test_short_hashes_and_nonsense_rejected(self) -> None:
        payload = _fake_lock_b()
        with mock.patch.object(
            ftg,
            "verify_lock_a_integrity",
            return_value={
                "ok": True,
                "config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
                "perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
            },
        ):
            out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["ok"])
        self.assertFalse(out["unlocked_for_final_test"])
        joined = ",".join(out["issues"])
        self.assertIn("checkpoint_fp_invalid", joined)
        self.assertIn("unlock_final_test_forbidden_without_corrected_v2_schema", joined)
        self.assertTrue(len(out["issues"]) > 0)

    def test_nonsense_berturk_hparams_rejected(self) -> None:
        payload = _fake_lock_b()
        payload["selected_hyperparameters"]["berturk_normal"] = {"foo": "bar"}
        payload["checkpoint_fingerprints"] = {
            k: "a" * 64 for k in ftg.REQUIRED_LOCK_B_SELECTION_KEYS
        }
        with mock.patch.object(
            ftg,
            "verify_lock_a_integrity",
            return_value={
                "ok": True,
                "config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
                "perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
            },
        ):
            out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["ok"])
        self.assertTrue(any("missing_hp_field:berturk_normal" in i for i in out["issues"]))

    def test_training_path_never_opens_test_even_if_lock_b_claims_ok(self) -> None:
        with mock.patch.object(
            ftg,
            "lock_b_status",
            return_value={"present": True, "unlocked_for_final_test": True},
        ):
            with self.assertRaises(ftg.FinalTestAccessError) as ctx:
                ftg.assert_training_partitions_only(["test"], root=ROOT)
            self.assertIn("final_test_blocked_on_training_path", str(ctx.exception))

    def test_r10_placeholder_evidence_rejected(self) -> None:
        payload = _fake_lock_b(r10_evidence={"scores": {"fake": 1.0}})
        payload["checkpoint_fingerprints"] = {
            k: "a" * 64 for k in ftg.REQUIRED_LOCK_B_SELECTION_KEYS
        }
        with mock.patch.object(
            ftg,
            "verify_lock_a_integrity",
            return_value={
                "ok": True,
                "config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
                "perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
            },
        ):
            out = ftg.validate_lock_b_evidence(payload, root=ROOT)
        self.assertFalse(out["ok"])
        self.assertTrue(any("r10_evidence_not_accepted" in i for i in out["issues"]))


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""A4-06 fail-closed condition resume validation (synthetic)."""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import a4_condition_integrity as aci  # noqa: E402


def _good() -> dict:
    return {
        "condition_id": "berturk|heldout|clean",
        "model_id": "berturk",
        "protocol": "heldout",
        "method_id": None,
        "severity": None,
        "normalization": None,
        "model_artifact_sha256": "a" * 64,
        "input_fingerprint": "b" * 64,
        "metrics": {
            "scope": "VALIDATION",
            "final_test_used": False,
            "n": 4,
            "accuracy": 1.0,
            "macro_f1": 1.0,
            "per_class": {
                "legitimate": {
                    "support": 2,
                    "tp": 2,
                    "fp": 0,
                    "fn": 0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                },
                "phishing": {
                    "support": 2,
                    "tp": 2,
                    "fp": 0,
                    "fn": 0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1": 1.0,
                },
            },
            "confusion_matrix": {
                "order": ["legitimate", "phishing"],
                "matrix": [[2, 0], [0, 2]],
            },
        },
    }


class ConditionIntegrityTest(unittest.TestCase):
    def test_good_passes(self) -> None:
        rep = aci.validate_condition_record(
            _good(),
            expected_condition_id="berturk|heldout|clean",
            require_input_fingerprint=True,
        )
        self.assertTrue(rep["ok"])

    def test_wrong_condition_id(self) -> None:
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(
                _good(), expected_condition_id="berturk|normal|clean"
            )

    def test_protocol_conflicts_condition_id(self) -> None:
        bad = copy.deepcopy(_good())
        bad["protocol"] = "normal"
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad)

    def test_wrong_scope(self) -> None:
        bad = copy.deepcopy(_good())
        bad["metrics"]["scope"] = "TEST"
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad)

    def test_final_test_used_true(self) -> None:
        bad = copy.deepcopy(_good())
        bad["metrics"]["final_test_used"] = True
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad)

    def test_nan_macro_rejected(self) -> None:
        bad = copy.deepcopy(_good())
        bad["metrics"]["macro_f1"] = float("nan")
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad)

    def test_fractional_cm_rejected(self) -> None:
        bad = copy.deepcopy(_good())
        bad["metrics"]["confusion_matrix"]["matrix"] = [[2.5, 0], [0, 2]]
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad)

    def test_reversed_cm_order_rejected(self) -> None:
        bad = copy.deepcopy(_good())
        bad["metrics"]["confusion_matrix"]["order"] = ["phishing", "legitimate"]
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad)

    def test_missing_artifact_when_required(self) -> None:
        bad = copy.deepcopy(_good())
        del bad["model_artifact_sha256"]
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad, require_model_sha=True)

    def test_missing_input_hash_when_required(self) -> None:
        bad = copy.deepcopy(_good())
        del bad["input_fingerprint"]
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_condition_record(bad, require_input_fingerprint=True)

    def test_empty_registry_rejected(self) -> None:
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_normalization_registry({}, expected_fingerprint="x")

    def test_registry_fingerprint_must_match(self) -> None:
        import test_time_normalization as ttn

        reg = ttn.locked_registry()
        aci.validate_normalization_registry(
            reg, expected_fingerprint=reg["registry_sha256"]
        )
        bad = copy.deepcopy(reg)
        bad["registry_sha256"] = "0" * 64
        with self.assertRaises(aci.ConditionIntegrityError):
            aci.validate_normalization_registry(
                bad, expected_fingerprint=reg["registry_sha256"]
            )


class CorrectedPerturbationBehaviorTest(unittest.TestCase):
    def test_corrected_tr_q_letters_only(self) -> None:
        import perturbation_engine_corrected_candidate as pec

        self.assertTrue(all(ch.isalpha() for ch in pec.TR_Q_NEIGHBORS_CORRECTED["ç"]))
        self.assertNotIn(".", pec.TR_Q_NEIGHBORS_CORRECTED["ç"])

    def test_corrected_case_applies_original_spans(self) -> None:
        import random
        import perturbation_engine as pe
        import perturbation_engine_corrected_candidate as pec

        design = pe.load_design(ROOT)
        text = "Alpha Beta Gamma"
        out, acct = pec.apply_case_change_corrected(
            text, "high", random.Random(0), design
        )
        self.assertIn("n_edits_applied", acct)
        self.assertEqual(
            acct["realized_edit_rate"],
            acct["n_edits_applied"] / max(1, acct["n_candidates"]),
        )
        self.assertIsInstance(out, str)

    def test_forced_triple_delete_does_not_empty_token(self) -> None:
        import perturbation_engine_corrected_candidate as pec

        # Three-letter token + 97 more letters (single token of length 100).
        text = "abc" + ("x" * 97)
        out, acct = pec.apply_controlled_typos_corrected_forced(
            text,
            positions=[0, 1, 2],
            ops=["delete", "delete", "delete"],
        )
        # Evolving length: start 100; after deletes remaining >= 97; token not empty.
        self.assertGreaterEqual(len(out), 97)
        self.assertTrue(out.isalpha())
        self.assertEqual(acct["n_edits_applied"], 3)
        self.assertNotEqual(out, "")


if __name__ == "__main__":
    unittest.main()

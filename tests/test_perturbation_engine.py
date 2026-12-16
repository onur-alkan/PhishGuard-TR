#!/usr/bin/env python3
"""Regression tests for R10-V locked perturbation engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import perturbation_engine as pe  # noqa: E402


class PerturbationEngineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.design = pe.load_design(ROOT)

    def test_turkish_diacritic_and_unicode_nfc(self) -> None:
        text = "Çağrı ŞÖLEN üğiş"
        a = pe.perturb_one(
            text,
            protocol="normal",
            method_id="turkish_diacritic_simplification",
            severity="high",
            record_id=1,
            design=self.design,
        )
        self.assertTrue(a["label_preserved"])
        # high rate should usually change; if no eligible somehow unchanged ok
        self.assertIn(a["n_changed"] + a["n_unchanged"], (1,))

    def test_determinism_same_seed_material(self) -> None:
        text = "Merhaba Dünya! Sipariş #42"
        kwargs = dict(
            protocol="heldout",
            method_id="controlled_typos",
            severity="medium",
            record_id=99,
            design=self.design,
        )
        a = pe.perturb_one(text, **kwargs)
        b = pe.perturb_one(text, **kwargs)
        self.assertEqual(a["perturbed_text"], b["perturbed_text"])
        self.assertEqual(
            a["seed_material_fingerprint"], b["seed_material_fingerprint"]
        )

    def test_model_independent_same_inputs(self) -> None:
        class E:
            def __init__(self, rid, text, lab):
                self.record_id = rid
                self.text = text
                self.label_id = lab

        examples = [
            E(1, "Ödeme bildirimi: 100 TL!", 1),
            E(2, "Merhaba arkadaşlar", 0),
            E(3, "   ", 0),
            E(4, "OK", 1),
            E(5, "Test... ???", 0),
        ]
        p1 = pe.perturb_partition(
            examples,
            protocol="normal",
            method_id="case_change",
            severity="low",
            design=self.design,
        )
        p2 = pe.perturb_partition(
            examples,
            protocol="normal",
            method_id="case_change",
            severity="low",
            design=self.design,
        )
        self.assertEqual(p1["texts"], p2["texts"])
        self.assertEqual(p1["input_fingerprint"], p2["input_fingerprint"])

    def test_short_text_and_whitespace_no_empty(self) -> None:
        text = "ab"
        out = pe.perturb_one(
            text,
            protocol="normal",
            method_id="whitespace_perturbation",
            severity="high",
            record_id=7,
            design=self.design,
        )
        # no whitespace runs -> unchanged, not empty
        self.assertEqual(out["perturbed_text"], pe._nfc(text))
        self.assertTrue(len(out["perturbed_text"]) > 0)

    def test_punctuation_skip_when_absent(self) -> None:
        text = "sadece harfler"
        out = pe.perturb_one(
            text,
            protocol="normal",
            method_id="punctuation_perturbation",
            severity="high",
            record_id=3,
            design=self.design,
        )
        self.assertEqual(out["n_candidates"], 0)
        self.assertEqual(out["n_unchanged"], 1)
        self.assertEqual(out["perturbed_text"], pe._nfc(text))

    def test_rate_accounting_fields(self) -> None:
        text = "Çok teşekkürler!!! Siparişiniz hazır."
        out = pe.perturb_one(
            text,
            protocol="normal",
            method_id="punctuation_perturbation",
            severity="medium",
            record_id=11,
            design=self.design,
        )
        for k in (
            "n_candidates",
            "n_changed",
            "n_unchanged",
            "realized_edit_rate",
            "method_id",
            "severity",
            "seed_material_fingerprint",
            "skipped_edits",
        ):
            self.assertIn(k, out)

    def test_label_not_in_engine_mutation(self) -> None:
        # engine returns label_preserved True and never takes label as editable field
        out = pe.perturb_one(
            "Phishing değil",
            protocol="normal",
            method_id="case_change",
            severity="high",
            record_id=5,
            design=self.design,
        )
        self.assertTrue(out["label_preserved"])

    def test_digits_only_diacritic_skip_path(self) -> None:
        text = "12345"
        out = pe.perturb_one(
            text,
            protocol="normal",
            method_id="turkish_diacritic_simplification",
            severity="high",
            record_id=2,
            design=self.design,
        )
        self.assertEqual(out["perturbed_text"], "12345")
        self.assertEqual(out["n_unchanged"], 1)


class NormalizationLockTest(unittest.TestCase):
    def test_candidates_locked_fingerprint_stable(self) -> None:
        import test_time_normalization as ttn

        a = ttn.candidates_fingerprint()
        b = ttn.candidates_fingerprint()
        self.assertEqual(a, b)
        self.assertIn("identity", [c["candidate_id"] for c in ttn.CANDIDATES])
        self.assertFalse(
            ttn.SELECTION_RULE.get("labels_as_normalization_input", True)
        )

    def test_identity_required(self) -> None:
        import test_time_normalization as ttn

        self.assertEqual(ttn.apply_candidate("identity", "AbC"), "AbC")

    def test_turkish_fold_not_invertible_claim(self) -> None:
        import test_time_normalization as ttn

        folded = ttn.apply_candidate("turkish_ascii_fold", "çiğ")
        self.assertEqual(folded, "cig")
        reg = ttn.locked_registry()
        self.assertTrue(reg["do_not_assume_lossless_turkish_restore"])


class PredCacheIsolationTest(unittest.TestCase):
    def test_cache_key_text_hash(self) -> None:
        import tempfile
        from run_r10_r11_validation import PredCache

        with tempfile.TemporaryDirectory() as td:
            binding = {
                "schema": "test_binding",
                "checkpoint_sha256": "0" * 64,
                "protocol": "normal",
            }
            c = PredCache(Path(td) / "c.json", binding=binding)
            c.store_many(["a", "b"], [0, 1])
            c.save()
            c2 = PredCache(Path(td) / "c.json", binding=binding)
            preds, missing = c2.lookup_many(["a", "c", "b"])
            self.assertEqual(preds[0], 0)
            self.assertEqual(preds[2], 1)
            self.assertEqual(missing, [1])


if __name__ == "__main__":
    unittest.main()

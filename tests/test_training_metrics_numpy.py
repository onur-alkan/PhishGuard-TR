#!/usr/bin/env python3
"""NumPy/sklearn integration tests for shared validation metrics (no corpus train)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import training_metrics as tm  # noqa: E402


class NumpyLabelAcceptanceTest(unittest.TestCase):
    def test_python_ints(self) -> None:
        self.assertEqual(tm.labels_to_ids([0, 1, 0]), [0, 1, 0])

    def test_numpy_integer_scalars(self) -> None:
        import numpy as np

        self.assertEqual(
            tm.labels_to_ids([np.int32(0), np.int32(1), np.int64(0), np.int64(1)]),
            [0, 1, 0, 1],
        )
        self.assertEqual(tm.labels_to_ids([np.uint64(0), np.uint64(1)]), [0, 1])

    def test_numpy_prediction_array(self) -> None:
        import numpy as np

        y_true = [0, 1, 0, 1]
        y_pred = np.array([0, 1, 1, 1], dtype=np.int64)
        m = tm.compute_classification_metrics(y_true, y_pred, scope="VALIDATION")
        self.assertEqual(m["scope"], "VALIDATION")
        self.assertEqual(m["confusion_matrix"]["fp_legitimate_to_phishing"], 1)
        self.assertEqual(m["confusion_matrix"]["fn_phishing_to_legitimate"], 0)
        # Reference: legit P=1 R=0.5 F1=2/3; phish P=2/3 R=1 F1=0.8; macro=(2/3+0.8)/2
        self.assertAlmostEqual(m["per_class"]["legitimate"]["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(m["per_class"]["phishing"]["f1"], 0.8)
        self.assertAlmostEqual(m["macro_f1"], (2.0 / 3.0 + 0.8) / 2.0)

    def test_reject_bool_and_numpy_bool(self) -> None:
        import numpy as np

        with self.assertRaises(ValueError):
            tm.labels_to_ids([True, False])
        with self.assertRaises(ValueError):
            tm.labels_to_ids([np.bool_(True), np.bool_(False)])

    def test_reject_float(self) -> None:
        with self.assertRaises(ValueError):
            tm.labels_to_ids([0.0, 1.0])
        with self.assertRaises(ValueError):
            tm.labels_to_ids([0.5])

    def test_reject_invalid_int(self) -> None:
        import numpy as np

        with self.assertRaises(ValueError):
            tm.labels_to_ids([-1])
        with self.assertRaises(ValueError):
            tm.labels_to_ids([2])
        with self.assertRaises(ValueError):
            tm.labels_to_ids([np.int64(2)])

    def test_reject_invalid_string_and_none(self) -> None:
        with self.assertRaises(ValueError):
            tm.labels_to_ids(["ham"])
        with self.assertRaises(ValueError):
            tm.labels_to_ids([None])

    def test_mixed_valid_types(self) -> None:
        import numpy as np

        out = tm.labels_to_ids([0, np.int64(1), "legitimate", "phishing"])
        self.assertEqual(out, [0, 1, 0, 1])


class SklearnMetricIntegrationTest(unittest.TestCase):
    def _tiny_corpus(self):
        texts_train = [
            "siparis onaylandi tesekkurler",
            "hesap bilginizi hemen guncelleyin",
            "toplanti yarin saat onda",
            "kredi karti dogrulama linki",
            "ders kayitlari acildi",
            "parola sifirla acil islem",
        ]
        y_train = [0, 1, 0, 1, 0, 1]
        texts_val = ["tesekkurler siparis", "acil sifre guncelle", "ders kayit", "kart dogrulama"]
        y_val = [0, 1, 0, 1]
        return texts_train, y_train, texts_val, y_val

    def test_word_lr_fit_predict_metrics_selection(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        x_train, y_train, x_val, y_val = self._tiny_corpus()
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)
        xtr = vec.fit_transform(x_train)
        xva = vec.transform(x_val)
        clf = LogisticRegression(max_iter=500, solver="liblinear", random_state=42)
        clf.fit(xtr, y_train)
        pred = clf.predict(xva)
        metrics = tm.compute_classification_metrics(y_val, pred, scope="VALIDATION")
        self.assertEqual(metrics["scope"], "VALIDATION")
        self.assertIn("macro_f1", metrics)
        cand = {
            "macro_f1": metrics["macro_f1"],
            "phishing_class_f1": metrics["phishing_class_f1"],
            "complexity": 1.0,
            "c_or_lr": 1.0,
        }
        selected = tm.select_best_by_macro_f1([cand])["selected"]
        self.assertEqual(selected["macro_f1"], metrics["macro_f1"])

    def test_char_svm_fit_predict_metrics_selection(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import LinearSVC

        x_train, y_train, x_val, y_val = self._tiny_corpus()
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1)
        xtr = vec.fit_transform(x_train)
        xva = vec.transform(x_val)
        clf = LinearSVC(max_iter=2000, random_state=42)
        clf.fit(xtr, y_train)
        pred = clf.predict(xva)
        metrics = tm.compute_classification_metrics(y_val, pred, scope="VALIDATION")
        self.assertEqual(metrics["scope"], "VALIDATION")
        self.assertGreaterEqual(metrics["macro_f1"], 0.0)
        self.assertLessEqual(metrics["macro_f1"], 1.0)

    def test_berturk_like_prediction_tensor_path(self) -> None:
        """BERTurk-style argmax ints (NumPy) must flow through shared metrics."""
        import numpy as np

        # Simulate torch-like .cpu().tolist() / numpy argmax outputs
        golds = [0, 1, 0, 1]
        preds = np.asarray([0, 1, 0, 0], dtype=np.int64)
        m = tm.compute_classification_metrics(golds, preds, scope="VALIDATION")
        self.assertEqual(m["confusion_matrix"]["fn_phishing_to_legitimate"], 1)
        self.assertEqual(m["confusion_matrix"]["fp_legitimate_to_phishing"], 0)


class TrialErrorReportingHelperTest(unittest.TestCase):
    def test_r7_safe_trial_error_no_payload_leak(self) -> None:
        import r7_word_lr as r7

        err = r7._safe_trial_error(ValueError("invalid_label:np.int64(0)"))
        self.assertEqual(err["error_type"], "ValueError")
        self.assertIn("invalid_label", err["error_message"])
        self.assertNotIn("email", err["error_message"].lower())

    def test_r8_safe_trial_error(self) -> None:
        import r8_char_svm as r8

        err = r8._safe_trial_error(RuntimeError("oom"))
        self.assertEqual(err["error_type"], "RuntimeError")
        self.assertIn("oom", err["error"])


if __name__ == "__main__":
    unittest.main()

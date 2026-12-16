#!/usr/bin/env python3
"""R7–R9 training infrastructure tests (no full corpus training)."""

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
import training_common as tc  # noqa: E402
import training_metrics as tm  # noqa: E402


class MetricReferenceTest(unittest.TestCase):
    def test_perfect_and_zero_division(self) -> None:
        m = tm.compute_classification_metrics([0, 1, 0, 1], [0, 1, 0, 1])
        self.assertEqual(m["scope"], "VALIDATION")
        self.assertAlmostEqual(m["macro_f1"], 1.0)
        self.assertEqual(m["confusion_matrix"]["fp_legitimate_to_phishing"], 0)
        self.assertEqual(m["confusion_matrix"]["fn_phishing_to_legitimate"], 0)

        # All predicted legitimate; phishing precision/recall → 0
        m2 = tm.compute_classification_metrics([0, 1, 0, 1], [0, 0, 0, 0])
        self.assertEqual(m2["per_class"]["phishing"]["precision"], 0.0)
        self.assertEqual(m2["per_class"]["phishing"]["recall"], 0.0)
        self.assertEqual(m2["per_class"]["phishing"]["f1"], 0.0)
        self.assertEqual(m2["confusion_matrix"]["fn_phishing_to_legitimate"], 2)

    def test_label_mapping(self) -> None:
        self.assertEqual(tm.LABEL_TO_ID["legitimate"], 0)
        self.assertEqual(tm.LABEL_TO_ID["phishing"], 1)
        self.assertEqual(tm.labels_to_ids(["legitimate", "phishing"]), [0, 1])

    def test_tie_breakers(self) -> None:
        cands = [
            {
                "macro_f1": 0.9,
                "phishing_class_f1": 0.8,
                "complexity": 100,
                "c_or_lr": 4.0,
                "id": "a",
            },
            {
                "macro_f1": 0.9,
                "phishing_class_f1": 0.85,
                "complexity": 100,
                "c_or_lr": 1.0,
                "id": "b",
            },
            {
                "macro_f1": 0.9,
                "phishing_class_f1": 0.85,
                "complexity": 50,
                "c_or_lr": 4.0,
                "id": "c",
            },
        ]
        best = tm.select_best_by_macro_f1(cands)["selected"]
        self.assertEqual(best["id"], "c")


class FinalTestGuardHardeningTest(unittest.TestCase):
    def test_train_val_ok(self) -> None:
        out = ftg.assert_training_partitions_only(
            ["train", "validation"], root=ROOT
        )
        self.assertTrue(out["ok"])

    def test_test_always_blocked_on_training_path(self) -> None:
        with self.assertRaises(ftg.FinalTestAccessError):
            ftg.assert_training_partitions_only(["test"], root=ROOT)
        with self.assertRaises(ftg.FinalTestAccessError):
            ftg.assert_training_partitions_only(
                ["train", "test"], root=ROOT, purpose="model_training_or_selection"
            )

    def test_lock_a_integrity(self) -> None:
        out = ftg.verify_lock_a_integrity(ROOT)
        self.assertTrue(out["ok"])
        self.assertEqual(out["config_sha256"], ftg.EXPECTED_LOCK_A_CONFIG_SHA256)

    def test_weak_lock_b_rejected(self) -> None:
        weak = {
            "status": "LOCKED",
            "unlock_final_test": True,
            "selected_hyperparameters": {},
            "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
        }
        ev = ftg.validate_lock_b_evidence(weak, root=ROOT)
        self.assertFalse(ev["unlocked_for_final_test"])
        # Empty selection dict fails closed as missing all six registry keys
        self.assertTrue(
            any(i.startswith("missing_selection:") for i in ev["issues"]),
            msg=ev["issues"],
        )

    def test_final_eval_blocked_without_lock_b(self) -> None:
        with self.assertRaises(ftg.FinalTestAccessError):
            ftg.assert_final_evaluation_access(["test"], root=ROOT)

    def test_training_path_blocks_even_with_fake_unlocked_lock_b(self) -> None:
        fake = {
            "present": True,
            "unlocked_for_final_test": True,
            "status": "LOCKED",
            "issues": [],
        }
        with mock.patch.object(ftg, "lock_b_status", return_value=fake):
            with self.assertRaises(ftg.FinalTestAccessError) as ctx:
                ftg.assert_training_partitions_only(["train", "test"], root=ROOT)
            self.assertIn("training_path", str(ctx.exception))


class DiskAndCheckpointTest(unittest.TestCase):
    def test_disk_headroom_api(self) -> None:
        out = tc.assert_disk_headroom(root=ROOT, upcoming_write_bytes=1024)
        self.assertTrue(out["ok"])
        self.assertGreaterEqual(out["free_bytes"], tc.MIN_FREE_BYTES_C)

    def test_safe_rotate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            old = td_path / "old.pt"
            new = td_path / "new.pt"
            old.write_bytes(b"old-checkpoint")
            new.write_bytes(b"new-checkpoint-data")
            sha = tc.sha256_file(new)
            out = tc.safe_rotate_checkpoint(
                new_path=new, previous_path=old, verify_sha256=sha
            )
            self.assertTrue(out["ok"])
            self.assertFalse(old.exists())
            self.assertTrue(new.exists())

    def test_seed_determinism_numpy(self) -> None:
        a = tc.set_global_seeds(42)
        import random

        x = random.random()
        tc.set_global_seeds(42)
        y = random.random()
        self.assertEqual(x, y)
        self.assertEqual(a["seed"], 42)


class TrainOnlyFitTest(unittest.TestCase):
    def test_vectorizer_fit_train_only_synthetic(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        train = ["alpha beta", "gamma delta phishing"]
        val = ["alpha zz", "unseen token xyz"]
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), min_df=1)
        vec.fit(train)
        self.assertIn("alpha", vec.vocabulary_)
        self.assertNotIn("unseen", vec.vocabulary_)
        self.assertNotIn("token", vec.vocabulary_)
        x_val = vec.transform(val)
        self.assertEqual(x_val.shape[0], 2)


class GradientAccumulationLogicTest(unittest.TestCase):
    def test_effective_batch_and_last_partial_group(self) -> None:
        n_batches = 10
        accum = 8
        # steps: after 8 → 1; after 10 (remainder) → 2
        steps = 0
        for i in range(1, n_batches + 1):
            if i % accum == 0 or i == n_batches:
                steps += 1
        self.assertEqual(steps, 2)


class PairwiseDisjointHelperTest(unittest.TestCase):
    def test_group_disjoint_synthetic(self) -> None:
        """Full validator requires both classes in every partition + disjoint groups."""
        import split_validator as sv

        # Valid: both labels per partition; pairwise group intersections empty.
        parts = {
            "train": [1, 2],
            "validation": [3, 4],
            "test": [5, 6],
        }
        r2g = {1: 10, 2: 10, 3: 20, 4: 21, 5: 30, 6: 31}
        labels = {
            1: "legitimate",
            2: "phishing",
            3: "legitimate",
            4: "phishing",
            5: "legitimate",
            6: "phishing",
        }
        sectors = {i: "Finance" for i in (1, 2, 3, 4, 5, 6)}
        out = sv.validate_split(
            parts,
            record_to_group=r2g,
            known_record_ids={1, 2, 3, 4, 5, 6},
            record_labels=labels,
            record_sectors=sectors,
            mode="full",
        )
        self.assertEqual(out["issues"], [])
        self.assertTrue(out["full_validation_pass"])
        self.assertTrue(
            all(v == 0 for v in out["pairwise_group_intersections"].values())
        )

        # Leaky groups across train/validation must fail full validation.
        leaky = sv.validate_split(
            parts,
            record_to_group={1: 10, 2: 10, 3: 10, 4: 21, 5: 30, 6: 31},
            known_record_ids={1, 2, 3, 4, 5, 6},
            record_labels=labels,
            record_sectors=sectors,
            mode="full",
        )
        self.assertFalse(leaky["full_validation_pass"])
        self.assertTrue(
            any("group_intersection:train__validation" in i for i in leaky["issues"])
        )


class LockAIntegrityTest(unittest.TestCase):
    def test_config_sha_stable(self) -> None:
        cfg = ROOT / "results" / "r6" / "r6_protocol_config.json"
        pert = ROOT / "results" / "r6" / "r6_perturbation_design.json"
        self.assertEqual(tc.sha256_file(cfg), ftg.EXPECTED_LOCK_A_CONFIG_SHA256)
        self.assertEqual(tc.sha256_file(pert), ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256)


class SearchSpaceLockConsistencyTest(unittest.TestCase):
    def test_r7_r8_match_lock(self) -> None:
        import r7_word_lr as r7
        import r8_char_svm as r8

        self.assertTrue(r7.compare_search_space_to_lock(ROOT)["ok"])
        self.assertTrue(r8.compare_search_space_to_lock(ROOT)["ok"])


if __name__ == "__main__":
    unittest.main()

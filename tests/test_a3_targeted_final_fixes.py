#!/usr/bin/env python3
"""Targeted A3 final-remediation negative regressions (synthetic)."""

from __future__ import annotations

import copy
import json
import shutil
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
import r9_colab_import as imp  # noqa: E402
import r9_colab_runtime as rt  # noqa: E402
import training_metrics as tm  # noqa: E402


class LockBStageGateTest(unittest.TestCase):
    def test_synthetic_coherent_looking_payload_never_unlocks(self) -> None:
        """Reproduce independent audit scenario: fake ckpts + wrong C/CM must fail closed."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Real R6 lock/config/perturbation
            (root / "results" / "r6").mkdir(parents=True)
            for name in (
                "r6_protocol_lock.json",
                "r6_protocol_config.json",
                "r6_perturbation_design.json",
            ):
                shutil.copy2(ROOT / "results" / "r6" / name, root / "results" / "r6" / name)

            # Real selection reports + authoritative fingerprints file
            auth = json.loads(
                (ROOT / "results/r7_r9/a3_artifact_fingerprints.json").read_text(
                    encoding="utf-8"
                )
            )
            (root / "results" / "r7_r9").mkdir(parents=True)
            shutil.copy2(
                ROOT / "results/r7_r9/a3_artifact_fingerprints.json",
                root / "results/r7_r9/a3_artifact_fingerprints.json",
            )

            selected = {}
            checkpoints = {}
            evidence = {}
            for key, meta in auth.items():
                rep_src = ROOT / ftg.LOCK_B_ARTIFACT_PATHS[key]["selection_report"]
                rep_dst = root / ftg.LOCK_B_ARTIFACT_PATHS[key]["selection_report"]
                rep_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(rep_src, rep_dst)
                report = json.loads(rep_dst.read_text(encoding="utf-8"))
                hp = report.get("selected_hyperparameters") or report.get("selected_config")
                # Poison Word LR C
                if key.startswith("word_tfidf_logreg"):
                    hp = dict(hp)
                    hp["C"] = 12345
                selected[key] = hp
                # Synthetic fake checkpoint with its own SHA
                ckpt = root / ftg.LOCK_B_ARTIFACT_PATHS[key]["checkpoint"]
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                ckpt.write_bytes(b"fake-checkpoint-" + key.encode())
                sha = ftg._sha256_file(ckpt)
                checkpoints[key] = sha
                vm = report["validation_metrics"]
                n = vm["n"]
                evidence[key] = {
                    "macro_f1": (report.get("selection") or {}).get("macro_f1"),
                    "n": n,
                    # Wrong CM that still sums to n
                    "confusion_matrix": [[n, 0], [0, 0]],
                    "selection_report_sha256": meta["selection_report_sha256"],
                }

            cfg = json.loads(
                (root / "results/r6/r6_protocol_config.json").read_text(encoding="utf-8")
            )
            pert = json.loads(
                (root / "results/r6/r6_perturbation_design.json").read_text(encoding="utf-8")
            )
            payload = {
                "status": "LOCKED",
                "unlock_final_test": True,
                "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
                "selected_hyperparameters": selected,
                "checkpoint_fingerprints": checkpoints,
                "validation_selection_evidence": evidence,
                "lock_a_config_sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
                "lock_a_perturbation_design_sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
                "perturbation_severity_config": {
                    "sha256": ftg.EXPECTED_LOCK_A_PERTURBATION_SHA256,
                    **pert,
                },
                "normalization_policy": {
                    "sha256": ftg.EXPECTED_LOCK_A_CONFIG_SHA256,
                    "note": "nonsense-only-policy",
                },
                "final_evaluation_config": {"ready": True},
            }
            out = ftg.validate_lock_b_evidence(payload, root=root)
            self.assertFalse(out["unlocked_for_final_test"])
            self.assertFalse(out["ok"])
            joined = ",".join(out["issues"])
            self.assertIn("unlock_final_test_forbidden_without_corrected_v2_schema", joined)
            self.assertTrue(
                any("selected_hyperparameters_mismatch_vs_report" in i for i in out["issues"])
            )
            self.assertTrue(
                any("checkpoint_fp_not_authoritative" in i for i in out["issues"])
            )
            self.assertTrue(
                any("validation_evidence_cm_mismatch_vs_report" in i for i in out["issues"])
            )
            self.assertTrue(
                any("normalization_policy_missing_content_key" in i for i in out["issues"])
            )


class PackageLabelOverlapTest(unittest.TestCase):
    def test_float_label_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "data"
            data.mkdir()
            rows = [{"ord": 0, "label": 1.9, "text": "a"}]
            # Bypass writer type; craft manually
            import gzip

            with gzip.open(data / "train.jsonl.gz", "wt", encoding="utf-8") as f:
                f.write(json.dumps(rows[0], separators=(",", ":")) + "\n")
            with gzip.open(data / "validation.jsonl.gz", "wt", encoding="utf-8") as f:
                f.write(
                    json.dumps({"ord": 0, "label": 0, "text": "b"}, separators=(",", ":"))
                    + "\n"
                )
            man = {
                "protocol": "normal",
                "partitions_included": ["train", "validation"],
                "partitions_excluded": ["test"],
                "final_test_access": "FORBIDDEN",
                "counts": {
                    "train": 1,
                    "validation": 1,
                    "test_excluded_expected": 2743,
                },
                "lock_a_partition_fingerprint_verified": rt.LOCK_A_PARTITION_FINGERPRINTS[
                    "normal"
                ],
                "train_texts_sha256": rt._sha256_text_lines(["a"]),
                "validation_texts_sha256": rt._sha256_text_lines(["b"]),
                "train_labels_sha256": rt._sha256_text_lines(["1.9"]),
                "validation_labels_sha256": rt._sha256_text_lines(["0"]),
                "files": {
                    "train": {
                        "sha256": rt._sha256_jsonl_content(rows),
                        "n": 1,
                        "path": "train.jsonl.gz",
                    },
                    "validation": {
                        "sha256": rt._sha256_jsonl_content(
                            [{"ord": 0, "label": 0, "text": "b"}]
                        ),
                        "n": 1,
                        "path": "validation.jsonl.gz",
                    },
                },
            }
            (data / "partition_manifest.json").write_text(
                json.dumps(man), encoding="utf-8"
            )
            with mock.patch.dict(
                rt.PACKAGE_COUNTS_EXPECTED,
                {
                    "normal": {
                        "train": 1,
                        "validation": 1,
                        "test_excluded_expected": 2743,
                    }
                },
                clear=False,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    rt.verify_package_manifest(root)
            self.assertIn("package_invalid_label", str(ctx.exception))

    def test_exact_text_overlap_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = root / "data"
            data.mkdir()
            import gzip

            train = [{"ord": 0, "label": 0, "text": "same"}]
            val = [{"ord": 0, "label": 1, "text": "same"}]
            for name, rows in (("train", train), ("validation", val)):
                with gzip.open(data / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r, separators=(",", ":")) + "\n")
            man = {
                "protocol": "normal",
                "partitions_included": ["train", "validation"],
                "partitions_excluded": ["test"],
                "final_test_access": "FORBIDDEN",
                "counts": {
                    "train": 1,
                    "validation": 1,
                    "test_excluded_expected": 2743,
                },
                "lock_a_partition_fingerprint_verified": rt.LOCK_A_PARTITION_FINGERPRINTS[
                    "normal"
                ],
                "train_texts_sha256": rt._sha256_text_lines(["same"]),
                "validation_texts_sha256": rt._sha256_text_lines(["same"]),
                "train_labels_sha256": rt._sha256_text_lines(["0"]),
                "validation_labels_sha256": rt._sha256_text_lines(["1"]),
                "files": {
                    "train": {
                        "sha256": rt._sha256_jsonl_content(train),
                        "n": 1,
                        "path": "train.jsonl.gz",
                    },
                    "validation": {
                        "sha256": rt._sha256_jsonl_content(val),
                        "n": 1,
                        "path": "validation.jsonl.gz",
                    },
                },
            }
            (data / "partition_manifest.json").write_text(
                json.dumps(man), encoding="utf-8"
            )
            with mock.patch.dict(
                rt.PACKAGE_COUNTS_EXPECTED,
                {
                    "normal": {
                        "train": 1,
                        "validation": 1,
                        "test_excluded_expected": 2743,
                    }
                },
                clear=False,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    rt.verify_package_manifest(root)
            self.assertIn("package_train_validation_exact_text_overlap", str(ctx.exception))


class CheckpointProtocolPathTest(unittest.TestCase):
    def test_foreign_protocol_drive_path_rejected(self) -> None:
        report = json.loads(
            (
                ROOT
                / "results/r7_r9/berturk/colab_normal/selection_report.json"
            ).read_text(encoding="utf-8")
        )
        poisoned = copy.deepcopy(report)
        poisoned["checkpoint"] = (
            "/content/drive/MyDrive/R9_BERTurk_heldout/out/train/trials/"
            "lr3e-05_bs8_acc1/best.pt"
        )
        with self.assertRaises(imp.ImportErrorClosed) as ctx:
            imp.assert_checkpoint_path_protocol_aligned(poisoned, protocol="normal")
        self.assertIn("checkpoint_path_protocol_mismatch", str(ctx.exception))


class TransferManifestRequiredFieldsTest(unittest.TestCase):
    def test_missing_scope_rejected(self) -> None:
        tm = {
            "protocol": "heldout",
            "final_test_used": False,
            "files": {
                "train/selection_report.json": {
                    "sha256": "a" * 64,
                    "size_bytes": 1,
                },
                "pilot/t4_pilot_revision.json": {
                    "sha256": "b" * 64,
                    "size_bytes": 1,
                },
                "train/trials/lr3e-05_bs8_acc1/best.pt": {
                    "sha256": "c" * 64,
                    "size_bytes": 1,
                },
            },
        }
        with self.assertRaises(imp.ImportErrorClosed) as ctx:
            imp._validate_transfer_manifest(
                tm,
                protocol="heldout",
                package_man={
                    "lock_a_partition_fingerprint_verified": "288b4d672a9dc8ebeda72f736d70954b351ecfacb7f782a96d045bce4a37af4e"
                },
                selected_ckpt_rel="train/trials/lr3e-05_bs8_acc1/best.pt",
            )
        self.assertIn("transfer_manifest_scope_missing", str(ctx.exception))


class MetricSelectedLrMismatchTest(unittest.TestCase):
    def test_selected_lr_changed_rejected(self) -> None:
        report = json.loads(
            (
                ROOT
                / "results/r7_r9/berturk/colab_normal/selection_report.json"
            ).read_text(encoding="utf-8")
        )
        poisoned = copy.deepcopy(report)
        poisoned["selected_hyperparameters"] = dict(poisoned["selected_hyperparameters"])
        poisoned["selected_hyperparameters"]["learning_rate"] = 2e-5
        with self.assertRaises(imp.ImportErrorClosed) as ctx:
            imp._require_report_fields(poisoned, "normal")
        msg = str(ctx.exception)
        self.assertTrue(
            "selected_lr_trial_score_mismatch" in msg
            or "selected_trial_macro_f1_mismatch" in msg
            or "metric_consistency_failed" in msg
        )

    def test_missing_selection_rejected(self) -> None:
        report = json.loads(
            (
                ROOT
                / "results/r7_r9/berturk/colab_normal/selection_report.json"
            ).read_text(encoding="utf-8")
        )
        poisoned = copy.deepcopy(report)
        del poisoned["selection"]
        with self.assertRaises(imp.ImportErrorClosed):
            imp._require_report_fields(poisoned, "normal")


class TransactionalDirectoryImportTest(unittest.TestCase):
    def test_pilot_collision_preflight_leaves_no_partial_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "project"
            src = Path(td) / "colab_tree"
            (src / "train" / "trials" / "lr3e-05_bs8_acc1").mkdir(parents=True)
            (src / "pilot").mkdir()
            report = json.loads(
                (
                    ROOT
                    / "results/r7_r9/berturk/colab_normal/selection_report.json"
                ).read_text(encoding="utf-8")
            )
            (src / "train" / "selection_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            (src / "pilot" / "t4_pilot_revision.json").write_text("{}", encoding="utf-8")
            (src / "train" / "trials" / "lr3e-05_bs8_acc1" / "best.pt").write_bytes(
                b"fake-weights"
            )
            dest = fake_root / "results/r7_r9/berturk/colab_normal"
            dest.mkdir(parents=True)
            (dest / "t4_pilot_revision.json").write_text(
                '{"preexisting": true}', encoding="utf-8"
            )
            man = Path(td) / "man.json"
            man.write_text(
                json.dumps(
                    {
                        "protocol": "normal",
                        "final_test_access": "FORBIDDEN",
                        "partitions_included": ["train", "validation"],
                        "counts": {
                            "train": 12813,
                            "validation": 2746,
                            "test_excluded_expected": 2743,
                        },
                        "lock_a_partition_fingerprint_verified": (
                            "afb1572bacc07f1ab3549bc6c264baa2a23e7fdd55e1afbbb19dcce44df37249"
                        ),
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.object(
                imp.ftg, "verify_lock_a_integrity", return_value={"ok": True}
            ):
                with mock.patch.object(
                    imp,
                    "inspect_checkpoint_torch",
                    return_value={"has_model_state": True, "keys": ["model_state"]},
                ):
                    with self.assertRaises(imp.ImportErrorClosed) as ctx:
                        imp.import_colab_protocol_results(
                            "normal",
                            src,
                            root=fake_root,
                            expected_package_manifest=man,
                        )
            self.assertIn("dest_exists_different_hash", str(ctx.exception))
            # No partial selection report left behind
            self.assertFalse((dest / "selection_report.json").exists())

    def test_late_publish_failure_rolls_back_prior_writes(self) -> None:
        """After first publish succeeds, a later failure must restore prior empty dest."""
        with tempfile.TemporaryDirectory() as td:
            fake_root = Path(td) / "project"
            src = Path(td) / "colab_tree"
            (src / "train" / "trials" / "lr3e-05_bs8_acc1").mkdir(parents=True)
            (src / "pilot").mkdir()
            report = json.loads(
                (
                    ROOT
                    / "results/r7_r9/berturk/colab_normal/selection_report.json"
                ).read_text(encoding="utf-8")
            )
            (src / "train" / "selection_report.json").write_text(
                json.dumps(report), encoding="utf-8"
            )
            (src / "pilot" / "t4_pilot_revision.json").write_text("{}", encoding="utf-8")
            (src / "train" / "trials" / "lr3e-05_bs8_acc1" / "best.pt").write_bytes(
                b"fake-weights"
            )
            dest = fake_root / "results/r7_r9/berturk/colab_normal"
            man = Path(td) / "man.json"
            man.write_text(
                json.dumps(
                    {
                        "protocol": "normal",
                        "final_test_access": "FORBIDDEN",
                        "partitions_included": ["train", "validation"],
                        "counts": {
                            "train": 12813,
                            "validation": 2746,
                            "test_excluded_expected": 2743,
                        },
                        "lock_a_partition_fingerprint_verified": (
                            "afb1572bacc07f1ab3549bc6c264baa2a23e7fdd55e1afbbb19dcce44df37249"
                        ),
                    }
                ),
                encoding="utf-8",
            )
            real_publish = imp._publish_file
            calls = {"n": 0}

            def flaky_publish(src_p: Path, dst_p: Path) -> bool:
                calls["n"] += 1
                if calls["n"] == 1:
                    return real_publish(src_p, dst_p)
                raise RuntimeError("injected_late_publish_failure")

            with mock.patch.object(
                imp.ftg, "verify_lock_a_integrity", return_value={"ok": True}
            ):
                with mock.patch.object(
                    imp,
                    "inspect_checkpoint_torch",
                    return_value={"has_model_state": True, "keys": ["model_state"]},
                ):
                    with mock.patch.object(imp, "_publish_file", side_effect=flaky_publish):
                        with self.assertRaises(RuntimeError) as ctx:
                            imp.import_colab_protocol_results(
                                "normal",
                                src,
                                root=fake_root,
                                expected_package_manifest=man,
                            )
            self.assertIn("injected_late_publish_failure", str(ctx.exception))
            self.assertFalse((dest / "selection_report.json").exists())
            self.assertFalse((dest / "import_receipt.json").exists())
            self.assertFalse(
                (
                    fake_root
                    / "experiments/r7_r9/local/berturk/colab_normal/best_model.pt"
                ).exists()
            )


class ColabRuntimePortabilitySmokeTest(unittest.TestCase):
    def test_verify_package_manifest_importable_without_experiment_data(self) -> None:
        # Ensure module-level symbols exist for standalone packaging
        self.assertIn("normal", rt.LOCK_A_PARTITION_FINGERPRINTS)
        import inspect

        src = inspect.getsource(rt.verify_package_manifest)
        self.assertNotIn("import experiment_data", src)


if __name__ == "__main__":
    unittest.main()

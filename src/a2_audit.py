#!/usr/bin/env python3
"""A2 pre-training audit: A1 last fixes + R6 protocol/split verification.

Does not redesign A1 or re-run full corpus near-dup. Uses stored evidence +
targeted synthetic/local checks. Standard library for audit core.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import evidence as ev
import final_test_guard as ftg
import input_policy as ip
import a1_master2_corpus as corpus
import split_validator as sv


REFERENCE = {
    "raw": 18305,
    "reps": 18302,
    "groups": 18270,
    "combined_edges": 52,
    "normal": {"train": 12813, "validation": 2746, "test": 2743},
    "heldout": {"train": 11785, "validation": 2949, "test": 3568},
    "h4_digest": "4450ebad3d7fa4f466d5648f737d628eaf0e3724aa6acbc12e0a2d184b82fbf3",
    "normal_fp": "afb1572bacc07f1ab3549bc6c264baa2a23e7fdd55e1afbbb19dcce44df37249",
    "heldout_fp": "288b4d672a9dc8ebeda72f736d70954b351ecfacb7f782a96d045bce4a37af4e",
}


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _sha256_json(obj: object) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def verify_f007() -> dict:
    cases = {
        "https://example.com?x=1": "",
        "https://example.com:8080/path": "",
        "www.example.comxyz": "www.example.comxyz",
        "URL_PLACEHOLDER@example.com": "URL_PLACEHOLDER@example.com",
    }
    results = {}
    ok = True
    for src, expected in cases.items():
        out = ip.apply_h4_safe(src)
        idem = out == ip.apply_h4_safe(out)
        match = out == expected
        results[src] = {"out": out, "expected": expected, "match": match, "idempotent": idem}
        ok = ok and match and idem
    # embedded placeholder must be idempotent and leave no http
    emb = "ht[URL]tps://example.com"
    emb_out = ip.apply_h4_safe(emb)
    emb_ok = emb_out == ip.apply_h4_safe(emb_out) and "http" not in emb_out.casefold()
    ok = ok and emb_ok
    # corpus equivalence from A1 summary (no full rescan)
    summary = json.loads(
        (project_root() / "results/a1_master2/a1_master2_corpus_summary.json").read_text(
            encoding="utf-8"
        )
    )
    h4 = summary.get("h4_transform_equivalence") or {}
    digest_ok = h4.get("current_transform_sha256") == REFERENCE["h4_digest"]
    identical = bool(h4.get("model_inputs_identical"))
    return {
        "ok": ok and digest_ok and identical,
        "boundary_cases": results,
        "embedded_placeholder_idempotent_clean": emb_ok,
        "corpus_digest_match_reference": digest_ok,
        "model_inputs_identical_flag": identical,
        "policy_status": ip.aggregate_residue_counts(["x"])["policy_status"],
    }


def verify_f013() -> dict:
    import leakage_policy as lp
    import sector_audit as sa

    raw = [
        lp.PolicyRecord(0, "legitimate.csv", 1, "legitimate", "Education", "a", "a", {}, "Education"),
        lp.PolicyRecord(1, "legitimate.csv", 2, "legitimate", "Education", "a", "a", {}, "Education"),
        lp.PolicyRecord(2, "phishing.csv", 1, "phishing", "Finance", "b", "b", {}, "Finance"),
    ]
    sel = lp.select_normalized_representatives(raw)
    reps = sel["representatives"]
    r2g = {r.global_idx: r.global_idx for r in reps}
    good = sa.validate_heldout_identity_invariants(reps, r2g, raw_records=raw)
    dropped = sa.validate_heldout_identity_invariants(
        [reps[0]], {reps[0].global_idx: reps[0].global_idx}, raw_records=raw
    )
    return {
        "ok": good["ok"]
        and good.get("select_normalized_match_ok", False)
        and (not dropped["ok"])
        and "unique_records_silently_dropped_from_representatives" in dropped["issues"],
        "match_pass": good,
        "silent_drop_detected": dropped["issues"],
    }


def verify_f019() -> dict:
    root = project_root()
    summary = json.loads(
        (root / "results/a1_master2/a1_master2_corpus_summary.json").read_text(encoding="utf-8")
    )
    acc = summary.get("acceptance_checks") or {}
    required = [
        "unittest_real_pass",
        "fingerprint_current_ok",
        "r3_acceptance_ok",
        "group_identity_ok",
        "combined_graph_identity_ok",
        "all_required_checks_ok",
    ]
    missing = [k for k in required if not acc.get(k)]
    # zero-tests sidecar must not PASS
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.json"
        p.write_text(
            json.dumps(
                {
                    "result": "PASS",
                    "command": "x",
                    "python_version": "3",
                    "tests_run": 0,
                    "successes": 0,
                    "failures": 0,
                    "errors": 0,
                    "skipped": 0,
                    "exit_code": 0,
                    "source_fingerprint": "a",
                    "tests_fingerprint": "b",
                    "started_at_utc": "t0",
                    "finished_at_utc": "t1",
                }
            ),
            encoding="utf-8",
        )
        bad = ev.load_unittest_sidecar(p)
    return {
        "ok": not missing and bad.get("result") != ev.STATUS_PASS,
        "acceptance_keys_ok": not missing,
        "missing_keys": missing,
        "zero_tests_rejected": bad.get("note") == "positive_tests_run_required",
    }


def verify_r6_splits() -> dict:
    root = project_root()
    stats = json.loads((root / "results/r6/r6_split_stats.json").read_text(encoding="utf-8"))
    lock = json.loads((root / "results/r6/r6_protocol_lock.json").read_text(encoding="utf-8"))
    val_n = json.loads((root / "results/r6/validator_normal.json").read_text(encoding="utf-8"))
    val_h = json.loads((root / "results/r6/validator_heldout.json").read_text(encoding="utf-8"))
    issues = []
    if lock.get("status") != "LOCKED":
        issues.append("lock_a_not_locked")
    for name, sizes in (
        ("normal", REFERENCE["normal"]),
        ("heldout", REFERENCE["heldout"]),
    ):
        key = "normal" if name == "normal" else "education_held_out"
        obs = stats[key]["partition_sizes"]
        if obs != sizes:
            issues.append(f"size_mismatch_{name}:{obs}")
        if not stats[key].get("full_validation_pass"):
            issues.append(f"validator_fail_{name}")
        gi = stats[key].get("pairwise_group_intersections") or {}
        if any(v for v in gi.values()):
            issues.append(f"group_intersection_{name}")
        if not stats[key]["deterministic_reproduction"]["deterministic_reproduction_ok"]:
            issues.append(f"nondeterministic_{name}")
    if stats["normal"]["partition_id_list_fingerprint"] != REFERENCE["normal_fp"]:
        issues.append("normal_fingerprint_mismatch")
    if stats["education_held_out"]["partition_id_list_fingerprint"] != REFERENCE["heldout_fp"]:
        issues.append("heldout_fingerprint_mismatch")
    # Local manifests present + fingerprint + FULL validation against independent universe
    local_n = root / "experiments/r6/local/normal_split_manifest.json"
    local_h = root / "experiments/r6/local/heldout_split_manifest.json"
    local_ok = local_n.is_file() and local_h.is_file()
    full_revalidation: dict = {"normal": None, "heldout": None}
    if local_ok:
        mn = json.loads(local_n.read_text(encoding="utf-8"))
        mh = json.loads(local_h.read_text(encoding="utf-8"))
        if _sha256_json(mn["partition_to_record_ids"]) != REFERENCE["normal_fp"]:
            issues.append("local_normal_fp_mismatch")
        if _sha256_json(mh["partition_to_record_ids"]) != REFERENCE["heldout_fp"]:
            issues.append("local_heldout_fp_mismatch")
        # Independent known IDs from representative universe (NOT manifest self-IDs).
        import experiment_data as ed

        universe = ed.build_independent_universe(root)
        known_ids = universe["known_record_ids"]
        for proto, manifest, held_sector in (
            ("normal", mn, None),
            ("heldout", mh, "Education"),
        ):
            parts = {
                k: [int(i) for i in v]
                for k, v in manifest["partition_to_record_ids"].items()
            }
            r2g = {int(k): int(v) for k, v in manifest["record_to_group"].items()}
            full = sv.validate_split(
                parts,
                record_to_group=r2g,
                known_record_ids=known_ids,
                record_labels=universe["labels"],
                record_sectors=universe["sectors"],
                held_out_sector=held_sector,
                mode="full",
            )
            full_revalidation[proto] = {
                "full_validation_pass": full.get("full_validation_pass"),
                "issues": full.get("issues"),
            }
            if not full.get("full_validation_pass"):
                issues.append(f"local_full_validation_fail_{proto}:{full.get('issues')}")
        held_check = val_h.get("held_out_check") or {}
        if held_check.get("held_out_sector") != "Education":
            issues.append("heldout_sector_field")
        if val_h.get("partition_sizes", {}).get("test") != 3568:
            issues.append("heldout_test_count")
    else:
        issues.append("local_manifests_missing")

    protocol = (root / "docs/R6_PROTOCOL.md").read_text(encoding="utf-8")
    scope_ok = all(
        x in protocol
        for x in (
            "Word TF-IDF + Logistic Regression",
            "Character TF-IDF + Linear SVM",
            "BERTurk",
            "Türkçe karakter sadeleştirme",
            "Kontrollü yazım hataları",
            "Kapsam dışı",
            "paraphrase",
            "URL enjeksiyonu",
        )
    )
    if not scope_ok:
        issues.append("protocol_scope_drift")

    return {
        "ok": not issues,
        "issues": issues,
        "lock_a": {"status": lock.get("status"), "id": lock.get("lock_id")},
        "validator_normal_full_pass": val_n.get("full_validation_pass"),
        "validator_heldout_full_pass": val_h.get("full_validation_pass"),
        "local_manifests_present": local_ok,
        "local_full_revalidation": full_revalidation,
        "protocol_scope_ok": scope_ok,
        "input_policy": "H4_SAFE",
        "note": "Full validator required; manifest IDs are not used as self known_ids.",
    }


def verify_final_test_guard() -> dict:
    root = project_root()
    try:
        ftg.verify_lock_a_integrity(root)
        lock_a_ok = True
        lock_a_err = None
    except ftg.FinalTestAccessError as exc:
        lock_a_ok = False
        lock_a_err = str(exc)
    try:
        ftg.assert_training_partitions_only(["train", "validation"], root=root)
        train_ok = True
        train_err = None
    except ftg.FinalTestAccessError as exc:
        train_ok = False
        train_err = str(exc)
    try:
        ftg.assert_training_partitions_only(["train", "test"], root=root)
        train_test_blocked = False
        train_test_err = None
    except ftg.FinalTestAccessError as exc:
        train_test_blocked = True
        train_test_err = str(exc)
    try:
        ftg.assert_final_evaluation_access(["test"], root=root)
        final_open = True
        final_err = None
    except ftg.FinalTestAccessError as exc:
        final_open = False
        final_err = str(exc)
    b = ftg.lock_b_status(root)
    # Weak Lock B (status+empty dict) must NOT unlock
    weak_rejected = not ftg.validate_lock_b_evidence(
        {
            "status": "LOCKED",
            "unlock_final_test": True,
            "selected_hyperparameters": {},
            "lock_id": "R6_FINAL_EVALUATION_LOCK_B",
        },
        root=root,
    )["unlocked_for_final_test"]
    return {
        "ok": (
            lock_a_ok
            and train_ok
            and train_test_blocked
            and (not final_open)
            and (not b["unlocked_for_final_test"])
            and weak_rejected
        ),
        "lock_a_integrity_ok": lock_a_ok,
        "lock_a_err": lock_a_err,
        "train_validation_allowed": train_ok,
        "train_err": train_err,
        "train_plus_test_blocked_on_training_path": train_test_blocked,
        "train_test_err": train_test_err,
        "final_eval_blocked_without_complete_lock_b": not final_open,
        "final_err": final_err,
        "weak_lock_b_rejected": weak_rejected,
        "lock_b": b,
    }


def main() -> int:
    root = project_root()
    out = root / "results" / "a2"
    out.mkdir(parents=True, exist_ok=True)
    integrity = corpus.integrity_snapshot(root)
    payload = {
        "stage": "A2_AUDIT",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "f007": verify_f007(),
        "f013": verify_f013(),
        "f019": verify_f019(),
        "r6": verify_r6_splits(),
        "final_test_guard": verify_final_test_guard(),
        "integrity": integrity,
        "integrity_ok": all(v["match"] for v in integrity.values()),
        "reference": REFERENCE,
    }
    payload["all_audit_ok"] = all(
        [
            payload["f007"]["ok"],
            payload["f013"]["ok"],
            payload["f019"]["ok"],
            payload["r6"]["ok"],
            payload["final_test_guard"]["ok"],
            payload["integrity_ok"],
        ]
    )
    path = out / "a2_audit_evidence.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("all_audit_ok", payload["all_audit_ok"])
    for k in ("f007", "f013", "f019", "r6", "final_test_guard"):
        print(k, payload[k]["ok"], payload[k].get("issues"))
    return 0 if payload["all_audit_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Integrated R7–R9 runner: preflight → Word LR → Char SVM → BERTurk → summary."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import experiment_data as ed
import r7_word_lr as r7
import r8_char_svm as r8
import r9_berturk as r9
import training_common as tc


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def main() -> int:
    root = project_root()
    out_dir = root / "results" / "r7_r9"
    out_dir.mkdir(parents=True, exist_ok=True)
    local_dir = root / "experiments" / "r7_r9" / "local"
    local_dir.mkdir(parents=True, exist_ok=True)

    disk_start = {
        "project_free_bytes": tc.disk_free_bytes(root),
        "captured_at_utc": tc.utc_now(),
    }
    env = tc.environment_fingerprint(root)
    tc.atomic_write_json(out_dir / "environment_fingerprint.json", env)
    tc.atomic_write_json(out_dir / "disk_start.json", disk_start)

    status: dict = {
        "stage": "R7_R9",
        "started_at_utc": tc.utc_now(),
        "disk_start": disk_start,
        "steps": {},
    }

    try:
        print("=== PREFLIGHT ===", flush=True)
        pre = ed.preflight_for_training(root)
        # Drop heavy caches from persisted status
        pre_public = {k: v for k, v in pre.items() if not k.startswith("_")}
        tc.atomic_write_json(out_dir / "preflight.json", pre_public)
        status["steps"]["preflight"] = {"ok": True, **pre_public}
        print("preflight OK", flush=True)
    except Exception as exc:  # noqa: BLE001
        status["steps"]["preflight"] = {
            "ok": False,
            "error": f"{type(exc).__name__}:{exc}",
            "traceback": traceback.format_exc(),
        }
        status["stopped"] = True
        tc.atomic_write_json(out_dir / "run_status.json", status)
        print("PREFLIGHT FAILED — abort training", flush=True)
        print(traceback.format_exc(), flush=True)
        return 2

    # R7
    try:
        print("=== R7 Word LR ===", flush=True)
        r7_reports = {}
        for protocol in ("normal", "heldout"):
            r7_reports[protocol] = r7.run_protocol(
                protocol, root=root, preflight=pre
            )
            print(
                f"R7 {protocol} macro_f1="
                f"{r7_reports[protocol]['selection']['macro_f1']:.4f}",
                flush=True,
            )
        status["steps"]["r7"] = {
            "ok": True,
            "protocols": {
                k: {
                    "macro_f1": v["selection"]["macro_f1"],
                    "checkpoint_sha256": v["checkpoint_sha256"],
                    "selected_hyperparameters": v["selected_hyperparameters"],
                }
                for k, v in r7_reports.items()
            },
        }
    except Exception as exc:  # noqa: BLE001
        status["steps"]["r7"] = {
            "ok": False,
            "error": f"{type(exc).__name__}:{exc}",
            "traceback": traceback.format_exc(),
        }
        tc.atomic_write_json(out_dir / "run_status.json", status)
        print("R7 FAILED", flush=True)
        print(traceback.format_exc(), flush=True)
        return 3

    # R8
    try:
        print("=== R8 Char SVM ===", flush=True)
        r8_reports = {}
        for protocol in ("normal", "heldout"):
            r8_reports[protocol] = r8.run_protocol(
                protocol, root=root, preflight=pre
            )
            print(
                f"R8 {protocol} macro_f1="
                f"{r8_reports[protocol]['selection']['macro_f1']:.4f}",
                flush=True,
            )
        status["steps"]["r8"] = {
            "ok": True,
            "protocols": {
                k: {
                    "macro_f1": v["selection"]["macro_f1"],
                    "checkpoint_sha256": v["checkpoint_sha256"],
                    "selected_hyperparameters": v["selected_hyperparameters"],
                }
                for k, v in r8_reports.items()
            },
        }
    except Exception as exc:  # noqa: BLE001
        status["steps"]["r8"] = {
            "ok": False,
            "error": f"{type(exc).__name__}:{exc}",
            "traceback": traceback.format_exc(),
        }
        tc.atomic_write_json(out_dir / "run_status.json", status)
        print("R8 FAILED", flush=True)
        print(traceback.format_exc(), flush=True)
        return 4

    # R9 pilot + train
    try:
        print("=== R9 BERTurk ===", flush=True)
        data = ed.load_partition_examples(
            "normal",
            ["train"],
            root=root,
            purpose="pilot",
            universe=pre["_universe_cache"],
            validated=pre["_validated"]["normal"],
        )
        texts = [e.text for e in data["train"]]
        pilot = r9.run_memory_pilot(root=root, train_texts=texts)
        (out_dir / "berturk").mkdir(parents=True, exist_ok=True)
        tc.atomic_write_json(out_dir / "berturk" / "pilot_report.json", pilot)
        rev = r9.write_revision_lock(root, pilot)
        r9_reports = {}
        for protocol in ("normal", "heldout"):
            r9_reports[protocol] = r9.train_protocol(
                protocol, root=root, preflight=pre, pilot=pilot
            )
            print(
                f"R9 {protocol} status={r9_reports[protocol].get('status')}",
                flush=True,
            )
        status["steps"]["r9"] = {
            "ok": True,
            "pilot_feasible": pilot["feasibility"]["feasible_for_full_training"],
            "revision": str(rev.relative_to(root)),
            "protocols": {
                k: {
                    "status": v.get("status"),
                    "macro_f1": (v.get("selection") or {}).get("macro_f1"),
                    "checkpoint_sha256": v.get("checkpoint_sha256"),
                    "reason": v.get("reason"),
                }
                for k, v in r9_reports.items()
            },
        }
    except Exception as exc:  # noqa: BLE001
        status["steps"]["r9"] = {
            "ok": False,
            "error": f"{type(exc).__name__}:{exc}",
            "traceback": traceback.format_exc(),
        }
        print("R9 FAILED", flush=True)
        print(traceback.format_exc(), flush=True)

    status["finished_at_utc"] = tc.utc_now()
    status["disk_end"] = {
        "project_free_bytes": tc.disk_free_bytes(root),
        "captured_at_utc": tc.utc_now(),
    }
    tc.atomic_write_json(out_dir / "run_status.json", status)
    print(json.dumps({k: status[k] for k in status if k != "steps"}, indent=2), flush=True)
    print("R7 ok", status["steps"].get("r7", {}).get("ok"), flush=True)
    print("R8 ok", status["steps"].get("r8", {}).get("ok"), flush=True)
    print("R9", status["steps"].get("r9"), flush=True)
    return 0 if status["steps"].get("r7", {}).get("ok") and status["steps"].get("r8", {}).get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

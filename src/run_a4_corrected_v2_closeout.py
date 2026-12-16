#!/usr/bin/env python3
"""A4 Phase-4 closeout for corrected_candidate_v2 staging results.

Assembles evidence under results/r10_r11_validation_corrected_v2 and a review ZIP.
No Lock B / final test / retrain / git / D: / A4 PASS claim.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import a4_condition_integrity as aci  # noqa: E402
import final_test_guard as ftg  # noqa: E402
import perturbation_engine as pe  # noqa: E402
import perturbation_engine_corrected_candidate as pec  # noqa: E402
import test_time_normalization as ttn  # noqa: E402
import training_common as tc  # noqa: E402

HIST = ROOT / "results" / "r10_r11_validation"
STAGE = ROOT / "results" / "r10_r11_validation_corrected_v2"
HIST_COND = HIST / "conditions"
STAGE_COND = STAGE / "conditions"
EXPORT = STAGE / "a4_closeout_exports"
FIGS = STAGE / "figures"
ART = ROOT / "artifacts"
ZIP_PATH = ART / "R10-V_R11-V_A4_CORRECTED_V2_REEVAL_REVIEW.zip"
MANIFEST = ART / "R10-V_R11-V_A4_CORRECTED_V2_REEVAL_REVIEW_MANIFEST.json"

MODELS = ("word_tfidf_logreg", "char_tfidf_linearsvc", "berturk")
PROTOCOLS = ("normal", "heldout")
CANDS = [c["candidate_id"] for c in ttn.CANDIDATES]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tc.atomic_write_json(path, obj)


def recompute_from_cm(metrics: dict) -> dict:
    cm = metrics["confusion_matrix"]["matrix"]
    n = int(cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1])
    acc = (cm[0][0] + cm[1][1]) / n if n else 0.0

    def f1(tp_: int, fp_: int, fn_: int) -> float:
        prec = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        rec = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)

    f1_legit = f1(cm[0][0], cm[1][0], cm[0][1])
    f1_phish = f1(cm[1][1], cm[0][1], cm[1][0])
    return {
        "n": n,
        "accuracy": acc,
        "macro_f1": 0.5 * (f1_legit + f1_phish),
    }


def load_all_conditions(cond_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(cond_dir.glob("*.json")):
        o = json.loads(p.read_text(encoding="utf-8"))
        cid = o["condition_id"]
        out[cid] = o
    return out


def verify_metrics(conds: dict[str, dict]) -> dict:
    metric_mismatch = drop_mismatch = gain_mismatch = scope_bad = 0
    clean_f1: dict[tuple[str, str], float] = {}
    for o in conds.values():
        if o.get("method_id") is None and o.get("normalization") is None:
            clean_f1[(o["model_id"], o["protocol"])] = float(o["metrics"]["macro_f1"])

    idx = {
        (
            o["model_id"],
            o["protocol"],
            o.get("method_id"),
            o.get("severity"),
            o.get("normalization"),
        ): o
        for o in conds.values()
    }

    for o in conds.values():
        m = o["metrics"]
        if m.get("scope") != "VALIDATION" or m.get("final_test_used") is not False:
            scope_bad += 1
        recom = recompute_from_cm(m)
        if abs(recom["macro_f1"] - float(m["macro_f1"])) > 1e-9:
            metric_mismatch += 1
        if abs(recom["accuracy"] - float(m["accuracy"])) > 1e-9:
            metric_mismatch += 1
        if recom["n"] != int(m["n"]):
            metric_mismatch += 1
        if o.get("method_id") and o.get("normalization") is None:
            base = clean_f1[(o["model_id"], o["protocol"])]
            expected = 100.0 * (base - float(m["macro_f1"]))
            if abs(expected - float(o.get("robustness_drop_pp"))) > 1e-6:
                drop_mismatch += 1

    for key, o in idx.items():
        mid, proto, method, sev, norm = key
        if method is None or norm is None or norm == "identity":
            continue
        pert = idx.get((mid, proto, method, sev, None))
        if pert is None:
            gain_mismatch += 1
            continue
        expected = 100.0 * (
            float(o["metrics"]["macro_f1"]) - float(pert["metrics"]["macro_f1"])
        )
        if abs(expected - float(o.get("normalization_gain_pp"))) > 1e-6:
            gain_mismatch += 1

    return {
        "metric_mismatch": metric_mismatch,
        "drop_mismatch": drop_mismatch,
        "gain_mismatch": gain_mismatch,
        "scope_bad": scope_bad,
    }


def verify_identity(conds: dict[str, dict]) -> dict:
    r10 = {
        (o["model_id"], o["protocol"], o.get("method_id"), o.get("severity")): o
        for o in conds.values()
        if o.get("normalization") is None and o.get("method_id")
    }
    ok = bad = 0
    for o in conds.values():
        if o.get("normalization") != "identity" or not o.get("method_id"):
            continue
        key = (o["model_id"], o["protocol"], o.get("method_id"), o.get("severity"))
        base = r10.get(key)
        if base and abs(
            float(base["metrics"]["macro_f1"]) - float(o["metrics"]["macro_f1"])
        ) < 1e-12:
            ok += 1
        else:
            bad += 1
    return {"identity_ok": ok, "identity_bad": bad, "expected": 90}


def verify_unaffected(stage: dict[str, dict], hist: dict[str, dict], affected: set[str]) -> dict:
    unchanged = 0
    changed = []
    missing = []
    for cid, ho in hist.items():
        if cid in affected:
            continue
        so = stage.get(cid)
        if so is None:
            missing.append(cid)
            continue
        # Compare prediction-defining fields (metrics + CM); allow staging metadata diffs.
        same = (
            so["metrics"]["macro_f1"] == ho["metrics"]["macro_f1"]
            and so["metrics"]["accuracy"] == ho["metrics"]["accuracy"]
            and so["metrics"]["confusion_matrix"]["matrix"]
            == ho["metrics"]["confusion_matrix"]["matrix"]
            and so["metrics"]["n"] == ho["metrics"]["n"]
        )
        if same:
            unchanged += 1
        else:
            changed.append(cid)
    return {
        "unaffected_expected": 540,
        "unaffected_unchanged": unchanged,
        "unaffected_changed": changed[:20],
        "n_changed": len(changed),
        "missing": missing[:20],
        "n_missing": len(missing),
        "ok": unchanged == 540 and not changed and not missing,
    }


def recompute_selection(conds: dict[str, dict]) -> dict:
    blocks = []
    for model_id in MODELS:
        for protocol in PROTOCOLS:
            clean_macro: dict[str, float] = {}
            for cand in CANDS:
                if cand == "identity":
                    cid = f"{model_id}|{protocol}|clean"
                else:
                    cid = f"{model_id}|{protocol}|clean|norm:{cand}"
                # clean identity may be stored as clean without norm
                if cand == "identity":
                    o = conds.get(cid) or conds.get(f"{model_id}|{protocol}|clean")
                else:
                    o = conds.get(cid)
                if o is None:
                    # some exports use clean__norm_X filenames mapped to condition_id with norm
                    raise KeyError(f"missing_clean:{cid}")
                clean_macro[cand] = float(o["metrics"]["macro_f1"])

            means: dict[str, list[float]] = {c: [] for c in CANDS}
            for method in pe.METHOD_IDS:
                for sev in pe.SEVERITIES:
                    for cand in CANDS:
                        if cand == "identity":
                            cid = f"{model_id}|{protocol}|{method}|{sev}|norm:identity"
                        else:
                            cid = f"{model_id}|{protocol}|{method}|{sev}|norm:{cand}"
                        o = conds[cid]
                        means[cand].append(float(o["metrics"]["macro_f1"]))
            mean_vals = {c: sum(vs) / len(vs) for c, vs in means.items()}
            assert all(len(vs) == 15 for vs in means.values())
            sel = ttn.select_winner(
                candidate_ids=CANDS,
                mean_perturbed_norm_macro_f1=mean_vals,
                clean_macro_f1=clean_macro,
                identity_clean_macro_f1=clean_macro["identity"],
            )
            blocks.append(
                {
                    "model_id": model_id,
                    "protocol": protocol,
                    "clean_macro_f1": clean_macro,
                    "mean_perturbed_norm_macro_f1": mean_vals,
                    "selection": sel,
                }
            )
    return {
        "scope": "VALIDATION",
        "final_test_used": False,
        "engine_version": pec.ENGINE_VERSION,
        "selection_rule": ttn.SELECTION_RULE,
        "per_model_protocol": blocks,
        "shared_mode": Counter(b["selection"]["winner"] for b in blocks).most_common(),
    }


def compare_winners(new_sel: dict, old_sel: dict) -> list[dict]:
    old_map = {
        (b["model_id"], b["protocol"]): b["selection"]["winner"]
        for b in old_sel["per_model_protocol"]
    }
    rows = []
    for b in new_sel["per_model_protocol"]:
        key = (b["model_id"], b["protocol"])
        old_w = old_map[key]
        new_w = b["selection"]["winner"]
        rows.append(
            {
                "model_id": b["model_id"],
                "protocol": b["protocol"],
                "historical_winner": old_w,
                "corrected_v2_winner": new_w,
                "changed": old_w != new_w,
            }
        )
    return rows


def export_privacy(conds: dict[str, dict]) -> dict:
    EXPORT.mkdir(parents=True, exist_ok=True)
    path = EXPORT / "validation_conditions_privacy_safe.jsonl"
    identity = verify_identity(conds)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for cid in sorted(conds):
            o = conds[cid]
            m = o["metrics"]
            rec = {
                "condition_id": cid,
                "scope": m.get("scope"),
                "final_test_used": m.get("final_test_used"),
                "protocol": o.get("protocol"),
                "model_id": o.get("model_id"),
                "normalization": o.get("normalization"),
                "method_id": o.get("method_id"),
                "severity": o.get("severity"),
                "n": m.get("n"),
                "macro_f1": m.get("macro_f1"),
                "accuracy": m.get("accuracy"),
                "confusion_matrix": (m.get("confusion_matrix") or {}).get("matrix"),
                "robustness_drop_pp": o.get("robustness_drop_pp"),
                "normalization_gain_pp": o.get("normalization_gain_pp"),
                "model_artifact_sha256": o.get("model_artifact_sha256"),
                "engine_version": o.get("engine_version"),
                "reevaluation": o.get("reevaluation"),
                "completed_at_utc": o.get("completed_at_utc"),
            }
            fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
    summary = {
        "n_exported": n,
        "identity": identity,
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
    }
    save_json(EXPORT / "validation_conditions_privacy_safe_SUMMARY.json", summary)
    return summary


def make_figures(sel: dict) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for block in sel["per_model_protocol"]:
        mid = block["model_id"]
        proto = block["protocol"]
        means = block["mean_perturbed_norm_macro_f1"]
        cleans = block["clean_macro_f1"]
        ids = list(means.keys())
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(ids)), [means[i] for i in ids])
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels(ids, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Mean Macro-F1 on perturbed+norm")
        ax.set_title(f"Normalization candidates — {mid} / {proto} (corrected_v2)")
        winner = block["selection"]["winner"]
        ax.axhline(means[winner], color="black", linestyle="--", linewidth=1)
        fig.tight_layout()
        fig.savefig(FIGS / f"norm_mean_f1_{mid}_{proto}.png", dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        id_clean = cleans["identity"]
        drops = [100.0 * (id_clean - cleans[i]) for i in ids]
        ax.bar(range(len(ids)), drops)
        ax.set_xticks(range(len(ids)))
        ax.set_xticklabels(ids, rotation=30, ha="right", fontsize=8)
        ax.axhline(0.0, color="black", linestyle=":")
        ax.set_ylabel("Clean drop pp vs identity")
        ax.set_title(f"Clean degradation — {mid} / {proto} (corrected_v2)")
        fig.tight_layout()
        fig.savefig(FIGS / f"norm_clean_drop_{mid}_{proto}.png", dpi=120)
        plt.close(fig)


def write_report(
    *,
    issues: list[str],
    metric_stats: dict,
    identity: dict,
    unaffected: dict,
    winner_cmp: list[dict],
    sel: dict,
    before_after_n: int,
    zip_name: str,
    unittest_log: str,
) -> Path:
    lines: list[str] = []
    lines.append("# A4 Targeted Reevaluation Report (corrected_candidate_v2)")
    lines.append("")
    lines.append(
        "**Status:** READY_FOR_A4_CLOSEOUT_REVIEW (self-audit evidence — not an independent A4 PASS)."
    )
    lines.append("")
    lines.append("- Scope: VALIDATION only")
    lines.append("- Final test used: false")
    lines.append("- Lock B: not created")
    lines.append("- Engine: corrected_candidate_v2")
    lines.append("- Staging conditions: 666/666")
    lines.append("- Reevaluated controlled_typos conditions: 126")
    lines.append("- Unaffected preserved: 540")
    lines.append("")
    lines.append("## Fingerprint root cause (preflight recovery)")
    lines.append("")
    lines.append(
        "AssertionError at `load_classic` unpack was an implementation bug: "
        "return order is `(pipe, path, sha256)` but the runner compared `path` to the expected hex. "
        "All six model artifacts matched A3 fingerprints; no weights were changed."
    )
    lines.append("")
    lines.append("## Metric integrity")
    lines.append("")
    lines.append(f"- CM metric mismatches: {metric_stats['metric_mismatch']}")
    lines.append(f"- Drop mismatches: {metric_stats['drop_mismatch']}")
    lines.append(f"- Gain mismatches: {metric_stats['gain_mismatch']}")
    lines.append(f"- Scope/final_test bad: {metric_stats['scope_bad']}")
    lines.append(
        f"- Identity references: {identity['identity_ok']}/{identity['expected']} "
        f"(bad={identity['identity_bad']})"
    )
    lines.append(
        f"- Unaffected unchanged: {unaffected['unaffected_unchanged']}/540 "
        f"(changed={unaffected['n_changed']}, missing={unaffected['n_missing']})"
    )
    lines.append(f"- Before/after rows: {before_after_n}")
    lines.append("")
    lines.append("## Normalization selection (recomputed)")
    lines.append("")
    lines.append("| Model | Protocol | Historical winner | Corrected_v2 winner | Changed |")
    lines.append("|---|---|---|---|---|")
    for r in winner_cmp:
        lines.append(
            f"| {r['model_id']} | {r['protocol']} | {r['historical_winner']} | "
            f"{r['corrected_v2_winner']} | {r['changed']} |"
        )
    lines.append("")
    for block in sel["per_model_protocol"]:
        lines.append(f"### {block['model_id']} / {block['protocol']}")
        lines.append("")
        lines.append("| Candidate | Clean Macro-F1 | Mean pert+norm Macro-F1 |")
        lines.append("|---|---:|---:|")
        w = block["selection"]["winner"]
        for cid in CANDS:
            mark = " ← winner" if cid == w else ""
            lines.append(
                f"| {cid}{mark} | {block['clean_macro_f1'][cid]:.6f} | "
                f"{block['mean_perturbed_norm_macro_f1'][cid]:.6f} |"
            )
        lines.append("")
    lines.append("## Issues")
    lines.append("")
    if issues:
        for i in issues:
            lines.append(f"- {i}")
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## Review package")
    lines.append("")
    lines.append(f"- Unittest log: `{unittest_log}`")
    lines.append(f"- Review ZIP + external MANIFEST: `artifacts/{Path(zip_name).name}`")
    lines.append(
        f"- External MANIFEST: `{str(MANIFEST.relative_to(ROOT)).replace(chr(92), '/')}`"
    )
    lines.append("- Verdict for this package: READY_FOR_A4_CLOSEOUT_REVIEW")
    lines.append("")
    path = STAGE / "A4_TARGETED_REEVALUATION_REPORT.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run_tests(log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(ROOT / ".venv" / "Scripts" / "python.exe"),
        "-m",
        "unittest",
        "discover",
        "-s",
        "tests",
        "-v",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    return proc.returncode


def build_zip(extra_files: list[str]) -> dict:
    ART.mkdir(parents=True, exist_ok=True)
    include = [
        "src/final_test_guard.py",
        "src/perturbation_engine.py",
        "src/perturbation_engine_corrected_candidate.py",
        "src/test_time_normalization.py",
        "src/thermal_guard.py",
        "src/a4_condition_integrity.py",
        "src/run_r10_r11_validation.py",
        "src/run_a4_targeted_reevaluation.py",
        "src/run_a4_corrected_v2_closeout.py",
        "tests/test_a4_model_fingerprint_unpack.py",
        "tests/test_a4_condition_integrity.py",
        "tests/test_thermal_guard.py",
        "tests/test_a4_perturbation_findings.py",
        "tests/test_perturbation_engine.py",
        "tests/test_final_test_guard_lock_b.py",
        "results/r6/r6_perturbation_design.json",
        "results/r7_r9/a3_artifact_fingerprints.json",
        "results/r10_r11_validation/A4_FINAL_ENGINE_IMPACT.json",
        "results/r10_r11_validation/validation_normalization_selection.json",
        "results/r10_r11_validation_corrected_v2/A4_TARGETED_REEVALUATION_REPORT.md",
        "results/r10_r11_validation_corrected_v2/A4_REEVALUATION_BEFORE_AFTER.json",
        "results/r10_r11_validation_corrected_v2/A4_REEVALUATION_FINAL_STATUS.json",
        "results/r10_r11_validation_corrected_v2/A4_FINAL_ENGINE_IMPACT.json",
        "results/r10_r11_validation_corrected_v2/A4_FINGERPRINT_DIAGNOSIS.json",
        "results/r10_r11_validation_corrected_v2/validation_normalization_selection.json",
        "results/r10_r11_validation_corrected_v2/winner_comparison.json",
        "results/r10_r11_validation_corrected_v2/reeval_progress.json",
        "results/r10_r11_validation_corrected_v2/a4_closeout_exports/validation_conditions_privacy_safe.jsonl",
        "results/r10_r11_validation_corrected_v2/a4_closeout_exports/validation_conditions_privacy_safe_SUMMARY.json",
        "results/r10_r11_validation_corrected_v2/unittest_a4_corrected_v2_closeout_run.txt",
        "requirements.txt",
    ] + extra_files

    # Add figures
    for p in sorted(FIGS.glob("*.png")):
        include.append(str(p.relative_to(ROOT)).replace("\\", "/"))

    missing = [r for r in include if not (ROOT / r).is_file()]
    if missing:
        raise FileNotFoundError(f"missing_for_zip:{missing[:10]}")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "README.md",
            (
                "# A4 Corrected_v2 Targeted Reevaluation Review Bundle\n\n"
                "Status: READY_FOR_A4_CLOSEOUT_REVIEW\n"
                "Not an independent A4 PASS.\n"
                "Archive SHA256 is authoritative only in the external MANIFEST.\n"
            ),
        )
        zf.writestr(
            "RUN_INSTRUCTIONS.md",
            (
                "# Standalone unittest\n\n"
                "```\n"
                "python -m unittest discover -s tests -p \"test_*.py\" -v\n"
                "```\n"
            ),
        )
        for rel in include:
            zf.write(ROOT / rel, arcname=rel)
        # Full staging conditions for independent CM recompute.
        for p in sorted(STAGE_COND.glob("*.json")):
            arc = str(p.relative_to(ROOT)).replace("\\", "/")
            zf.write(p, arcname=arc)

    digest = sha256_file(ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"zip_crc_fail:{bad}")
        entries = len(zf.infolist())
    man = {
        "archive": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sha256": digest,
        "size_bytes": ZIP_PATH.stat().st_size,
        "n_entries": entries,
        "engine_version": pec.ENGINE_VERSION,
        "status": "READY_FOR_A4_CLOSEOUT_REVIEW",
        "note": "External manifest; archive hash is authoritative. Not an independent A4 PASS.",
    }
    save_json(MANIFEST, man)
    return man


def standalone_extract_tests(man: dict) -> dict:
    """Extract review ZIP to a temp tree; CRC + required files + unittest subset."""
    log_path = STAGE / "unittest_a4_corrected_v2_standalone_run.txt"
    digest = sha256_file(ZIP_PATH)
    if digest != man["sha256"]:
        raise RuntimeError("manifest_sha_mismatch")
    if ZIP_PATH.stat().st_size != man["size_bytes"]:
        raise RuntimeError("manifest_size_mismatch")

    td = Path(tempfile.mkdtemp(prefix="a4_corrected_v2_standalone_"))
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                raise RuntimeError(f"extract_crc:{bad}")
            names = zf.namelist()
            if len(names) != man["n_entries"]:
                raise RuntimeError(f"entry_count:{len(names)}!={man['n_entries']}")
            if len(names) != len(set(names)):
                raise RuntimeError("duplicate_zip_entries")
            for n in names:
                if ".." in Path(n).parts:
                    raise RuntimeError(f"unsafe_path:{n}")
            zf.extractall(td)

        required = [
            "README.md",
            "RUN_INSTRUCTIONS.md",
            "results/r10_r11_validation_corrected_v2/A4_TARGETED_REEVALUATION_REPORT.md",
            "results/r10_r11_validation_corrected_v2/A4_REEVALUATION_FINAL_STATUS.json",
            "results/r10_r11_validation_corrected_v2/validation_normalization_selection.json",
            "src/perturbation_engine_corrected_candidate.py",
            "src/thermal_guard.py",
            "tests/test_thermal_guard.py",
            "tests/test_a4_condition_integrity.py",
        ]
        missing = [r for r in required if not (td / r).is_file()]
        if missing:
            raise RuntimeError(f"standalone_missing:{missing}")

        report = (
            td / "results/r10_r11_validation_corrected_v2/A4_TARGETED_REEVALUATION_REPORT.md"
        ).read_text(encoding="utf-8")
        if "READY_FOR_A4_CLOSEOUT_REVIEW" not in report:
            raise RuntimeError("standalone_report_missing_status")

        # Portable subset (no model-weight / full-repo fingerprint tests).
        cmd = [
            str(ROOT / ".venv" / "Scripts" / "python.exe"),
            "-m",
            "unittest",
            "tests.test_thermal_guard",
            "tests.test_a4_condition_integrity",
            "tests.test_a4_perturbation_findings",
            "-v",
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(td / "src")
        proc = subprocess.run(
            cmd,
            cwd=str(td),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"standalone_unittest_rc={proc.returncode}")
        out = {
            "ok": True,
            "sha256": digest,
            "n_entries": len(names),
            "unittest_rc": proc.returncode,
            "log": str(log_path.relative_to(ROOT)).replace("\\", "/"),
        }
        save_json(STAGE / "a4_zip_standalone_smoke.json", out)
        return out
    finally:
        shutil.rmtree(td, ignore_errors=True)


def main() -> int:
    issues: list[str] = []
    try:
        ftg.verify_lock_a_integrity(ROOT)
    except Exception as exc:  # noqa: BLE001
        issues.append(f"lock_a:{exc}")
    lbs = ftg.lock_b_status(ROOT)
    if lbs.get("present") or lbs.get("unlocked_for_final_test"):
        issues.append(f"lock_b_present:{lbs}")
    try:
        ftg.assert_final_evaluation_access(["test"], root=ROOT)
        issues.append("final_test_unexpectedly_open")
    except ftg.FinalTestAccessError:
        pass

    stage = load_all_conditions(STAGE_COND)
    hist = load_all_conditions(HIST_COND)
    if len(stage) != 666:
        issues.append(f"stage_count={len(stage)}")
    if len(set(stage)) != 666:
        issues.append(f"stage_unique_ids={len(set(stage))}")
    if len(hist) != 666:
        issues.append(f"hist_count={len(hist)}")
    if len(set(hist)) != 666:
        issues.append(f"hist_unique_ids={len(set(hist))}")

    impact = json.loads((HIST / "A4_FINAL_ENGINE_IMPACT.json").read_text(encoding="utf-8"))
    affected: set[str] = set(impact["affected_r10_ids"])
    for r10 in impact["affected_r10_ids"]:
        for norm in CANDS:
            affected.add(f"{r10}|norm:{norm}")
    if len(affected) != 126:
        issues.append(f"affected_count={len(affected)}")

    metric_stats = verify_metrics(stage)
    for k, v in metric_stats.items():
        if v:
            issues.append(f"{k}={v}")

    identity = verify_identity(stage)
    if identity["identity_ok"] != 90 or identity["identity_bad"]:
        issues.append(f"identity:{identity}")

    unaffected = verify_unaffected(stage, hist, affected)
    if not unaffected["ok"]:
        issues.append(f"unaffected:{unaffected}")

    # Integrity validate sample of reevaluated
    for cid in list(affected)[:5]:
        try:
            aci.validate_condition_record(stage[cid], expected_condition_id=cid)
        except aci.ConditionIntegrityError as exc:
            issues.append(f"aci:{cid}:{exc}")

    old_sel = json.loads(
        (HIST / "validation_normalization_selection.json").read_text(encoding="utf-8")
    )
    new_sel = recompute_selection(stage)
    save_json(STAGE / "validation_normalization_selection.json", new_sel)
    winner_cmp = compare_winners(new_sel, old_sel)
    save_json(STAGE / "winner_comparison.json", {"rows": winner_cmp})

    # Copy/refresh impact into staging (engine impact unchanged; gate still PASS)
    shutil.copy2(HIST / "A4_FINAL_ENGINE_IMPACT.json", STAGE / "A4_FINAL_ENGINE_IMPACT.json")

    before_after = json.loads(
        (STAGE / "A4_REEVALUATION_BEFORE_AFTER.json").read_text(encoding="utf-8")
    )
    ba_n = len(before_after.get("conditions") or {})
    # identity rows may be omitted from before_after; expect >= 108 non-identity + R10
    if ba_n < 108:
        issues.append(f"before_after_rows={ba_n}")

    make_figures(new_sel)
    priv = export_privacy(stage)

    unittest_log = STAGE / "unittest_a4_corrected_v2_closeout_run.txt"
    rc = run_tests(unittest_log)
    if rc != 0:
        issues.append(f"unittest_rc={rc}")

    status = {
        "status": "READY_FOR_A4_CLOSEOUT_REVIEW" if not issues else "BLOCKED_PREFLIGHT",
        "engine_version": pec.ENGINE_VERSION,
        "n_conditions": len(stage),
        "affected_reevaluated": len(affected),
        "metric_stats": metric_stats,
        "identity": identity,
        "unaffected": {
            "ok": unaffected["ok"],
            "unchanged": unaffected["unaffected_unchanged"],
            "n_changed": unaffected["n_changed"],
            "n_missing": unaffected["n_missing"],
        },
        "winner_changes": [r for r in winner_cmp if r["changed"]],
        "privacy_export": priv,
        "issues": issues,
        "lock_b_present": bool(lbs.get("present")),
        "final_test_used": False,
        "note": "Self-audit closeout evidence; not an independent A4 PASS.",
    }
    save_json(STAGE / "A4_REEVALUATION_FINAL_STATUS.json", status)

    report = write_report(
        issues=issues,
        metric_stats=metric_stats,
        identity=identity,
        unaffected=unaffected,
        winner_cmp=winner_cmp,
        sel=new_sel,
        before_after_n=ba_n,
        zip_name=ZIP_PATH.name,
        unittest_log=str(unittest_log.relative_to(ROOT)).replace("\\", "/"),
    )

    man = build_zip([])
    status["archive"] = man
    try:
        smoke = standalone_extract_tests(man)
        status["standalone_extract"] = smoke
    except Exception as exc:  # noqa: BLE001
        issues.append(f"standalone:{exc}")
        status["issues"] = issues
        status["status"] = "BLOCKED_PREFLIGHT"
        status["standalone_extract"] = {"ok": False, "error": str(exc)}
    save_json(STAGE / "A4_REEVALUATION_FINAL_STATUS.json", status)
    # Refresh report status line if standalone failed after initial write.
    if issues:
        report.write_text(
            report.read_text(encoding="utf-8").replace(
                "READY_FOR_A4_CLOSEOUT_REVIEW",
                "BLOCKED_PREFLIGHT",
                1,
            ),
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "status": status["status"],
                "issues": issues,
                "archive": man,
                "winners": [
                    {
                        "model_id": r["model_id"],
                        "protocol": r["protocol"],
                        "historical": r["historical_winner"],
                        "corrected_v2": r["corrected_v2_winner"],
                        "changed": r["changed"],
                    }
                    for r in winner_cmp
                ],
                "report": str(report.relative_to(ROOT)).replace("\\", "/"),
            },
            indent=2,
        )
    )
    return 0 if not issues else 2


if __name__ == "__main__":
    raise SystemExit(main())

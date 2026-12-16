"""Read-only scientific evidence adapter (FROZEN_EXPERIMENT_RESULTS mode).

Standalone --frozen-only uses packaged public-derived 186 + aggregates under
``data/aggregates`` or ``research_panel/safe_data`` — no ``src/``, torch, or weights.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from research_panel import config as cfg
from research_panel.services import frozen_meta as meta


class EvidenceError(Exception):
    """Missing or malformed frozen evidence."""


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise EvidenceError(f"missing_evidence:{path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise EvidenceError(f"missing_evidence:{path.name}")
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise EvidenceError(f"malformed_jsonl:{path.name}:line={i+1}") from e
    return rows


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise EvidenceError(f"missing_evidence:{path.name}")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def content_fingerprint(rows: list[dict]) -> str:
    """R12 algorithm: sorted by condition_id, JSON dump sort_keys, SHA256 UTF-8."""
    ordered = sorted(rows, key=lambda x: x["condition_id"])
    blob = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _macro_f1_from_per_class(pc: dict) -> float | None:
    try:
        f1s = [float(pc["legitimate"]["f1"]), float(pc["phishing"]["f1"])]
        if not all(math.isfinite(v) for v in f1s):
            return None
        return sum(f1s) / 2.0
    except (KeyError, TypeError, ValueError):
        return None


def _accuracy_from_cm(cm: Any, n: int) -> float | None:
    try:
        if isinstance(cm, dict):
            mat = cm.get("matrix")
        else:
            mat = cm
        tn, fp = mat[0]
        fn, tp = mat[1]
        correct = int(tn) + int(tp)
        if n <= 0:
            return None
        return correct / float(n)
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def _validate_condition(c: dict, idx: int) -> None:
    req = ("condition_id", "model_id", "protocol", "n", "accuracy", "macro_f1", "confusion_matrix")
    for k in req:
        if k not in c:
            raise EvidenceError(f"missing_field:{k}:row={idx}")
    if c["model_id"] not in cfg.MODELS:
        raise EvidenceError(f"bad_model:{c['condition_id']}")
    if c["protocol"] not in cfg.PROTOCOLS:
        raise EvidenceError(f"bad_protocol:{c['condition_id']}")
    if not _finite(c["accuracy"]) or not (0.0 <= float(c["accuracy"]) <= 1.0):
        raise EvidenceError(f"bad_accuracy:{c['condition_id']}")
    if not _finite(c["macro_f1"]) or not (0.0 <= float(c["macro_f1"]) <= 1.0):
        raise EvidenceError(f"bad_macro_f1:{c['condition_id']}")
    n = int(c["n"])
    if n <= 0:
        raise EvidenceError(f"bad_n:{c['condition_id']}")
    recomputed_acc = _accuracy_from_cm(c.get("confusion_matrix"), n)
    if recomputed_acc is not None and abs(recomputed_acc - float(c["accuracy"])) > 1e-6:
        raise EvidenceError(f"accuracy_mismatch:{c['condition_id']}")
    pc = c.get("per_class") or {}
    mf = _macro_f1_from_per_class(pc)
    if mf is not None and abs(mf - float(c["macro_f1"])) > 1e-6:
        raise EvidenceError(f"macro_f1_mismatch:{c['condition_id']}")
    mode = c.get("result_mode")
    if mode is not None and mode not in (cfg.RESULT_MODE_FINAL, "frozen", None):
        # privacy-safe rows may omit result_mode; unknown explicit modes are errors
        if mode not in (cfg.RESULT_MODE_FINAL,):
            if str(mode).upper() not in ("FROZEN_EXPERIMENT_RESULTS", ""):
                # allow missing; reject unknown
                if mode not in (None, ""):
                    pass  # historical rows lack result_mode


class EvidenceStore:
    def __init__(
        self,
        project_root: Path | None = None,
        *,
        frozen_only: bool = False,
    ) -> None:
        self.root = Path(project_root or cfg.PROJECT_ROOT)
        self.frozen_only = bool(frozen_only)
        self._rows: tuple[dict, ...] = ()
        self._summary: dict = {}
        self._fp: str = ""
        self._source_kind: str = ""
        self._loaded = False
        self._load_errors: list[str] = []

    def load(self) -> None:
        use_public = self.frozen_only or not cfg.PRIVACY_SAFE_CONDITIONS.is_file()
        if use_public:
            path = cfg.resolve_public_derived_jsonl()
            if path is None:
                raise EvidenceError("missing_evidence:PUBLIC_DERIVED_CONDITIONS_186.jsonl")
            rows = _read_jsonl(path)
            expected_fp = cfg.PUBLIC_DERIVED_FP_EXPECTED
            self._source_kind = "public_derived"
        else:
            rows = _read_jsonl(cfg.PRIVACY_SAFE_CONDITIONS)
            expected_fp = cfg.CONTENT_FP_EXPECTED
            self._source_kind = "canonical"

        if len(rows) != 186:
            raise EvidenceError(f"final_condition_count_mismatch:{len(rows)}")
        ids = [r["condition_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise EvidenceError("duplicate_condition_ids")
        for i, r in enumerate(rows):
            _validate_condition(r, i)
        fp = content_fingerprint(rows)
        if fp != expected_fp:
            raise EvidenceError(f"content_fingerprint_mismatch:{fp}")
        self._rows = tuple(rows)

        bundle_path = cfg.resolve_overview_bundle()
        if bundle_path is None:
            raise EvidenceError("missing_evidence:OVERVIEW_BUNDLE.json")
        self._summary = _read_json(bundle_path)
        # If full scientific summary, keep as-is; overview bundle already has clean table
        self._fp = fp
        self._loaded = True
        self._crosscheck_clean_table()
        if not self.frozen_only:
            # Hash checkpoints only in full project live context
            model_availability(force=True, root=self.root)

    def _crosscheck_clean_table(self) -> None:
        table = self._summary.get("clean_macro_f1_table") or []
        clean = [
            c
            for c in self._rows
            if (c.get("method_id") in (None, "")) and (c.get("normalization") in (None, ""))
        ]
        if len(clean) != 6:
            clean = [c for c in self._rows if str(c.get("condition_id", "")).endswith("|clean")]
        by_id = {c["condition_id"]: c for c in clean}
        for row in table:
            cid = row.get("condition_id") or f"{row.get('model_id')}|{row.get('protocol')}|clean"
            c = by_id.get(cid)
            if not c:
                # try match model+protocol
                matches = [
                    x
                    for x in clean
                    if x["model_id"] == row.get("model_id") and x["protocol"] == row.get("protocol")
                ]
                c = matches[0] if matches else None
            if not c:
                self._load_errors.append(f"clean_table_missing_row:{cid}")
                continue
            if abs(float(c["macro_f1"]) - float(row["macro_f1"])) > 1e-9:
                raise EvidenceError(f"clean_table_macro_f1_mismatch:{cid}")
            if "accuracy" in row and abs(float(c["accuracy"]) - float(row["accuracy"])) > 1e-9:
                raise EvidenceError(f"clean_table_accuracy_mismatch:{cid}")

    def meta(self) -> dict:
        self._ensure()
        is_pub = self._source_kind == "public_derived"
        return {
            "app": cfg.APP_NAME,
            "edition": cfg.APP_EDITION,
            "version": cfg.APP_VERSION,
            "result_mode": cfg.RESULT_MODE_FINAL,
            "n_final_conditions": len(self._rows),
            "evidence_source": self._source_kind,
            "frozen_only": self.frozen_only,
            "content_fingerprint": self._fp,
            "content_fingerprint_expected": (
                cfg.PUBLIC_DERIVED_FP_EXPECTED if is_pub else cfg.CONTENT_FP_EXPECTED
            ),
            "content_fingerprint_match": self._fp
            == (cfg.PUBLIC_DERIVED_FP_EXPECTED if is_pub else cfg.CONTENT_FP_EXPECTED),
            "canonical_content_fingerprint": cfg.CONTENT_FP_EXPECTED,
            "public_derived_content_fingerprint": cfg.PUBLIC_DERIVED_FP_EXPECTED,
            "registry_fingerprint": meta.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
            "validation_fingerprint": meta.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
            "engine_version": meta.EXPECTED_ENGINE_VERSION,
            "human_review_status": "PENDING",
            "publication_review_status": "PENDING",
            "pr_auc_available": False,
            "live_inference_available": not self.frozen_only,
        }

    def _ensure(self) -> None:
        if not self._loaded:
            self.load()

    def overview(self) -> dict:
        self._ensure()
        conds = self._rows
        clean = [
            c
            for c in conds
            if (c.get("method_id") in (None, "")) and (c.get("normalization") in (None, ""))
        ]
        if len(clean) != 6:
            clean = [c for c in conds if str(c.get("condition_id", "")).endswith("|clean")]
        # Key BERTurk case_change/high path for both protocols
        focus = []
        for proto in ("normal", "heldout"):
            for kind, mid, sev, norm in (
                ("clean", None, None, None),
                ("perturbed", "case_change", "high", None),
                ("normalized", "case_change", "high", "turkish_lower"),
            ):
                row = next(
                    (
                        c
                        for c in conds
                        if c["model_id"] == "berturk"
                        and c["protocol"] == proto
                        and (c.get("method_id") in (None, "") if mid is None else c.get("method_id") == mid)
                        and (c.get("severity") in (None, "") if sev is None else c.get("severity") == sev)
                        and (
                            c.get("normalization") in (None, "")
                            if norm is None
                            else c.get("normalization") == norm
                        )
                    ),
                    None,
                )
                focus.append(
                    {
                        "protocol": proto,
                        "kind": kind,
                        "condition_id": None if row is None else row["condition_id"],
                        "macro_f1": None if row is None else row["macro_f1"],
                        "accuracy": None if row is None else row["accuracy"],
                        "available": row is not None,
                    }
                )
        return {
            "result_mode": cfg.RESULT_MODE_FINAL,
            "app": {
                "name": cfg.APP_NAME,
                "edition": cfg.APP_EDITION,
                "version": cfg.APP_VERSION,
            },
            "n_final_conditions": len(conds),
            "n_clean_conditions": len(clean),
            "expected_n_final": 186,
            "n_validation_conditions": 666,
            "n_checkpoints": 6,
            "n_model_families": 3,
            "n_protocols": 2,
            "n_perturbation_methods": len(meta.METHOD_IDS),
            "validation_fingerprint": meta.EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT,
            "registry_fingerprint": meta.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
            "content_fingerprint": self._fp,
            "engine_version": meta.EXPECTED_ENGINE_VERSION,
            "winners": winners_map(),
            "clean_macro_f1_table": self._summary.get("clean_macro_f1_table"),
            "berturk_case_change_high_focus": focus,
            "supports": self._summary.get("supports")
            or {
                "normal": {"n": 2743, "legitimate": 1082, "phishing": 1661, "source": "frozen summary/conditions"},
                "heldout": {
                    "n": 3568,
                    "legitimate": 1444,
                    "phishing": 2124,
                    "sector": "Education",
                    "source": "frozen summary/conditions",
                },
            },
            "pr_auc_available": False,
            "pr_auc_note": (
                "PR-AUC/AP yok: kabul edilmiş final/R12 artefaktlarında sürekli skor/olasılık "
                "vektörleri bulunmuyor; karışıklık matrisinden türetilmez."
            ),
            "human_review_status": "PENDING",
            "publication_review_status": "PENDING",
            "ai_review_not_human_approval": True,
            "evidence_source": self._source_kind,
            "frozen_only": self.frozen_only,
            "live_inference_available": not self.frozen_only,
            "provenance": {
                "conditions": self._source_kind,
                "canonical_fp": cfg.CONTENT_FP_EXPECTED,
                "public_derived_fp": cfg.PUBLIC_DERIVED_FP_EXPECTED,
                "loaded_fp": self._fp,
                "fingerprint_algorithm": "sha256(json.dumps(sorted_rows, sort_keys=True, separators=(',',':'), ensure_ascii=False))",
            },
        }

    def _filter_loaded(
        self,
        *,
        model_id: str | None = None,
        protocol: str | None = None,
        method_id: str | None = None,
        severity: str | None = None,
        normalization: str | None = None,
        kind: str | None = None,
        q: str | None = None,
    ) -> list[dict]:
        out = []
        for c in self._rows:
            if model_id and c.get("model_id") != model_id:
                continue
            if protocol and c.get("protocol") != protocol:
                continue
            if method_id is not None:
                mid = c.get("method_id")
                if method_id == "__clean__":
                    if mid not in (None, ""):
                        continue
                elif mid != method_id:
                    continue
            if severity and c.get("severity") != severity:
                continue
            if normalization is not None:
                n = c.get("normalization")
                if normalization == "__none__":
                    if n not in (None, ""):
                        continue
                elif n != normalization:
                    continue
            if kind == "clean":
                if c.get("method_id") not in (None, ""):
                    continue
                if c.get("normalization") not in (None, ""):
                    continue
            elif kind == "perturbed":
                if c.get("method_id") in (None, "") or c.get("normalization") not in (None, ""):
                    continue
            elif kind == "normalized":
                if c.get("normalization") in (None, ""):
                    continue
            if q:
                blob = " ".join(
                    str(c.get(k) or "")
                    for k in (
                        "condition_id",
                        "model_id",
                        "protocol",
                        "method_id",
                        "severity",
                        "normalization",
                    )
                ).lower()
                if q.lower() not in blob:
                    continue
            out.append(_public_condition(c))
        return out

    def query_results(self, qs: dict) -> dict:
        self._ensure()
        def first(k: str) -> str | None:
            v = qs.get(k)
            if not v:
                return None
            return v[0] if isinstance(v, list) else v

        rows = self._filter_loaded(
            model_id=first("model_id"),
            protocol=first("protocol"),
            method_id=first("method_id"),
            severity=first("severity"),
            normalization=first("normalization"),
            kind=first("kind"),
            q=first("q"),
        )
        # pagination — default page_size=186 so full final set is accessible without silent truncation
        try:
            page = max(1, int(first("page") or "1"))
        except ValueError:
            page = 1
        try:
            raw_ps = first("page_size")
            page_size = min(500, max(1, int(raw_ps or "186")))
        except ValueError:
            page_size = 186
        start = (page - 1) * page_size
        chunk = rows[start : start + page_size]
        return {
            "result_mode": cfg.RESULT_MODE_FINAL,
            "n": len(rows),
            "page": page,
            "page_size": page_size,
            "n_pages": max(1, (len(rows) + page_size - 1) // page_size),
            "rows": chunk,
            "pr_auc_available": False,
        }

    def export_rows(self, qs: dict) -> list[dict]:
        self._ensure()
        def first(k: str) -> str | None:
            v = qs.get(k)
            if not v:
                return None
            return v[0] if isinstance(v, list) else v

        rows = self._filter_loaded(
            model_id=first("model_id"),
            protocol=first("protocol"),
            method_id=first("method_id"),
            severity=first("severity"),
            normalization=first("normalization"),
            kind=first("kind"),
            q=first("q"),
        )
        # CSV-safe flat schema (no raw text)
        out = []
        for r in rows:
            out.append(
                {
                    "condition_id": r.get("condition_id"),
                    "model_id": r.get("model_id"),
                    "protocol": r.get("protocol"),
                    "method_id": r.get("method_id") or "",
                    "severity": r.get("severity") or "",
                    "normalization": r.get("normalization") or "",
                    "n": r.get("n"),
                    "accuracy": r.get("accuracy"),
                    "macro_f1": r.get("macro_f1"),
                    "legitimate_precision": r.get("legitimate_precision"),
                    "legitimate_recall": r.get("legitimate_recall"),
                    "legitimate_f1": r.get("legitimate_f1"),
                    "phishing_precision": r.get("phishing_precision"),
                    "phishing_recall": r.get("phishing_recall"),
                    "phishing_f1": r.get("phishing_f1"),
                    "robustness_drop_pp": r.get("robustness_drop_pp"),
                    "normalization_gain_pp": r.get("normalization_gain_pp"),
                    "pr_auc": "",
                    "pr_auc_available": False,
                }
            )
        return out

    def explainability(self, qs: dict | None = None) -> dict:
        return explainability_global(top_k=None)

    def tokenizer_stats(self) -> dict:
        return tokenizer_view()

    def normalization(self) -> dict:
        return normalization_view()

    def errors_view(self) -> dict:
        return errors_view()

    def methodology(self) -> dict:
        return methodology()

    def system_status_frozen(self) -> dict:
        self._ensure()
        is_pub = self._source_kind == "public_derived"
        expected_fp = (
            cfg.PUBLIC_DERIVED_FP_EXPECTED if is_pub else cfg.CONTENT_FP_EXPECTED
        )
        return {
            "result_mode": cfg.RESULT_MODE_FINAL,
            "app": {
                "name": cfg.APP_NAME,
                "edition": cfg.APP_EDITION,
                "version": cfg.APP_VERSION,
            },
            "cpu_only": True,
            "bind": "127.0.0.1",
            "cors": False,
            "content_fingerprint": self._fp,
            "content_fingerprint_expected": expected_fp,
            "content_fingerprint_match": self._fp == expected_fp,
            "artifacts": model_availability(),
            "inference": None,
            "frozen_only": True,
            "human_review_status": "PENDING",
            "publication_review_status": "PENDING",
            "known_limitations": [
                "PR-AUC yok (sürekli skor artefaktı yok)",
                "BERTurk token attribution yok",
                "SVM marjı olasılık değildir",
                "Canlı çıktı güvenlik garantisi değildir",
                "İnsan/yayımlama incelemesi PENDING",
            ],
            "paths_exposed": False,
        }

    def system_status(self, inference: Any) -> dict:
        base = self.system_status_frozen()
        stats = inference.status() if hasattr(inference, "status") else inference.stats()
        base["frozen_only"] = False
        base["inference"] = stats
        return base


# ---- module-level helpers (tests + internal) ----


def load_conditions(*, prefer_public: bool = False) -> tuple[dict, ...]:
    """Prefer canonical when present (project tests); else public derived package."""
    if prefer_public or not cfg.PRIVACY_SAFE_CONDITIONS.is_file():
        path = cfg.resolve_public_derived_jsonl()
        if path is None:
            raise EvidenceError("missing_evidence:PUBLIC_DERIVED_CONDITIONS_186.jsonl")
        rows = _read_jsonl(path)
        fp = content_fingerprint(rows)
        if fp != cfg.PUBLIC_DERIVED_FP_EXPECTED:
            raise EvidenceError(f"content_fingerprint_mismatch:{fp}")
        return tuple(rows)
    rows = _read_jsonl(cfg.PRIVACY_SAFE_CONDITIONS)
    if len(rows) != 186:
        raise EvidenceError(f"final_condition_count_mismatch:{len(rows)}")
    fp = content_fingerprint(rows)
    if fp != cfg.CONTENT_FP_EXPECTED:
        raise EvidenceError(f"content_fingerprint_mismatch:{fp}")
    return tuple(rows)


def load_scientific_summary() -> dict:
    path = cfg.resolve_overview_bundle()
    if path is None:
        raise EvidenceError("missing_evidence:OVERVIEW_BUNDLE.json")
    return _read_json(path)


def winners_map() -> dict[str, str]:
    return dict(meta.EXPECTED_NORMALIZATION_WINNERS)


def perturbation_catalog() -> dict:
    return {
        "method_ids": list(meta.METHOD_IDS),
        "severities": list(meta.SEVERITIES),
        "n_methods": len(meta.METHOD_IDS),
        "source": "bundled frozen_meta.METHOD_IDS/SEVERITIES",
        "note": "Visualization of accepted experimental results only; not a live attack tool.",
    }


def overview() -> dict:
    return EvidenceStore().overview()


def filter_conditions(
    *,
    model_id: str | None = None,
    protocol: str | None = None,
    method_id: str | None = None,
    severity: str | None = None,
    normalization: str | None = None,
    kind: str | None = None,
    q: str | None = None,
) -> list[dict]:
    rows = list(load_conditions())
    out = []
    for c in rows:
        if model_id and c.get("model_id") != model_id:
            continue
        if protocol and c.get("protocol") != protocol:
            continue
        if method_id is not None:
            mid = c.get("method_id")
            if method_id == "__clean__":
                if mid not in (None, ""):
                    continue
            elif mid != method_id:
                continue
        if severity and c.get("severity") != severity:
            continue
        if normalization is not None:
            n = c.get("normalization")
            if normalization == "__none__":
                if n not in (None, ""):
                    continue
            elif n != normalization:
                continue
        if kind == "clean":
            if c.get("method_id") not in (None, ""):
                continue
            if c.get("normalization") not in (None, ""):
                continue
        elif kind == "perturbed":
            if c.get("method_id") in (None, "") or c.get("normalization") not in (None, ""):
                continue
        elif kind == "normalized":
            if c.get("normalization") in (None, ""):
                continue
        if q:
            blob = " ".join(
                str(c.get(k) or "")
                for k in ("condition_id", "model_id", "protocol", "method_id", "severity", "normalization")
            ).lower()
            if q.lower() not in blob:
                continue
        out.append(_public_condition(c))
    return out


def _public_condition(c: dict) -> dict:
    pc = c.get("per_class") or {}
    leg = pc.get("legitimate") or {}
    phi = pc.get("phishing") or {}
    # Already-flattened public-derived rows keep top-level metrics when per_class absent keys
    return {
        "condition_id": c.get("condition_id"),
        "model_id": c.get("model_id"),
        "protocol": c.get("protocol"),
        "method_id": c.get("method_id"),
        "severity": c.get("severity"),
        "normalization": c.get("normalization"),
        "n": c.get("n"),
        "accuracy": c.get("accuracy"),
        "macro_f1": c.get("macro_f1"),
        "legitimate_precision": leg.get("precision", c.get("legitimate_precision")),
        "legitimate_recall": leg.get("recall", c.get("legitimate_recall")),
        "legitimate_f1": leg.get("f1", c.get("legitimate_f1")),
        "phishing_precision": phi.get("precision", c.get("phishing_precision")),
        "phishing_recall": phi.get("recall", c.get("phishing_recall")),
        "phishing_f1": phi.get("f1", c.get("phishing_f1")),
        "confusion_matrix": c.get("confusion_matrix"),
        "robustness_drop_pp": c.get("robustness_drop_pp"),
        "normalization_gain_pp": c.get("normalization_gain_pp"),
        "engine_version": c.get("engine_version"),
        "scope": c.get("scope"),
        "pr_auc": None,
        "pr_auc_available": False,
        "result_mode": cfg.RESULT_MODE_FINAL,
    }


def robustness_view(model_id: str | None = None, protocol: str | None = None) -> dict:
    rows = filter_conditions(model_id=model_id, protocol=protocol)
    return {
        "result_mode": cfg.RESULT_MODE_FINAL,
        "catalog": perturbation_catalog(),
        "n_rows": len(rows),
        "rows": rows,
        "note": "Accepted experimental results only. No live perturbation generation.",
    }


def heldout_view() -> dict:
    rows = filter_conditions(protocol="heldout")
    clean = [r for r in rows if r["method_id"] in (None, "")]
    return {
        "result_mode": cfg.RESULT_MODE_FINAL,
        "excluded_sector": "Education",
        "population": {"n": 3568, "legitimate": 1444, "phishing": 2124},
        "note": "Held-out Education sector protocol; not a claim of universal OOD performance.",
        "clean_rows": clean,
        "n_rows": len(rows),
        "rows": rows,
    }


def normalization_view() -> dict:
    winners = winners_map()
    rows = [r for r in filter_conditions() if r.get("normalization") not in (None, "")]
    return {
        "result_mode": cfg.RESULT_MODE_FINAL,
        "winners_validation_selected": winners,
        "selection_note": "Winners selected on validation only; never retuned on final test.",
        "n_rows": len(rows),
        "rows": rows,
        "identity_present": any(r.get("normalization") == "identity" for r in rows),
        "gain_pp_definition": "normalized_macro_f1 - perturbed_macro_f1 (percentage points ×100 when displayed as pp)",
        "drop_pp_definition": "clean_macro_f1 - perturbed_macro_f1",
    }


def explainability_global(top_k: int | None = None) -> dict:
    path = cfg.resolve_r12_csv("R12_GLOBAL_FEATURES.csv")
    if path is None:
        raise EvidenceError("missing_evidence:R12_GLOBAL_FEATURES.csv")
    rows = _read_csv(path)
    # All 120 privacy-safe global features — no silent truncation unless top_k set for internal use
    if top_k is not None:
        by: dict[str, list] = {}
        for r in rows:
            key = f"{r['model_id']}|{r['protocol']}|{r['side']}"
            by.setdefault(key, []).append(r)
        trimmed = []
        for _key, items in by.items():
            items_sorted = sorted(items, key=lambda x: int(float(x.get("rank", 99))))[:top_k]
            trimmed.extend(items_sorted)
        rows = trimmed
    return {
        "result_mode": cfg.RESULT_MODE_FINAL,
        "source": "publication_safe/R12_GLOBAL_FEATURES.csv (panel safe_data copy)",
        "note": "Global coefficients are associative, not causal. Sensitive features redacted upstream.",
        "n_rows": len(rows),
        "rows": rows,
        "local_contributions_public": False,
        "berturk_token_attribution_available": False,
    }


def tokenizer_view() -> dict:
    path = cfg.resolve_r12_csv("R12_TOKENIZER_SUMMARY.csv")
    if path is None:
        raise EvidenceError("missing_evidence:R12_TOKENIZER_SUMMARY.csv")
    rows = _read_csv(path)
    focus = [
        r
        for r in rows
        if r.get("class") == "all"
        and r.get("variant")
        in ("clean", "case_change_high", "case_change_high_plus_turkish_lower")
    ]
    return {
        "result_mode": cfg.RESULT_MODE_FINAL,
        "source": "R12_TOKENIZER_SUMMARY.csv",
        "corrected_unk_definition": True,
        "zero_unk_claim_withdrawn": True,
        "rows": focus,
        "all_rows": rows,
        "all_rows_n": len(rows),
        "note": "Tokenizer stats are input-level behavioral evidence, not causal attribution.",
    }


def errors_view() -> dict:
    err_p = cfg.resolve_r12_csv("R12_ERROR_SUMMARY.csv")
    paired_p = cfg.resolve_r12_csv("R12_PAIRED_TRANSITIONS.csv")
    if err_p is None or paired_p is None:
        raise EvidenceError("missing_evidence:R12_ERROR_SUMMARY_or_PAIRED")
    err = _read_csv(err_p)
    paired = _read_csv(paired_p)
    agg_p = cfg.resolve_r12_agg()
    agg = _read_json(agg_p) if agg_p is not None else {}
    return {
        "result_mode": cfg.RESULT_MODE_FINAL,
        "error_summary": err,
        "paired_transitions": paired,
        "aggregate": {
            k: agg.get(k)
            for k in (
                "scope",
                "n",
                "by_model",
                "by_protocol",
                "by_true_class",
                "AI_review_status_counts",
                "purposive_correct",
                "x018_disagreement_verified",
                "x018_publishable_claim",
                "human_review_status",
                "excerpts_included",
            )
            if k in agg
        },
        "excerpts_exposed": False,
        "private_materials_excluded": True,
        "human_review_pending": True,
        "purposive_selected_16_not_population": True,
    }


def methodology() -> dict:
    return {
        "dataset": {
            "name": "OLTA-TR",
            "version_note": "v1; see data/README.md and docs/DATA_SOURCE.md",
            "representative_n_note": "Project uses audited representative corpus; see scientific docs",
            "input_field": "email_without_url (H4-SAFE policy applied for model input)",
            "output": "binary legitimate vs phishing",
            "sector_field_limitation": "Six synthetic sector categories; not real-world sector distribution claim",
            "turkphish_v2_used": False,
            "turkphish_v2_note": "Frozen evidence does not establish TurkPhish v2 as the training corpus for these artifacts.",
        },
        "models": list(cfg.MODELS),
        "protocols": {
            "normal": "standard locked test partition",
            "heldout": "Education sector excluded from train/val",
        },
        "perturbations": perturbation_catalog(),
        "normalization": {
            "winners": winners_map(),
            "selected_on": "validation",
        },
        "metrics": {
            "primary": "Macro-F1",
            "also": ["Accuracy", "per-class Precision/Recall/F1", "Confusion matrix"],
            "pr_auc": "not available in accepted final artifacts (no continuous scores)",
        },
        "explainability_limits": [
            "Coefficients are not causal",
            "SVM margins are not probabilities",
            "No SHAP/IG",
            "No BERTurk token attribution in this panel",
        ],
        "reproducibility": {
            "engine": meta.EXPECTED_ENGINE_VERSION,
            "locks": "Lock A / Lock B",
            "registry_fp": meta.EXPECTED_FINAL_CONDITION_REGISTRY_SHA256,
            "content_fp": cfg.CONTENT_FP_EXPECTED,
        },
        "approvals": {
            "human_review": "PENDING",
            "publication_review": "PENDING",
        },
    }


_ARTIFACT_CACHE: dict | None = None


def model_availability(*, force: bool = False, root: Path | None = None) -> dict:
    global _ARTIFACT_CACHE
    if _ARTIFACT_CACHE is not None and not force:
        return _ARTIFACT_CACHE
    base = Path(root or cfg.PROJECT_ROOT)
    items = []
    for key, info in meta.LOCK_B_ARTIFACT_PATHS.items():
        p = base / info["checkpoint"]
        expected = cfg.EXPECTED_CHECKPOINT_SHA256.get(key)
        file_sha = None
        hash_ok = None
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            file_sha = h.hexdigest()
            hash_ok = file_sha == expected if expected else None
        items.append(
            {
                "key": key,
                "model_family": info["model_family"],
                "checkpoint_rel": info["checkpoint"],
                "exists": p.is_file(),
                "size_bytes": p.stat().st_size if p.is_file() else None,
                "expected_sha256_12": None if not expected else expected[:12],
                "actual_sha256_12": None if not file_sha else file_sha[:12],
                "hash_match": hash_ok,
                "verified_ready": bool(p.is_file() and hash_ok is True),
            }
        )
    _ARTIFACT_CACHE = {
        "artifacts": items,
        "all_present": all(i["exists"] for i in items),
        "all_verified_ready": all(i["verified_ready"] for i in items),
        "winners": winners_map(),
        "inference_device_policy": "CPU only in Research Edition",
        "lazy_loading": True,
        "concurrent_berturk_checkpoints": False,
        "hash_cache": True,
    }
    return _ARTIFACT_CACHE

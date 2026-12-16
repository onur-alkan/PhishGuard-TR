"""PhishGuard TR Research Edition — panel configuration (no scientific mutation)."""

from __future__ import annotations

from pathlib import Path

from research_panel.services import frozen_meta as _fm

PANEL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PANEL_ROOT.parent
SRC = PROJECT_ROOT / "src"

APP_NAME = "PhishGuard TR"
APP_EDITION = "Research Edition"
APP_VERSION = "0.2.3-r16"
HOST = "127.0.0.1"
PORT = 8765
MAX_BODY_BYTES = 100_000
MAX_EMAIL_CHARS = 20_000
INFERENCE_TIMEOUT_HINT_S = 120
API_PREFIX = "/api"
RESULT_MODE_FINAL = "FROZEN_EXPERIMENT_RESULTS"
RESULT_MODE_LIVE = "LIVE_MODEL_INFERENCE"

CONTENT_FP_EXPECTED = _fm.CONTENT_FP_CANONICAL
PUBLIC_DERIVED_FP_EXPECTED = _fm.CONTENT_FP_PUBLIC_DERIVED

FINAL_DIR = PROJECT_ROOT / "results" / "final_evaluation_corrected_v2"
R12_DIR = PROJECT_ROOT / "results" / "r12_explainability"
R13_DIR = PROJECT_ROOT / "results" / "r13_research_panel"
R14_DIR = PROJECT_ROOT / "results" / "r14_research_panel"
R15_DIR = PROJECT_ROOT / "results" / "r15_release"
PUB_SAFE = R12_DIR / "publication_safe"
SAFE_DATA = PANEL_ROOT / "safe_data"
# Standalone release package layout (release_staging/data/aggregates)
PACKAGE_AGGREGATES = PROJECT_ROOT / "data" / "aggregates"

PRIVACY_SAFE_CONDITIONS = FINAL_DIR / "FINAL_CONDITIONS_PRIVACY_SAFE.jsonl"
SCIENTIFIC_SUMMARY = FINAL_DIR / "FINAL_SCIENTIFIC_SUMMARY.json"
R12_ERROR_SUMMARY = R12_DIR / "R12_ERROR_SUMMARY.csv"
R12_PAIRED = R12_DIR / "R12_PAIRED_TRANSITIONS.csv"
R12_TOKENIZER = R12_DIR / "R12_TOKENIZER_SUMMARY.csv"
R12_GLOBAL = SAFE_DATA / "R12_GLOBAL_FEATURES.csv"
R12_GLOBAL_PUB = PUB_SAFE / "R12_GLOBAL_FEATURES.csv"
R12_AGG = R12_DIR / "R12_AGGREGATE_ERROR_VIEW.json"
R12_LIMITATIONS = R12_DIR / "R12_LIMITATIONS.md"
R12_INTEGRITY = PUB_SAFE / "R12_EVIDENCE_INTEGRITY.json"

ALLOWED_MODELS = MODELS = ("word_tfidf_logreg", "char_tfidf_linearsvc", "berturk")
ALLOWED_PROTOCOLS = PROTOCOLS = ("normal", "heldout")
CLASSICAL = ("word_tfidf_logreg", "char_tfidf_linearsvc")

LABEL_NAMES = {0: "legitimate", 1: "phishing"}

EXPECTED_CHECKPOINT_SHA256 = {
    "word_tfidf_logreg_normal": (
        "669c2bbe3b7fcbd31a75c982f89783603a32f9a8f406534117893ad010a9c6a1"
    ),
    "word_tfidf_logreg_heldout": (
        "2916eb962e02eaf4be0d543630ec263e76e762797ac9815a2509e1b551f7bdc7"
    ),
    "char_tfidf_linearsvc_normal": (
        "4f51216abeab14904a3801c9f8de26f67b2bfb3714f6dfd6f20a162261da87c3"
    ),
    "char_tfidf_linearsvc_heldout": (
        "de24121fdb2fbeb62178594541d532ad2652b60e1b1482272b4949895a1d4f82"
    ),
    "berturk_normal": (
        "bc667c8ae425172f66ba2c888da8a0b33fc45a9449876399a45eb84151f62d26"
    ),
    "berturk_heldout": (
        "d0e5685c3e38ddc8cec53a34fa35ddfe77000d47b5af00ccda4e8b92d9d78a4a"
    ),
}

PUBLIC_CONDITION_FIELDS = (
    "condition_id",
    "model_id",
    "protocol",
    "method_id",
    "severity",
    "normalization",
    "engine_version",
    "scope",
    "n",
    "accuracy",
    "macro_f1",
    "per_class",
    "confusion_matrix",
    "robustness_drop_pp",
    "normalization_gain_pp",
    "legitimate_precision",
    "legitimate_recall",
    "legitimate_f1",
    "phishing_precision",
    "phishing_recall",
    "phishing_f1",
    "pr_auc",
    "pr_auc_available",
    "result_mode",
)

FORBIDDEN_PATH_PARTS = (
    "..",
    "private",
    ".env",
    "best_model.pt",
    "best_pipeline.joblib",
    "pred_cache",
    "berturk_normal_final",
    "berturk_heldout_final",
    "HUMAN_REVIEW",
    "AI_ASSISTED",
    "REPRESENTATIVE_EXAMPLES",
    "prediction_vectors",
)


def _first_file(*candidates: Path) -> Path | None:
    for p in candidates:
        if p is not None and p.is_file():
            return p
    return None


def resolve_public_derived_jsonl() -> Path | None:
    return _first_file(
        PACKAGE_AGGREGATES / "PUBLIC_DERIVED_CONDITIONS_186.jsonl",
        SAFE_DATA / "PUBLIC_DERIVED_CONDITIONS_186.jsonl",
        R15_DIR / "safe_exports" / "PUBLIC_DERIVED_CONDITIONS_186.jsonl",
    )


def resolve_overview_bundle() -> Path | None:
    return _first_file(
        PACKAGE_AGGREGATES / "OVERVIEW_BUNDLE.json",
        SAFE_DATA / "OVERVIEW_BUNDLE.json",
        R15_DIR / "safe_exports" / "OVERVIEW_BUNDLE.json",
        SCIENTIFIC_SUMMARY,
    )


def resolve_r12_csv(name: str) -> Path | None:
    return _first_file(
        PACKAGE_AGGREGATES / name,
        SAFE_DATA / name,
        R12_DIR / name,
        PUB_SAFE / name,
    )


def resolve_r12_agg() -> Path | None:
    return _first_file(
        PACKAGE_AGGREGATES / "R12_AGGREGATE_ERROR_VIEW.json",
        SAFE_DATA / "R12_AGGREGATE_ERROR_VIEW.json",
        R12_AGG,
    )

"""Bundled frozen metadata for standalone --frozen-only mode (no src/ imports).

Values mirror Lock B / final_test_guard / perturbation_engine constants verified
in the project; this module exists so the release package does not require src/.
"""

from __future__ import annotations

CONTENT_FP_CANONICAL = (
    "554b3402c20f8f02591bc01d22e20b69909496e776e70324041cf445a56641e6"
)
CONTENT_FP_PUBLIC_DERIVED = (
    "f6bb201b9500abe7c20002fa6fd26d4c7de94876b6264d34d08c6b65cc3ebe16"
)

EXPECTED_ENGINE_VERSION = "corrected_candidate_v2"
EXPECTED_FINAL_CONDITION_REGISTRY_SHA256 = (
    "5716fee78a9ebbf3238c8410f19cb5619f047ba52f6854e3f606785443184e99"
)
EXPECTED_CORRECTED_VALIDATION_EVIDENCE_FINGERPRINT = (
    "61fc20f2f8e8665fdc20cae8144f3fa2e88b7f9abc0f57cb1cb298c99406abca"
)

EXPECTED_NORMALIZATION_WINNERS = {
    "word_tfidf_logreg_normal": "turkish_lower",
    "word_tfidf_logreg_heldout": "identity",
    "char_tfidf_linearsvc_normal": "collapse_whitespace",
    "char_tfidf_linearsvc_heldout": "identity",
    "berturk_normal": "turkish_lower",
    "berturk_heldout": "turkish_lower",
}

METHOD_IDS = (
    "turkish_diacritic_simplification",
    "case_change",
    "whitespace_perturbation",
    "punctuation_perturbation",
    "controlled_typos",
)
SEVERITIES = ("low", "medium", "high")

LOCK_B_ARTIFACT_PATHS = {
    "word_tfidf_logreg_normal": {
        "checkpoint": "experiments/r7_r9/local/word_tfidf_logreg/normal/best_pipeline.joblib",
        "selection_report": "results/r7_r9/word_tfidf_logreg/normal/selection_report.json",
        "model_family": "word_tfidf_logreg",
    },
    "word_tfidf_logreg_heldout": {
        "checkpoint": "experiments/r7_r9/local/word_tfidf_logreg/heldout/best_pipeline.joblib",
        "selection_report": "results/r7_r9/word_tfidf_logreg/heldout/selection_report.json",
        "model_family": "word_tfidf_logreg",
    },
    "char_tfidf_linearsvc_normal": {
        "checkpoint": "experiments/r7_r9/local/char_tfidf_linearsvc/normal/best_pipeline.joblib",
        "selection_report": "results/r7_r9/char_tfidf_linearsvc/normal/selection_report.json",
        "model_family": "char_tfidf_linearsvc",
    },
    "char_tfidf_linearsvc_heldout": {
        "checkpoint": "experiments/r7_r9/local/char_tfidf_linearsvc/heldout/best_pipeline.joblib",
        "selection_report": "results/r7_r9/char_tfidf_linearsvc/heldout/selection_report.json",
        "model_family": "char_tfidf_linearsvc",
    },
    "berturk_normal": {
        "checkpoint": "experiments/r7_r9/local/berturk/colab_normal/best_model.pt",
        "selection_report": "results/r7_r9/berturk/colab_normal/selection_report.json",
        "model_family": "berturk",
    },
    "berturk_heldout": {
        "checkpoint": "experiments/r7_r9/local/berturk/colab_heldout/best_model.pt",
        "selection_report": "results/r7_r9/berturk/colab_heldout/selection_report.json",
        "model_family": "berturk",
    },
}

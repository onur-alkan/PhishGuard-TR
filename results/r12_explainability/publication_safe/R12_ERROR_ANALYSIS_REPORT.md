# R12 Error Analysis Report

Descriptive post-hoc error and transition analysis on **full locked test populations** for clean, `case_change|high`, and selected-normalization conditions (all six model/protocol pairs).

## Clean / case_change error counts (population)

- `word_tfidf_logreg|normal|clean`: FP=16 FN=32 (accepted macro-F1=0.9817)
- `word_tfidf_logreg|normal|case_change|high`: FP=105 FN=26 (accepted macro-F1=0.9493)
- `word_tfidf_logreg|heldout|clean`: FP=29 FN=249 (accepted macro-F1=0.9208)
- `word_tfidf_logreg|heldout|case_change|high`: FP=101 FN=169 (accepted macro-F1=0.9220)
- `char_tfidf_linearsvc|normal|clean`: FP=16 FN=23 (accepted macro-F1=0.9851)
- `char_tfidf_linearsvc|normal|case_change|high`: FP=66 FN=7 (accepted macro-F1=0.9719)
- `char_tfidf_linearsvc|heldout|clean`: FP=51 FN=129 (accepted macro-F1=0.9481)
- `char_tfidf_linearsvc|heldout|case_change|high`: FP=123 FN=79 (accepted macro-F1=0.9410)
- `berturk|normal|clean`: FP=9 FN=31 (accepted macro-F1=0.9848)
- `berturk|normal|case_change|high`: FP=1078 FN=0 (accepted macro-F1=0.3812)
- `berturk|heldout|clean`: FP=28 FN=114 (accepted macro-F1=0.9591)
- `berturk|heldout|case_change|high`: FP=1425 FN=0 (accepted macro-F1=0.3874)

## Paired transitions (population)

- `word_tfidf_logreg|normal` clean→case_change|high: C→C=2589, C→W=106, W→C=23, W→W=25 (conservation_ok=True)
- `word_tfidf_logreg|normal` case_change|high→norm:turkish_lower: C→C=2586, C→W=26, W→C=101, W→W=30 (conservation_ok=True)
- `word_tfidf_logreg|heldout` clean→case_change|high: C→C=3180, C→W=110, W→C=118, W→W=160 (conservation_ok=True)
- `word_tfidf_logreg|heldout` case_change|high→norm:identity: C→C=3298, C→W=0, W→C=0, W→W=270 (conservation_ok=True)
- `char_tfidf_linearsvc|normal` clean→case_change|high: C→C=2653, C→W=51, W→C=17, W→W=22 (conservation_ok=True)
- `char_tfidf_linearsvc|normal` case_change|high→norm:collapse_whitespace: C→C=2670, C→W=0, W→C=2, W→W=71 (conservation_ok=True)
- `char_tfidf_linearsvc|heldout` clean→case_change|high: C→C=3312, C→W=76, W→C=54, W→W=126 (conservation_ok=True)
- `char_tfidf_linearsvc|heldout` case_change|high→norm:identity: C→C=3366, C→W=0, W→C=0, W→W=202 (conservation_ok=True)
- `berturk|normal` clean→case_change|high: C→C=1634, C→W=1069, W→C=31, W→W=9 (conservation_ok=True)
- `berturk|normal` case_change|high→norm:turkish_lower: C→C=1637, C→W=28, W→C=1066, W→W=12 (conservation_ok=True)
- `berturk|heldout` clean→case_change|high: C→C=2029, C→W=1397, W→C=114, W→W=28 (conservation_ok=True)
- `berturk|heldout` case_change|high→norm:turkish_lower: C→C=2036, C→W=107, W→C=1390, W→W=35 (conservation_ok=True)

## Stratum eligibility (before sampling)

{
  "berturk|normal": {
    "fp_clean": 9,
    "fn_clean": 31,
    "clean_correct_to_case_change_wrong": 1069,
    "case_change_wrong_to_norm_correct": 1066,
    "case_change_correct_to_norm_wrong": 28,
    "persistent_wrong_clean_and_case": 9
  },
  "berturk|heldout": {
    "fp_clean": 28,
    "fn_clean": 114,
    "clean_correct_to_case_change_wrong": 1397,
    "case_change_wrong_to_norm_correct": 1390,
    "case_change_correct_to_norm_wrong": 107,
    "persistent_wrong_clean_and_case": 28
  },
  "word_tfidf_logreg|normal": {
    "fp_clean": 16,
    "fn_clean": 32,
    "clean_correct_to_case_change_wrong": 106,
    "case_change_wrong_to_norm_correct": 101,
    "case_change_correct_to_norm_wrong": 26,
    "persistent_wrong_clean_and_case": 25
  },
  "char_tfidf_linearsvc|normal": {
    "fp_clean": 16,
    "fn_clean": 23,
    "clean_correct_to_case_change_wrong": 51,
    "case_change_wrong_to_norm_correct": 2,
    "case_change_correct_to_norm_wrong": 0,
    "persistent_wrong_clean_and_case": 22
  },
  "word_tfidf_logreg|heldout": {
    "fp_clean": 29,
    "fn_clean": 249,
    "clean_correct_to_case_change_wrong": 110,
    "case_change_wrong_to_norm_correct": 0,
    "case_change_correct_to_norm_wrong": 0,
    "persistent_wrong_clean_and_case": 160
  },
  "char_tfidf_linearsvc|heldout": {
    "fp_clean": 51,
    "fn_clean": 129,
    "clean_correct_to_case_change_wrong": 76,
    "case_change_wrong_to_norm_correct": 0,
    "case_change_correct_to_norm_wrong": 0,
    "persistent_wrong_clean_and_case": 126
  }
}

## Representative examples: 16 privacy-safe records

Semantic taxonomy labels remain **uncertain_other** until human review (`HUMAN_REVIEW_PENDING`). AI agent did not perform human verification.

Winners used for norm conditions: {'word_tfidf_logreg|normal': 'turkish_lower', 'word_tfidf_logreg|heldout': 'identity', 'char_tfidf_linearsvc|normal': 'collapse_whitespace', 'char_tfidf_linearsvc|heldout': 'identity', 'berturk|normal': 'turkish_lower', 'berturk|heldout': 'turkish_lower'}


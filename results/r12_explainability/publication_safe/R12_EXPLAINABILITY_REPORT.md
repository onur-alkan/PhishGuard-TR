# R12 Explainability Report

Post-hoc descriptive analysis of frozen final-test behavior. Does not alter model selection, normalization winners, thresholds, or primary metrics.

## R12.1 Classical global coefficients

Word TF-IDF + Logistic Regression and Character TF-IDF + LinearSVM, both protocols. Positive coefficients associate with the phishing class (label=1). Coefficients are associative, not causal. LinearSVM margins are not calibrated probabilities.

- **word_tfidf_logreg / normal**: n_features=24047, intercept=1.1695. Top features in `R12_GLOBAL_FEATURES.csv` and `figures/global_coef_word_tfidf_logreg_normal.png`.
- **word_tfidf_logreg / heldout**: n_features=22167, intercept=1.0420. Top features in `R12_GLOBAL_FEATURES.csv` and `figures/global_coef_word_tfidf_logreg_heldout.png`.
- **char_tfidf_linearsvc / normal**: n_features=97690, intercept=0.5617. Top features in `R12_GLOBAL_FEATURES.csv` and `figures/global_coef_char_tfidf_linearsvc_normal.png`.
- **char_tfidf_linearsvc / heldout**: n_features=59562, intercept=0.5230. Top features in `R12_GLOBAL_FEATURES.csv` and `figures/global_coef_char_tfidf_linearsvc_heldout.png`.

## R12.2 Classical local contributions

Computed on 27 deterministically sampled examples (seed=42). Local contribution = TF-IDF × coefficient; decision score reconstructed as intercept + Σ contributions; residual checked against `decision_function`.

## R12.3 BERTurk tokenizer / case_change|high

Population-level tokenizer statistics on locked final-test texts (CPU tokenizer only; no GPU inference). Settings mirror production: max_length=128, truncation=True, padding=max_length. Predictions joined from FINAL_TEST PredCache after input fingerprint verification.

Tokenizer fragmentation is **input-level behavioral evidence**, not model attribution. Attention weights were not used as explanations. No SHAP / IG / full occlusion.

### Measured population tokenizer stats (corrected UNK; BERTurk; full locked test)
- normal / clean: unk_count=1, unk_rate=4.701833e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=79.54, trunc_rate=0.1134 (denom=n_texts), frag=1.551
- normal / case_change_high: unk_count=3, unk_rate=5.567774e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=198.43, trunc_rate=0.7798 (denom=n_texts), frag=3.937
- normal / case_change_high_plus_turkish_lower: unk_count=1, unk_rate=4.761202e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=78.57, trunc_rate=0.1061 (denom=n_texts), frag=1.530
- heldout / clean: unk_count=1, unk_rate=3.776692e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=76.21, trunc_rate=0.1017 (denom=n_texts), frag=1.571
- heldout / case_change_high: unk_count=3, unk_rate=4.515760e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=188.19, trunc_rate=0.7475 (denom=n_texts), frag=3.943
- heldout / case_change_high_plus_turkish_lower: unk_count=1, unk_rate=3.843892e-06 (denom=content_tokens encode(add_special_tokens=False)), mean_tokens_before=74.91, trunc_rate=0.0950 (denom=n_texts), frag=1.541

Önceki sıfır-UNK iddiası geri çekilmiştir (R12-F01). Bu ölçümler ilişkilendiricidir; nedensel değildir.
Figures: `figures/berturk_tokenizer_mean_tokens_before_trunc.png`, `figures/berturk_tokenizer_truncation_pct.png`.

## Metric consistency

All reconstructed focus conditions matched accepted confusion matrices / Macro-F1 / Accuracy: True.

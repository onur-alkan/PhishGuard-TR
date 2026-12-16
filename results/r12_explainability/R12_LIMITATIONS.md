# R12 Limitations

- Post-hoc analysis only; no causal claims from coefficients or tokenizer stats alone.
- LinearSVM decision margins are not probabilities.
- BERTurk explanations here are tokenizer/input-behavior + cached hard predictions; not attribution (no SHAP/IG/occlusion/GPU rescoring).
- Representative examples are a deterministic sample, not the full error population.
- Privacy-safe excerpts may omit context; full raw emails are not published.
- Semantic error taxonomy categories require human review (`HUMAN_REVIEW_PENDING`).
- Duplicate text hashes can map multiple records to one cached prediction by construction; linkage uses locked order + labels + transformed text.
- Thermal reporting corrections are derived from overnight stdout; original logs unchanged.
- Method-specific `realized_edit_rate` units differ (eligible-unit fractions vs edits/100 chars); see readiness inventory.

## Targeted correction notes (R12-F01+)
- Prior UNK≈0 claim withdrawn: UNK was incorrectly filtered via all_special_ids.
- Corrected UNK/fragmentation use content tokens from encode(add_special_tokens=False).
- Regex masking of excerpts is not a complete privacy audit.
- Human semantic taxonomy review remains PENDING.
- Tokenizer length/truncation associations are not proven causal mechanisms.

## Closeout (2026-12-16)
- AI-assisted case review is separate from human review; human_review_status remains PENDING.
- Unapproved excerpts excluded from publication_safe staging.
- Obsolete zero-UNK report rows removed; use corrected UNK rates with explicit denominators.
- Automated name masking is not a complete privacy/licensing audit.

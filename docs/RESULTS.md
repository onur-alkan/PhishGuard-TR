# Results (frozen evidence)

Derived from canonical privacy-safe 186 (`content_fingerprint` `554b3402c20f8f02591bc01d22e20b69909496e776e70324041cf445a56641e6`). Public-derived panel fingerprint `f6bb201b…` is a distinct schema/export.

## Grid

- **186** final conditions = 6 model×protocol groups × 31 (1 clean + 15 perturbed + 15 normalized)
- **666** validation privacy-safe records (selection stage; distinct from final)
- PR-AUC / AP: **N/A**

## Clean Macro-F1

| Model | Protocol | Macro-F1 | Accuracy | n |
|-------|----------|----------|----------|---|
| berturk | normal | 0.9847902631068232 | 0.98541742617572 | 2743 |
| berturk | heldout | 0.9590673228528394 | 0.9602017937219731 | 3568 |
| char_tfidf_linearsvc | normal | 0.9851356111306798 | 0.985781990521327 | 2743 |
| char_tfidf_linearsvc | heldout | 0.948073368681993 | 0.9495515695067265 | 3568 |
| word_tfidf_logreg | normal | 0.9817312975574017 | 0.982500911410864 | 2743 |
| word_tfidf_logreg | heldout | 0.9207682643631004 | 0.922085201793722 | 3568 |

## Normalization winners (validation-selected)

| Key | Winner |
|-----|--------|
| word_tfidf_logreg_normal | turkish_lower |
| word_tfidf_logreg_heldout | identity |
| char_tfidf_linearsvc_normal | collapse_whitespace |
| char_tfidf_linearsvc_heldout | identity |
| berturk_normal | turkish_lower |
| berturk_heldout | turkish_lower |

## R12 AI-assisted case review (not human approval)

Recomputed from private JSONL (excerpts not shipped): **SUPPORTED_DESCRIPTIVE=9**, **TENTATIVE_SEMANTIC=7**. Older 8/7/1 summary remains only in prior audit archives. **HUMAN_REVIEW_PENDING**.

## Live smoke

Six model×protocol CPU smoke pairs were recorded in R15 (`results/r15_release/R15_TEST_REPORT.json` in the original project tree). Not re-run in R16. Requires local checkpoints.

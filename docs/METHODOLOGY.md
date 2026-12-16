# Methodology (summary)

- Dataset: **OLTA-TR** v1 (Zenodo DOI 10.5281/zenodo.19472163), CC BY 4.0 — see project `docs/DATA_SOURCE.md`.
- **TurkPhish v2** is not established as the training corpus for these frozen artifacts.
- Models: Word TF-IDF+LR, Char TF-IDF+LinearSVM, BERTurk; protocols normal & Education held-out.
- Primary metric: Macro-F1; also accuracy, per-class P/R/F1, confusion matrices.
- **PR-AUC / AP**: not available — continuous scores absent from accepted final/R12 evidence (hard labels insufficient). AP ≠ trapezoidal PR-AUC; neither computed in R14/R15.
- Normalization winners selected on validation only; H4-SAFE input policy at inference.
- Sector labels are synthetic; held-out is not a universal OOD claim.

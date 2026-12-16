# Screenshots (genuine desktop captures, 2026-12-16)

Captured from PhishGuard TR **v0.2.3-r16** at 1440×900 viewport. No fabricated UI.

| File | Mode | Content |
|------|------|---------|
| `01_overview_desktop.png` | frozen-only | Research overview: 186 / 666, Macro-F1 chart |
| `02_live_frozen_unavailable.png` | frozen-only | Live panel + benign synthetic input → honest unavailable |
| `03_live_inference_local.png` | full local (weights present) | Same synthetic input → Word TF-IDF+LR prediction |
| `04_model_comparison.png` | frozen-only | Clean model×protocol Macro-F1 table |
| `05_robustness.png` | frozen-only | Robustness lab (accepted conditions; no live attack gen) |
| `06_explainability.png` | frozen-only | Global coefficients (associative, not causal) |
| `07_tokenizer.png` | frozen-only | Tokenizer stats (clean vs case_change high) |

Live prediction screenshot requires local checkpoints; those weights are **not** in this repository package.

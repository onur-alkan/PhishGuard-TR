# Reproducibility

## Fingerprints (verified)

- Canonical privacy-safe 186 content SHA256: `554b3402c20f8f02591bc01d22e20b69909496e776e70324041cf445a56641e6`
- Engine: `corrected_candidate_v2` (Lock A/B)

## Modes

1. **Frozen-results-only** (portable for UI evidence views if aggregates present):
   `python -m research_panel.app --frozen-only --host 127.0.0.1 --port 8765`
2. **Full live** (requires local `.venv`, six checkpoints, BERTurk base cache with `local_files_only`):
   `python -m research_panel.app --host 127.0.0.1 --port 8765`

Weights, raw datasets, and base model cache are **not** redistributed in review ZIPs.

# Setup / Preflight (local)

## Pinned runtime (project `.venv`)

See root `requirements.txt` (e.g. scikit-learn==1.9.1, transformers==5.24.1, torch CUDA wheel as installed).

## Offline prerequisites for full live mode

- Six Lock-B checkpoints under `experiments/r7_r9/local/...` with expected SHA256 (panel verifies).
- Local BERTurk base files for `local_files_only=True` (no download fallback).
- Canonical `FINAL_CONDITIONS_PRIVACY_SAFE.jsonl` + R12 aggregates.

## Frozen-only mode

Does **not** require weights; requires privacy-safe 186 + summary/R12 aggregates used by evidence store.
Does **not** claim portable execution without those evidence files.

## Permissions

Dataset OLTA-TR CC BY 4.0. Model weights / base cache distribution rights: **not granted by this staging**. Code license for repository redistribution: **UNRESOLVED publication blocker** (no LICENSE file in repo).

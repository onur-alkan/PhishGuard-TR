# Third-party notices

This file records attribution and license **status as documented locally**. It is **not** a legal opinion or publication approval.

## Dataset — OLTA-TR v1

- Title (docs): OLTA-TR: Open-access Labeled Turkish Anti-phishing Email Dataset
- Version DOI: `10.5281/zenodo.19472163`
- Concept DOI (docs): `10.5281/zenodo.19472162`
- License (project docs / NLM Dataset Catalog note): Creative Commons Attribution 4.0 International (CC BY 4.0)
- Zenodo landing page was **not** re-opened during R16; local MD5s for `legitimate.csv` / `phishing.csv` previously matched documented Zenodo metadata.
- Contributors listed in `docs/DATA_SOURCE.md` (Akdağ, Yaman, Özkan, Bor, Pervan Akman — roles as in Zenodo metadata copy).
- **Raw CSV files are not redistributed** in this candidate. Acquire from Zenodo; attribute CC BY 4.0; state modifications if any (this project uses URL-removed body field / splits / privacy-safe aggregates).

## Base model — BERTurk

- Identifier: `dbmdz/bert-base-turkish-cased`
- URL: https://huggingface.co/dbmdz/bert-base-turkish-cased
- License note from Hugging Face page (assistant check historically): **MIT** — confirm on the model card before redistribution of the base weights.
- **Training revision for this project’s checkpoints: UNVERIFIED / not pinned** in frozen training report.
- Base weights and fine-tuned `.pt` checkpoints are **not** included here.

## Python dependencies

See `requirements.txt` (versions frozen from the author’s local `.venv`, Python 3.14.4). Notable upstream projects include NumPy, SciPy, scikit-learn, PyTorch, Hugging Face Transformers/Tokenizers, pandas, matplotlib, etc. Each retains its own license. **pip install was not re-tested in R16.**

Torch CUDA wheel in the recorded environment used index `https://download.pytorch.org/whl/cu130` (`torch==2.14.1+cu130`). CPU-only feasibility for full live mode is not asserted here.

## Project code

No open-source license has been selected by the author for this repository candidate (`NOASSERTION`). Private instructor-only sharing does not grant public redistribution rights and does not waive third-party obligations.

## Screenshots / aggregates

UI screenshots and privacy-safe aggregate tables are project derivatives. They must not be treated as a license grant for the underlying emails or model weights.

# PhishGuard TR — Research Edition (R15)

Local stdlib HTTP research panel for frozen OLTA-TR experiment results and optional CPU-only live inference.

## Run

```powershell
# Frozen evidence only (no model load)
..\.venv\Scripts\python.exe -m research_panel.app --frozen-only --host 127.0.0.1 --port 8765

# Full live
..\Start-PhishGuard.ps1
```

Open `http://127.0.0.1:8765/`.

## Security (summary)

- Localhost only; exact Host/Origin (no path/query/fragment/userinfo on Origin)
- Missing Origin allowed for CLI/curl; **no CORS**
- Duplicate Host/Origin/Content-Length rejected; socket body timeouts
- No raw email echo/persistence; CSP without `unsafe-eval`

## Schemas

- **Canonical** `FINAL_CONDITIONS_PRIVACY_SAFE.jsonl` fingerprint `554b3402…` (unchanged)
- **Public derived** allowlist export excludes input fingerprints / artifact SHA linkage; separate fingerprint

## Tests

```powershell
..\.venv\Scripts\python.exe research_panel\tests\test_panel.py
```

## Approvals

Human / publication review **PENDING**. PR-AUC **N/A**. Live labels are research estimates, not security guarantees.

# Security & Privacy

- Loopback only; exact Host/Origin; missing Origin OK for CLI; no CORS.
- Origin rejects path/query/fragment/userinfo; invalid port → reject (no raise).
- Duplicate Host/Origin/Content-Length rejected; socket timeouts on body read; Connection: close.
- No raw email echo/persistence; public derived export excludes input fingerprints and artifact SHA linkage fields.
- Human/publication review: **PENDING**. AI review ≠ human approval.

# Architecture — PhishGuard TR Research Edition

Local stdlib `ThreadingHTTPServer` serves a Turkish research UI and JSON APIs.

- **Frozen mode (`--frozen-only`)**: evidence adapters only; `/api/infer` returns 503; models not loaded.
- **Live mode**: lazy CPU load of six Lock-B artifacts; one BERTurk checkpoint at a time; SHA256 verify before deserialize.
- Static assets allowlisted; CSP without `unsafe-eval`; localhost Host/Origin exact match.
- Scientific engine under `src/` is not mutated by the panel; adapters wrap frozen loaders.

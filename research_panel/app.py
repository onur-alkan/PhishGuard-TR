#!/usr/bin/env python3
"""PhishGuard TR — Research Edition local server (stdlib only).

Security policy (R15):
- Bind 127.0.0.1 only. Host header must be localhost or 127.0.0.1 with exact port.
- Origin: if present, must exactly match http://127.0.0.1:<port> or
  http://localhost:<port> with no path/query/fragment/userinfo.
  Missing Origin allowed for same-machine CLI/curl (documented). No CORS.
- Duplicate Host/Origin/Content-Length rejected via get_all.
- Socket-level request timeout interrupts blocking body reads.
- Static allowlist; strict JSON; no raw input echo/log.
- --frozen-only: evidence APIs only; live inference disabled (no model load).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
# Support both `python -m research_panel.app` and `python research_panel/app.py`
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_panel.config import (  # noqa: E402
    ALLOWED_MODELS,
    ALLOWED_PROTOCOLS,
    APP_NAME,
    APP_VERSION,
    HOST,
    MAX_BODY_BYTES,
    MAX_EMAIL_CHARS,
    PORT,
)
from research_panel.services.evidence_store import EvidenceStore  # noqa: E402
from research_panel.services.security import host_allowed, json_safe, origin_allowed  # noqa: E402

STATIC = ROOT / "static"
TEMPLATES = ROOT / "templates"

CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)

LOG = logging.getLogger("phishguard")
_LISTEN_PORT = PORT
_LISTEN_HOST = HOST
_FROZEN_ONLY = False
_REQUEST_TIMEOUT_S = 15.0
_BODY_READ_TIMEOUT_S = 10.0

# Exact static allowlist (relative POSIX-style paths under STATIC)
STATIC_ALLOW = {
    "css/app.css",
    "js/app.js",
    "js/api.js",
    "js/charts.js",
    "js/utils.js",
    "img/shield.svg",
}

API_ROUTES_GET = {
    "/api/health",
    "/api/meta",
    "/api/overview",
    "/api/results",
    "/api/results/export",
    "/api/conditions",  # alias → results
    "/api/robustness",
    "/api/heldout",
    "/api/explainability",
    "/api/tokenizer",
    "/api/normalization",
    "/api/errors",
    "/api/methodology",
    "/api/system",
    "/api/models/status",
}
API_ROUTES_POST = {"/api/infer", "/api/analyze"}  # analyze alias → infer


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stderr)],
    )


class PanelHandler(BaseHTTPRequestHandler):
    server_version = f"PhishGuardTR/{APP_VERSION}"
    evidence: EvidenceStore
    inference: Any
    frozen_only: bool = False
    protocol_version = "HTTP/1.1"
    timeout = _REQUEST_TIMEOUT_S  # applied to accept/request socket when supported

    def setup(self) -> None:
        super().setup()
        try:
            self.connection.settimeout(_REQUEST_TIMEOUT_S)
        except Exception:
            pass

    def log_message(self, fmt: str, *args: Any) -> None:
        # Path only — never log query string or body.
        try:
            path_only = urlparse(self.path).path
            LOG.info("%s %s %s", self.address_string(), self.command, path_only)
        except Exception:
            pass

    def _security_headers(self) -> None:
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("Permissions-Policy", "geolocation=(), microphone=(), camera=()")

    def _listen_port(self) -> int:
        try:
            return int(self.server.server_address[1])
        except Exception:
            return int(_LISTEN_PORT)

    def _listen_host(self) -> str:
        return _LISTEN_HOST

    def _single_header(self, name: str) -> str | None:
        """Return exactly one header value; reject duplicates via get_all."""
        get_all = getattr(self.headers, "get_all", None)
        if callable(get_all):
            vals = get_all(name)
            if not vals:
                return None
            if len(vals) > 1:
                raise ValueError(f"duplicate_{name.lower().replace('-', '_')}")
            return vals[0]
        # Fallback: comma-joined form
        raw = self.headers.get(name)
        if raw is None:
            return None
        if "," in raw and name.lower() in ("host", "origin", "content-length"):
            raise ValueError(f"duplicate_{name.lower().replace('-', '_')}")
        return raw

    def _check_host_origin(self, *, allow_missing_origin: bool) -> bool:
        port = self._listen_port()
        try:
            host = self._single_header("Host")
            origin = self._single_header("Origin")
        except ValueError as e:
            code = str(e)
            if "host" in code:
                self._error(400, "duplicate_host", "Yinelenen Host başlığı.")
            elif "origin" in code:
                self._error(400, "duplicate_origin", "Yinelenen Origin başlığı.")
            else:
                self._error(400, "bad_headers", "Geçersiz başlık.")
            return False
        if not host_allowed(host, listen_host=self._listen_host(), listen_port=port):
            self._error(400, "bad_host", "Geçersiz Host başlığı.")
            return False
        if not origin_allowed(
            origin,
            listen_host=self._listen_host(),
            listen_port=port,
            allow_missing_origin=allow_missing_origin,
        ):
            self._error(403, "bad_origin", "Origin reddedildi.")
            return False
        return True

    def _error(self, code: int, err: str, message: str) -> None:
        try:
            body = json_safe({"ok": False, "error": err, "message": message})
        except Exception:
            body = '{"ok":false,"error":"error","message":"Hata"}'
        raw = body.encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._security_headers()
            self.end_headers()
            self.wfile.write(raw)
        except Exception:
            pass
        try:
            self.close_connection = True
        except Exception:
            pass

    def _json(self, code: int, obj: Any) -> None:
        try:
            body = json_safe(obj)
        except (ValueError, TypeError):
            self._error(500, "serialize_error", "Yanıt serileştirilemedi.")
            return
        raw = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self._security_headers()
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def _bytes(self, code: int, data: bytes, content_type: str, filename: str | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self._security_headers()
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _drain_and_reject(self, code: int, err: str, message: str) -> None:
        """Read and discard body up to MAX_BODY_BYTES then error (safe close)."""
        try:
            self._read_body(force_drain=True)
        except Exception:
            pass
        self._error(code, err, message)

    def _read_body(self, force_drain: bool = False) -> bytes:
        te_raw = None
        try:
            te_raw = self._single_header("Transfer-Encoding")
        except ValueError as e:
            raise ValueError(str(e)) from e
        te = (te_raw or "").strip().lower()
        if te and te != "identity":
            raise ValueError("unsupported_transfer_encoding")
        try:
            cl_raw = self._single_header("Content-Length")
        except ValueError as e:
            raise ValueError(str(e)) from e
        if cl_raw is None:
            if force_drain:
                return b""
            raise ValueError("missing_content_length")
        if "," in cl_raw:
            raise ValueError("duplicate_content_length")
        try:
            length = int(cl_raw.strip())
        except ValueError as e:
            raise ValueError("bad_content_length") from e
        if length < 0 or length > MAX_BODY_BYTES:
            raise ValueError("body_too_large")
        # Socket timeout interrupts blocking reads (monotonic alone cannot).
        try:
            self.connection.settimeout(_BODY_READ_TIMEOUT_S)
        except Exception:
            pass
        deadline = time.monotonic() + _BODY_READ_TIMEOUT_S
        chunks: list[bytes] = []
        remaining = length
        while remaining > 0:
            if time.monotonic() > deadline:
                raise ValueError("body_read_timeout")
            n = min(8192, remaining)
            try:
                part = self.rfile.read(n)
            except (TimeoutError, socket.timeout) as e:
                raise ValueError("body_read_timeout") from e
            if not part:
                raise ValueError("incomplete_body")
            chunks.append(part)
            remaining -= len(part)
        return b"".join(chunks)

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_host_origin(allow_missing_origin=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._serve_index()
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/") :])
            return

        if path not in API_ROUTES_GET:
            self._error(404, "not_found", "Bilinmeyen uç nokta.")
            return

        try:
            if path == "/api/health":
                self._json(
                    200,
                    {
                        "ok": True,
                        "app": APP_NAME,
                        "version": APP_VERSION,
                        "frozen_only": bool(self.frozen_only or self.inference is None),
                    },
                )
            elif path == "/api/meta":
                self._json(200, self.evidence.meta())
            elif path == "/api/overview":
                self._json(200, self.evidence.overview())
            elif path in ("/api/results", "/api/conditions"):
                self._json(200, self.evidence.query_results(qs))
            elif path == "/api/results/export":
                self._export_csv(qs)
            elif path == "/api/robustness":
                from research_panel.services import evidence_store as evmod

                mid = (qs.get("model_id") or [None])[0]
                proto = (qs.get("protocol") or [None])[0]
                self._json(200, evmod.robustness_view(mid, proto))
            elif path == "/api/heldout":
                from research_panel.services import evidence_store as evmod

                self._json(200, evmod.heldout_view())
            elif path == "/api/explainability":
                self._json(200, self.evidence.explainability(qs))
            elif path == "/api/tokenizer":
                self._json(200, self.evidence.tokenizer_stats())
            elif path == "/api/normalization":
                self._json(200, self.evidence.normalization())
            elif path == "/api/errors":
                self._json(200, self.evidence.errors_view())
            elif path == "/api/methodology":
                self._json(200, self.evidence.methodology())
            elif path == "/api/system":
                if self.inference is None:
                    self._json(
                        200,
                        {
                            **self.evidence.system_status_frozen(),
                            "frozen_only": True,
                            "live_inference": False,
                        },
                    )
                else:
                    self._json(200, self.evidence.system_status(self.inference))
            elif path == "/api/models/status":
                if self.inference is None:
                    self._json(
                        200,
                        {
                            "frozen_only": True,
                            "live_inference": False,
                            "note": "Canlı çıkarım bu süreçte kapalı (--frozen-only).",
                        },
                    )
                else:
                    self._json(200, self.inference.status())
            else:
                self._error(404, "not_found", "Bilinmeyen uç nokta.")
        except Exception:
            LOG.exception("handler_error path=%s", path)
            self._error(500, "internal_error", "İç sunucu hatası.")

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_host_origin(allow_missing_origin=True):
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path not in API_ROUTES_POST:
            self._drain_and_reject(404, "not_found", "Bilinmeyen uç nokta.")
            return
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._drain_and_reject(415, "unsupported_media_type", "Yalnızca application/json.")
            return
        try:
            raw = self._read_body()
        except ValueError as e:
            code = {
                "body_too_large": 413,
                "body_read_timeout": 408,
                "unsupported_transfer_encoding": 400,
                "duplicate_content_length": 400,
                "bad_content_length": 400,
                "missing_content_length": 411,
                "incomplete_body": 400,
            }.get(str(e), 400)
            self._error(code, str(e), "İstek gövdesi reddedildi.")
            return
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            self._error(400, "invalid_utf8", "Gövde geçerli UTF-8 değil.")
            return
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            self._error(400, "invalid_json", "JSON ayrıştırılamadı.")
            return
        if not isinstance(data, dict):
            self._error(400, "invalid_json", "JSON nesnesi bekleniyor.")
            return
        if path in ("/api/infer", "/api/analyze"):
            if self.frozen_only or self.inference is None:
                self._error(
                    503,
                    "frozen_only",
                    "Canlı çıkarım bu süreçte kapalı (frozen-results-only).",
                )
                return
            self._infer(data)
            return
        self._error(404, "not_found", "Bilinmeyen uç nokta.")

    def do_OPTIONS(self) -> None:  # noqa: N802
        # No CORS — reject preflight explicitly.
        if not self._check_host_origin(allow_missing_origin=True):
            return
        self._error(405, "method_not_allowed", "OPTIONS desteklenmiyor.")

    def do_PUT(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._method_not_allowed()

    def _method_not_allowed(self) -> None:
        if not self._check_host_origin(allow_missing_origin=True):
            return
        try:
            self._read_body(force_drain=True)
        except Exception:
            pass
        self._error(405, "method_not_allowed", "Yöntem desteklenmiyor.")

    def _serve_index(self) -> None:
        path = (TEMPLATES / "index.html").resolve()
        if not str(path).startswith(str(TEMPLATES.resolve())) or not path.is_file():
            self._error(404, "not_found", "Sayfa yok.")
            return
        data = path.read_bytes()
        self._bytes(200, data, "text/html; charset=utf-8")

    def _serve_static(self, rel: str) -> None:
        rel = rel.replace("\\", "/").lstrip("/")
        if rel not in STATIC_ALLOW:
            self._error(404, "not_found", "Statik dosya yok.")
            return
        candidate = (STATIC / Path(rel)).resolve()
        root = STATIC.resolve()
        if not str(candidate).startswith(str(root)) or not candidate.is_file():
            self._error(404, "not_found", "Statik dosya yok.")
            return
        if candidate.is_symlink():
            self._error(403, "symlink_denied", "Sembolik bağ reddedildi.")
            return
        data = candidate.read_bytes()
        ctype = "application/octet-stream"
        if rel.endswith(".css"):
            ctype = "text/css; charset=utf-8"
        elif rel.endswith(".js"):
            ctype = "application/javascript; charset=utf-8"
        elif rel.endswith(".svg"):
            ctype = "image/svg+xml"
        self._bytes(200, data, ctype)

    def _export_csv(self, qs: dict) -> None:
        rows = self.evidence.export_rows(qs)
        buf = io.StringIO()
        if not rows:
            buf.write("condition_id\n")
        else:
            fields = list(rows[0].keys())
            w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            for r in rows:
                safe = {}
                for k, v in r.items():
                    if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r"):
                        safe[k] = "'" + v
                    else:
                        safe[k] = v
                w.writerow(safe)
        data = buf.getvalue().encode("utf-8")
        self._bytes(200, data, "text/csv; charset=utf-8", filename="phishguard_tr_results.csv")

    def _infer(self, data: dict) -> None:
        # Accept email or text (UI may send either); never echo either back.
        email = data.get("email", data.get("text"))
        model_id = data.get("model_id")
        protocol = data.get("protocol")
        if "apply_normalization" in data:
            apply_norm = data.get("apply_normalization")
        else:
            apply_norm = data.get("apply_selected_normalization")

        if not isinstance(email, str):
            self._error(400, "invalid_email_type", "email alanının JSON string olması gerekir.")
            return
        if len(email) > MAX_EMAIL_CHARS:
            self._error(400, "email_too_long", "Metin karakter sınırı aşıldı.")
            return
        if "\x00" in email:
            self._error(400, "invalid_email", "Geçersiz kontrol karakteri.")
            return
        if not email.strip():
            self._error(400, "empty_text", "Metin boş olamaz.")
            return
        if not isinstance(model_id, str) or model_id not in ALLOWED_MODELS:
            self._error(400, "invalid_model", "Geçersiz model_id.")
            return
        if not isinstance(protocol, str) or protocol not in ALLOWED_PROTOCOLS:
            self._error(400, "invalid_protocol", "Geçersiz protocol.")
            return
        if not isinstance(apply_norm, bool):
            self._error(400, "invalid_normalization_type", "apply_normalization JSON boolean olmalı.")
            return

        from research_panel.services.inference_service import InferenceError

        try:
            result = self.inference.analyze(
                text=email,
                model_id=model_id,
                protocol=protocol,
                apply_selected_normalization=apply_norm,
            )
        except InferenceError as e:
            if e.code == "inference_busy":
                self._error(503, "busy", "Başka bir çıkarım sürüyor; sonra tekrar deneyin.")
                return
            if e.code.startswith("artifact_"):
                self._error(503, "artifact_unavailable", "Model hazır değil (yerel doğrulama başarısız).")
                return
            if e.code in (
                "invalid_model_id",
                "invalid_protocol",
                "invalid_text",
                "text_too_long",
                "empty_text",
            ):
                self._error(400, e.code, "İstek reddedildi.")
                return
            self._error(500, "infer_failed", "Çıkarım başarısız.")
            return
        except Exception:
            LOG.exception("infer_error")
            self._error(500, "infer_failed", "Çıkarım başarısız.")
            return

        # Never echo raw email
        self._json(200, result)


def make_handler(
    evidence: EvidenceStore,
    inference: Any,
    *,
    frozen_only: bool = False,
):
    class BoundHandler(PanelHandler):
        pass

    BoundHandler.evidence = evidence
    BoundHandler.inference = inference
    BoundHandler.frozen_only = frozen_only
    return BoundHandler


def default_handler_class(*, frozen_only: bool = False):
    """Build Handler with loaded evidence (and inference unless frozen-only)."""
    evidence = EvidenceStore(project_root=PROJECT, frozen_only=frozen_only)
    evidence.load()
    inference = None
    if not frozen_only:
        # Lazy import: torch/sklearn/src only for full live mode
        from research_panel.services.inference_service import InferenceService

        inference = InferenceService(project_root=PROJECT)
    return make_handler(evidence, inference, frozen_only=frozen_only)


_HANDLER_CACHE: Any = None


def get_handler(*, frozen_only: bool = False):
    """Cached handler for tests; does not import inference until live mode requested."""
    global _HANDLER_CACHE
    if _HANDLER_CACHE is None or getattr(_HANDLER_CACHE, "frozen_only", None) != frozen_only:
        _HANDLER_CACHE = default_handler_class(frozen_only=frozen_only)
    return _HANDLER_CACHE


def __getattr__(name: str):
    # `from research_panel.app import Handler` → live handler (project tests).
    if name == "Handler":
        return get_handler(frozen_only=False)
    raise AttributeError(name)


def run_server(host: str = HOST, port: int = PORT, *, frozen_only: bool = False) -> None:
    global _LISTEN_HOST, _LISTEN_PORT, _FROZEN_ONLY
    _LISTEN_HOST = host
    _LISTEN_PORT = port
    _FROZEN_ONLY = frozen_only
    _setup_logging()

    BoundHandler = default_handler_class(frozen_only=frozen_only)

    httpd = ThreadingHTTPServer((host, port), BoundHandler)
    _LISTEN_PORT = httpd.server_address[1]
    LOG.info(
        "%s listening on http://%s:%s (frozen_only=%s; Origin exact; no CORS; missing Origin OK for CLI)",
        APP_NAME,
        host,
        _LISTEN_PORT,
        frozen_only,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        LOG.info("shutdown")
    finally:
        httpd.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description=APP_NAME)
    p.add_argument("--host", default=HOST)
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument(
        "--frozen-only",
        action="store_true",
        help="Serve frozen evidence APIs only; do not load models / disable /api/infer",
    )
    args = p.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        print("Host must be 127.0.0.1 or localhost", file=sys.stderr)
        sys.exit(2)
    run_server(args.host, args.port, frozen_only=args.frozen_only)


if __name__ == "__main__":
    main()

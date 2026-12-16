"""Request security helpers for PhishGuard TR (localhost-only).

Loopback policy
---------------
- Allowed Host names: ``127.0.0.1``, ``localhost`` (exact listen port required).
- Allowed Origin (when present): ``http://127.0.0.1:<port>`` or
  ``http://localhost:<port>`` only — no path, query, fragment, userinfo, or params.
- Missing Origin: allowed for same-machine CLI/curl (documented); browser
  cross-site POSTs always send Origin and are rejected if mismatched.
- No permissive CORS. Non-loopback binds are not supported.
"""

from __future__ import annotations

from urllib.parse import urlparse


def parse_origin(origin: str | None) -> tuple[str, str, int] | None:
    """Return (scheme, hostname, port) or None if malformed.

    Never raises on bad port/URL forms — returns None.
    """
    if not origin or not isinstance(origin, str):
        return None
    raw = origin.strip()
    if not raw or any(ch.isspace() for ch in raw):
        return None
    try:
        u = urlparse(raw)
    except Exception:
        return None
    if u.scheme not in ("http", "https"):
        return None
    if not u.hostname:
        return None
    # Browser Origin is scheme://host[:port] with no path/query/fragment/userinfo.
    # Reject trailing slash and any ? or # delimiter (including empty query/fragment).
    if raw.endswith("/") or "?" in raw or "#" in raw:
        return None
    if u.path not in ("",):
        # path "/" already rejected via endswith; any other path is invalid
        return None
    if u.params or u.query or u.fragment:
        return None
    if u.username is not None or u.password is not None:
        return None
    netloc = u.netloc or ""
    if "@" in netloc:
        return None
    try:
        port = u.port
    except ValueError:
        return None
    if port is None:
        port = 443 if u.scheme == "https" else 80
    try:
        port_i = int(port)
    except (TypeError, ValueError):
        return None
    if not (1 <= port_i <= 65535):
        return None
    host = u.hostname.lower()
    return u.scheme, host, port_i


def parse_host_header(host_header: str | None, *, default_port: int) -> tuple[str, int] | None:
    if not host_header or not isinstance(host_header, str):
        return None
    h = host_header.strip()
    if not h or "/" in h or " " in h or "\\" in h or "@" in h or "?" in h or "#" in h:
        return None
    if h.startswith("["):
        return None
    if ":" in h:
        name, _, port_s = h.rpartition(":")
        try:
            port = int(port_s)
        except ValueError:
            return None
        if not name or not (1 <= port <= 65535):
            return None
        return name.lower(), port
    return h.lower(), int(default_port)


def origin_allowed(
    origin: str | None,
    *,
    listen_host: str,
    listen_port: int,
    allow_missing_origin: bool = True,
) -> bool:
    """Exact origin match to listening host/port (see module docstring)."""
    if origin is None or origin == "":
        return bool(allow_missing_origin)
    parsed = parse_origin(origin)
    if parsed is None:
        return False
    scheme, host, port = parsed
    if scheme != "http":
        return False
    listen = listen_host.lower()
    allowed_hosts = {"127.0.0.1", "localhost"}
    if listen not in ("127.0.0.1", "localhost", "0.0.0.0"):
        return False
    if host not in allowed_hosts:
        return False
    return int(port) == int(listen_port)


def host_allowed(
    host_header: str | None,
    *,
    listen_host: str,
    listen_port: int,
) -> bool:
    parsed = parse_host_header(host_header, default_port=listen_port)
    if parsed is None:
        return False
    name, port = parsed
    if port != int(listen_port):
        return False
    if name not in {"127.0.0.1", "localhost"}:
        return False
    return True


def json_safe(obj):
    """Serialize with strict finite numbers only (reject NaN/Infinity)."""
    import json
    import math

    def _clean(o):
        if isinstance(o, float):
            if not math.isfinite(o):
                raise ValueError("nonfinite_float")
            return o
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (str, int, bool)) or o is None:
            return o
        raise TypeError(f"unsafe_json_type:{type(o).__name__}")

    return json.dumps(_clean(obj), ensure_ascii=False, allow_nan=False, separators=(",", ":"))

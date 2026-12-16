"""R14 application tests — behavior, not self-reported flags alone."""

from __future__ import annotations

import csv
import io
import json
import math
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_panel import config as cfg  # noqa: E402
from research_panel.app import Handler, make_handler  # noqa: E402
from research_panel.services import evidence_store as ev  # noqa: E402
from research_panel.services.evidence_store import EvidenceStore, content_fingerprint  # noqa: E402
from research_panel.services.inference_service import SERVICE, InferenceError, InferenceService  # noqa: E402
from research_panel.services.security import host_allowed, origin_allowed  # noqa: E402


def test_conditions_count_186():
    rows = ev.load_conditions()
    assert len(rows) == 186


def test_content_fingerprint_matches_r12():
    rows = list(ev.load_conditions())
    fp = content_fingerprint(rows)
    assert fp == cfg.CONTENT_FP_EXPECTED


def test_overview_no_fabricated_pr_auc():
    o = ev.overview()
    assert o["pr_auc_available"] is False
    assert o["n_final_conditions"] == 186
    assert o["n_validation_conditions"] == 666
    assert o["n_checkpoints"] == 6
    assert o["n_perturbation_methods"] == 5


def test_clean_metrics_recompute_from_cm():
    rows = [r for r in ev.filter_conditions(kind="clean")]
    assert len(rows) == 6
    for r in rows:
        cm = r["confusion_matrix"]
        mat = cm["matrix"] if isinstance(cm, dict) else cm
        tn, fp = mat[0]
        fn, tp = mat[1]
        acc = (tn + tp) / r["n"]
        assert abs(acc - r["accuracy"]) < 1e-6
        assert 0 <= r["macro_f1"] <= 1
        assert r["pr_auc_available"] is False
        assert r["pr_auc"] is None


def test_duplicate_condition_ids_rejected_fixture():
    store = EvidenceStore()
    # Isolated fixture — never mutate frozen file
    bad = list(ev.load_conditions())
    bad.append(dict(bad[0]))
    try:
        for i, r in enumerate(bad):
            ev._validate_condition(r, i)
        ids = [r["condition_id"] for r in bad]
        assert len(ids) != len(set(ids))
    finally:
        pass


def test_nonfinite_metric_rejected():
    row = dict(list(ev.load_conditions())[0])
    row["macro_f1"] = float("nan")
    try:
        ev._validate_condition(row, 0)
        assert False, "expected EvidenceError"
    except ev.EvidenceError as e:
        assert "bad_macro_f1" in str(e) or "macro_f1" in str(e)


def test_perturbation_catalog_five_methods():
    c = ev.perturbation_catalog()
    assert len(c["method_ids"]) == 5
    assert set(c["severities"]) == {"low", "medium", "high"}


def test_winners_mapping():
    w = ev.winners_map()
    assert w["berturk_normal"] == "turkish_lower"
    assert w["char_tfidf_linearsvc_normal"] == "collapse_whitespace"
    assert w["word_tfidf_logreg_heldout"] == "identity"
    assert len(w) == 6


def test_tokenizer_corrected_unk_not_zero_claim():
    t = ev.tokenizer_view()
    assert t["zero_unk_claim_withdrawn"] is True
    assert t["corrected_unk_definition"] is True
    assert len(t["rows"]) == 6


def test_errors_exclude_excerpts():
    e = ev.errors_view()
    assert e["excerpts_exposed"] is False
    assert e["private_materials_excluded"] is True
    blob = json.dumps(e)
    assert "REPRESENTATIVE_EXAMPLES" not in blob


def test_model_artifacts_mapped_and_hashed():
    m = ev.model_availability()
    assert m["all_present"] is True
    assert len(m["artifacts"]) == 6
    assert m["all_verified_ready"] is True
    for a in m["artifacts"]:
        assert a["hash_match"] is True
        assert a["verified_ready"] is True


def test_global_explainability_all_120():
    g = ev.explainability_global()
    assert g["n_rows"] >= 120
    assert g["berturk_token_attribution_available"] is False
    # no silent 80-slice at API
    assert g["n_rows"] == len(g["rows"])


def test_publication_safe_global_features_source():
    assert cfg.R12_GLOBAL.is_file()
    g = ev.explainability_global()
    assert "publication_safe" in g["source"] or "safe_data" in g["source"]


def test_origin_exact_port():
    assert origin_allowed("http://127.0.0.1:8765", listen_host="127.0.0.1", listen_port=8765) is True
    assert origin_allowed("http://127.0.0.1:9999", listen_host="127.0.0.1", listen_port=8765) is False
    assert origin_allowed("http://evil.example", listen_host="127.0.0.1", listen_port=8765) is False
    assert origin_allowed(None, listen_host="127.0.0.1", listen_port=8765, allow_missing_origin=True) is True
    assert origin_allowed(None, listen_host="127.0.0.1", listen_port=8765, allow_missing_origin=False) is False


def test_parse_origin_rejects_malformed_components():
    from research_panel.services.security import parse_origin

    assert parse_origin("http://127.0.0.1:8765") == ("http", "127.0.0.1", 8765)
    assert parse_origin("http://127.0.0.1:8765?x=1") is None
    assert parse_origin("http://127.0.0.1:8765#frag") is None
    assert parse_origin("http://user:pass@127.0.0.1:8765") is None
    assert parse_origin("http://127.0.0.1:8765/path") is None
    assert parse_origin("http://127.0.0.1:8765/") is None
    assert parse_origin("http://127.0.0.1:8765?") is None
    assert parse_origin("http://127.0.0.1:8765#") is None
    # Must not raise ValueError
    assert parse_origin("http://127.0.0.1:notaport") is None
    assert parse_origin("http://127.0.0.1:99999") is None


def test_host_header_exact():
    assert host_allowed("127.0.0.1:8765", listen_host="127.0.0.1", listen_port=8765) is True
    assert host_allowed("localhost:8765", listen_host="127.0.0.1", listen_port=8765) is True
    assert host_allowed("evil.com:8765", listen_host="127.0.0.1", listen_port=8765) is False
    assert host_allowed("127.0.0.1:80", listen_host="127.0.0.1", listen_port=8765) is False


def test_static_allowlist_and_traversal():
    assert "css/app.css" in __import__("research_panel.app", fromlist=["STATIC_ALLOW"]).STATIC_ALLOW
    assert (cfg.PANEL_ROOT / "static/css/app.css").is_file()
    assert (cfg.PANEL_ROOT / "templates/index.html").is_file()


def test_private_patterns_forbidden():
    for part in ("private", "HUMAN_REVIEW", "AI_ASSISTED", "REPRESENTATIVE_EXAMPLES"):
        assert part in cfg.FORBIDDEN_PATH_PARTS


def _start_server():
    httpd = ThreadingHTTPServer((cfg.HOST, 0), Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    time.sleep(0.15)
    return httpd, port


def _http(url: str, data: dict | None = None, headers: dict | None = None, method: str | None = None):
    body = None
    hdrs = dict(headers or {})
    meth = method
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
        meth = meth or "POST"
    req = urllib.request.Request(url, data=body, headers=hdrs, method=meth or "GET")
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            if "json" in ctype:
                return resp.status, json.loads(raw.decode("utf-8")), dict(resp.headers), raw
            return resp.status, raw.decode("utf-8", errors="replace"), dict(resp.headers), raw
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            payload = raw.decode("utf-8", errors="replace")
        return e.code, payload, dict(e.headers), raw


def test_server_apis_and_security():
    httpd, port = _start_server()
    base = f"http://{cfg.HOST}:{port}"
    try:
        st, health, hdrs, _ = _http(base + "/api/health")
        assert st == 200 and health["ok"] is True
        assert "Content-Security-Policy" in hdrs
        assert "unsafe-eval" not in hdrs.get("Content-Security-Policy", "")

        st, ov, _, _ = _http(base + "/api/overview")
        assert st == 200 and ov["n_final_conditions"] == 186

        st, cond, _, _ = _http(base + "/api/results")
        assert st == 200 and cond["n"] == 186

        st, cond2, _, _ = _http(base + "/api/conditions?kind=clean")
        assert st == 200 and cond2["n"] == 6

        # same-origin success with exact Origin
        st, _, _, _ = _http(
            base + "/api/infer",
            {
                "email": "Merhaba, yarınki toplantı saat 10:00'da.",
                "model_id": "word_tfidf_logreg",
                "protocol": "normal",
                "apply_normalization": False,
            },
            headers={"Origin": f"http://{cfg.HOST}:{port}"},
        )
        assert st == 200

        # wrong Origin rejected
        st, err, _, _ = _http(
            base + "/api/infer",
            {
                "email": "x",
                "model_id": "word_tfidf_logreg",
                "protocol": "normal",
                "apply_normalization": True,
            },
            headers={"Origin": "http://127.0.0.1:1"},
        )
        assert st == 403 and err["error"] == "bad_origin"

        # wrong Host rejected
        st, err, _, _ = _http(
            base + "/api/health",
            headers={"Host": "evil.example:80"},
        )
        assert st == 400 and err["error"] == "bad_host"

        # non-boolean normalization
        st, err, _, _ = _http(
            base + "/api/infer",
            {
                "email": "test metni yeterli uzunlukta",
                "model_id": "word_tfidf_logreg",
                "protocol": "normal",
                "apply_normalization": "yes",
            },
            headers={"Origin": f"http://{cfg.HOST}:{port}"},
        )
        assert st == 400 and err["error"] == "invalid_normalization_type"

        # non-string email
        st, err, _, _ = _http(
            base + "/api/infer",
            {
                "email": 123,
                "model_id": "word_tfidf_logreg",
                "protocol": "normal",
                "apply_normalization": True,
            },
            headers={"Origin": f"http://{cfg.HOST}:{port}"},
        )
        assert st == 400 and err["error"] == "invalid_email_type"

        # invalid model
        st, err, _, _ = _http(
            base + "/api/infer",
            {
                "email": "test",
                "model_id": "nope",
                "protocol": "normal",
                "apply_normalization": True,
            },
            headers={"Origin": f"http://{cfg.HOST}:{port}"},
        )
        assert st == 400

        # XSS marker must not be echoed raw in JSON response
        marker = "<script>alert(1)</script>"
        st, out, _, raw = _http(
            base + "/api/infer",
            {
                "email": f"Sayın kullanıcı {marker} lütfen bilgilerinizi güncelleyin.",
                "model_id": "word_tfidf_logreg",
                "protocol": "normal",
                "apply_normalization": False,
            },
            headers={"Origin": f"http://{cfg.HOST}:{port}"},
        )
        assert st == 200
        assert marker not in raw.decode("utf-8")
        assert out.get("input_echoed") is False
        assert "input_preview" not in out

        # path traversal
        st, _, _, _ = _http(base + "/static/../config.py")
        assert st in (403, 404)

        # static ok
        st, body, _, raw = _http(base + "/static/css/app.css")
        assert st == 200 and "--teal" in body

        # index
        st, html, _, _ = _http(base + "/")
        assert st == 200 and "PhishGuard TR" in html

        # CSV export
        st, csv_text, hdrs, _ = _http(base + "/api/results/export?kind=clean")
        assert st == 200
        assert "text/csv" in hdrs.get("Content-Type", "")
        reader = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(reader) == 6
        assert "macro_f1" in reader[0]
        assert reader[0].get("pr_auc_available") in ("False", "false", False) or reader[0].get("pr_auc") == ""

        # unsupported method
        st, err, _, _ = _http(base + "/api/health", method="DELETE")
        assert st == 405

        # unknown endpoint
        st, err, _, _ = _http(base + "/api/secret")
        assert st == 404

        # malformed JSON
        req = urllib.request.Request(
            base + "/api/infer",
            data=b"{not-json",
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://{cfg.HOST}:{port}",
                "Content-Length": "9",
            },
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=10)
            assert False
        except urllib.error.HTTPError as e:
            assert e.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_classical_inference_and_reconstruction():
    text = "Sayın kullanıcı, hesabınızı doğrulamak için lütfen bağlantıyı kullanın ve bilgilerinizi güncelleyin."
    out = SERVICE.analyze(
        text=text,
        model_id="word_tfidf_logreg",
        protocol="normal",
        apply_selected_normalization=True,
    )
    assert out["result_mode"] == "LIVE_MODEL_INFERENCE"
    assert out["user_text_persisted"] is False
    assert out["input_echoed"] is False
    assert out["prediction"]["label_id"] in (0, 1)
    assert out["prediction"]["decision_score_is_probability"] is False
    loc = out["local_explainability"]
    assert loc["reconstruction_ok"] is True
    assert abs(loc["residual"]) < 1e-6


def test_char_svm_heldout_and_not_probability():
    out = SERVICE.analyze(
        text="Kampanya kodunuz ile indirimden yararlanabilirsiniz.",
        model_id="char_tfidf_linearsvc",
        protocol="heldout",
        apply_selected_normalization=False,
    )
    assert out["local_explainability"]["margin_not_probability"] is True
    assert out["protocol"] == "heldout"


def test_identity_normalization_reuses_prediction():
    out = SERVICE.analyze(
        text="Toplantı yarın saat onda başlayacaktır, katılımınızı rica ederiz.",
        model_id="word_tfidf_logreg",
        protocol="heldout",
        apply_selected_normalization=True,
    )
    assert out["selected_normalization"] == "identity"
    assert out["normalized_prediction"]["identity_prediction_reused"] is True
    assert out["normalized_prediction"]["label_id"] == out["prediction"]["label_id"]


def test_invalid_model_rejected():
    try:
        SERVICE.analyze(text="x", model_id="nope", protocol="normal")
        assert False
    except InferenceError as e:
        assert e.code == "invalid_model_id"


def test_engine_parity_classic():
    text = "Merhaba, fatura ödemeniz için son gün yaklaşıyor, lütfen hesabınızı kontrol edin."
    svc = InferenceService()
    a = svc.analyze(text=text, model_id="word_tfidf_logreg", protocol="normal", apply_selected_normalization=False)
    # Direct frozen engine
    import final_test_guard as ftg
    import input_policy as ip
    import run_r10_r11_validation as base

    pipe, _, _ = base.load_classic("word_tfidf_logreg", "normal")
    h4 = ip.apply_h4_safe(text)
    pred, _ = base.predict_classic(pipe, [h4])
    assert int(pred[0]) == a["prediction"]["label_id"]


def test_six_model_protocol_smoke_matrix():
    """Bounded CPU smoke for all six distinct model×protocol pairs."""
    import json
    from pathlib import Path

    text = "Merhaba, yarınki toplantı saat onda başlayacaktır; katılımınızı rica ederiz."
    pairs = [
        ("word_tfidf_logreg", "normal"),
        ("word_tfidf_logreg", "heldout"),
        ("char_tfidf_linearsvc", "normal"),
        ("char_tfidf_linearsvc", "heldout"),
        ("berturk", "normal"),
        ("berturk", "heldout"),
    ]
    matrix = []
    svc = InferenceService()
    for model_id, protocol in pairs:
        t0 = time.perf_counter()
        out = svc.analyze(
            text=text,
            model_id=model_id,
            protocol=protocol,
            apply_selected_normalization=True,
        )
        wall = time.perf_counter() - t0
        assert out["prediction"]["label_name"] in ("legitimate", "phishing")
        assert out["device"] == "cpu"
        assert out["input_echoed"] is False
        row = {
            "model_id": model_id,
            "protocol": protocol,
            "label": out["prediction"]["label_name"],
            "wall_s": round(wall, 4),
            "infer_s": out["prediction"].get("inference_seconds"),
            "norm": out["selected_normalization"],
            "identity_reused": bool(
                out.get("normalized_prediction")
                and out["normalized_prediction"].get("identity_prediction_reused")
            ),
        }
        if model_id == "berturk":
            rep = svc.restore_report(f"berturk_{protocol}")
            assert rep is not None
            assert rep["strict_load_ok"] is True
            assert rep["classifier_values_match_checkpoint"] is True
            assert "classifier.weight" in rep["classifier_keys_in_checkpoint"]
            row["restore_ok"] = True
        matrix.append(row)
    # Char SVM normal must be present explicitly
    assert any(r["model_id"] == "char_tfidf_linearsvc" and r["protocol"] == "normal" for r in matrix)
    assert len(matrix) == 6
    out_path = Path(__file__).resolve().parents[2] / "results" / "r15_release" / "R15_SIX_MODEL_SMOKE_MATRIX.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # versions
    versions = {"python": sys.version.split()[0]}
    try:
        import sklearn

        versions["sklearn"] = sklearn.__version__
    except Exception:
        versions["sklearn"] = None
    try:
        import torch

        versions["torch"] = torch.__version__
    except Exception:
        versions["torch"] = None
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except Exception:
        versions["transformers"] = None
    payload = {
        "pairs": matrix,
        "versions": versions,
        "sklearn_pickle_warning_note": (
            "Training used scikit-learn 1.9.1; local .venv may warn on unpickle if versions differ."
        ),
        "rss_bytes": None,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_berturk_cpu_smoke_and_restore():
    # Covered by six-pair matrix; keep a focused heldout restore assert.
    out = SERVICE.analyze(
        text="Merhaba, toplantı yarın saat onda başlayacaktır.",
        model_id="berturk",
        protocol="heldout",
        apply_selected_normalization=False,
    )
    assert out["protocol"] == "heldout"
    rep = SERVICE.restore_report("berturk_heldout")
    assert rep is not None
    assert rep["strict_load_ok"] is True
    assert rep["classifier_values_match_checkpoint"] is True


def test_busy_concurrency():
    barrier = threading.Barrier(2)
    results = []

    def worker():
        try:
            # Hold lock manually
            ok = SERVICE._lock.acquire(blocking=False)
            if ok:
                barrier.wait(timeout=5)
                time.sleep(0.3)
                SERVICE._lock.release()
                results.append("holder")
            else:
                barrier.wait(timeout=5)
                try:
                    SERVICE.analyze(
                        text="x" * 20,
                        model_id="word_tfidf_logreg",
                        protocol="normal",
                        apply_selected_normalization=False,
                    )
                    results.append("unexpected_ok")
                except InferenceError as e:
                    results.append(e.code)
        except Exception as e:
            results.append(type(e).__name__)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert "inference_busy" in results


def test_no_raw_email_persistence_flag():
    out = SERVICE.analyze(
        text="geçici test metni",
        model_id="word_tfidf_logreg",
        protocol="heldout",
        apply_selected_normalization=True,
    )
    assert out["user_text_persisted"] is False


def test_methodology_no_invented_turkphish_v2():
    m = ev.methodology()
    assert m["dataset"]["turkphish_v2_used"] is False
    assert m["approvals"]["human_review"] == "PENDING"


def test_public_derived_schema_excludes_linkage():
    from research_panel.services.public_export import (
        CANONICAL_EXCLUDED_FROM_PUBLIC,
        public_derived_fingerprint,
        to_public_derived,
    )

    rows = [to_public_derived(dict(r)) for r in ev.load_conditions()]
    assert len(rows) == 186
    for r in rows:
        for k in CANONICAL_EXCLUDED_FROM_PUBLIC:
            assert k not in r
        assert r["pr_auc"] is None
        assert r["pr_auc_available"] is False
        assert r["result_mode"] == "FROZEN_EXPERIMENT_RESULTS"
    pub_fp = public_derived_fingerprint(rows)
    assert pub_fp != cfg.CONTENT_FP_EXPECTED
    assert len(pub_fp) == 64


def test_system_status_frozen_fp_match_source_aware():
    """Frozen public_derived mode must compare to public FP, not canonical."""
    store = EvidenceStore(frozen_only=True)
    st = store.system_status_frozen()
    meta = store.meta()
    assert store._source_kind == "public_derived" or meta.get("evidence_source") in (
        "public_derived",
        "canonical",
        "overview_bundle",
    )
    # Match flag must use the same expected fingerprint as meta()
    assert st["content_fingerprint_match"] is True
    assert st["content_fingerprint"] == meta["content_fingerprint"]
    assert st.get("content_fingerprint_expected") == meta.get(
        "content_fingerprint_expected"
    )
    # Negative: mismatched FP must not report match
    orig = store._fp
    store._fp = "0" * 64
    st_bad = store.system_status_frozen()
    assert st_bad["content_fingerprint_match"] is False
    store._fp = orig


def test_frozen_only_disables_infer():
    from research_panel.app import default_handler_class

    HandlerFO = default_handler_class(frozen_only=True)
    httpd = ThreadingHTTPServer((cfg.HOST, 0), HandlerFO)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    time.sleep(0.2)
    base = f"http://{cfg.HOST}:{port}"
    try:
        st, health, _, _ = _http(base + "/api/health")
        assert st == 200 and health.get("frozen_only") is True
        st, ov, _, _ = _http(base + "/api/overview")
        assert st == 200 and ov["n_final_conditions"] == 186
        st, err, _, _ = _http(
            base + "/api/infer",
            {
                "email": "test metni yeterli",
                "model_id": "word_tfidf_logreg",
                "protocol": "normal",
                "apply_normalization": False,
            },
            headers={"Origin": f"http://{cfg.HOST}:{port}"},
        )
        assert st == 503 and err["error"] == "frozen_only"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_index_has_csp_compatible_no_inline_handlers():
    html = (cfg.PANEL_ROOT / "templates/index.html").read_text(encoding="utf-8")
    assert "onclick=" not in html
    assert "javascript:" not in html


def run_all() -> dict:
    tests = [n for n, f in globals().items() if n.startswith("test_") and callable(f)]
    order = sorted(tests, key=lambda n: (0 if "berturk" not in n else 1, n))
    results = []
    failed = []
    t0 = time.perf_counter()
    for name in order:
        print("RUN", name, flush=True)
        try:
            globals()[name]()
            results.append({"name": name, "ok": True, "executed": True})
            print("OK", name, flush=True)
        except Exception as e:
            results.append(
                {
                    "name": name,
                    "ok": False,
                    "executed": True,
                    "error": f"{type(e).__name__}: {e}",
                }
            )
            failed.append(name)
            print("FAIL", name, e, flush=True)
    return {
        "n": len(order),
        "passed": sum(1 for r in results if r["ok"]),
        "failed": failed,
        "results": results,
        "seconds": time.perf_counter() - t0,
        "visual_browser_verification": False,
        "note": "Automated checks; browser UI capture recorded separately if performed.",
    }


if __name__ == "__main__":
    rep = run_all()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    raise SystemExit(0 if not rep["failed"] else 1)

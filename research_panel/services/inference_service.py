"""LIVE_MODEL_INFERENCE adapter — lazy CPU loading around frozen artifacts.

R14: verify checkpoint SHA256 against frozen expected hashes BEFORE deserialize.
After BERTurk load_state_dict, verify classifier head keys/shapes present.
"""

from __future__ import annotations

import hashlib
import sys
import threading
import time
from pathlib import Path
from typing import Any

from research_panel import config as cfg

if str(cfg.SRC) not in sys.path:
    sys.path.insert(0, str(cfg.SRC))

import final_test_guard as ftg  # noqa: E402
import input_policy as ip  # noqa: E402
import r12_explainability_core as r12c  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402
import test_time_normalization as ttn  # noqa: E402
import torch  # noqa: E402


class InferenceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _rss_bytes() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss)
    except Exception:
        try:
            # Windows: ctypes GetProcessMemoryInfo optional — skip if unavailable
            return None
        except Exception:
            return None


class InferenceService:
    def __init__(self, project_root: Path | None = None) -> None:
        self.root = Path(project_root or cfg.PROJECT_ROOT)
        self._lock = threading.Lock()
        self._classic: dict[tuple[str, str], Any] = {}
        self._classic_sha: dict[tuple[str, str], str] = {}
        self._berturk: dict[str, Any] = {}  # protocol -> (model, tok, sha, restore_report)
        self._loaded_berturk_protocol: str | None = None
        self._stats: dict[str, Any] = {
            "n_calls": 0,
            "last_latency_s": None,
            "last_load_s": None,
            "last_infer_s": None,
            "last_rss_bytes": None,
        }
        self._restore_reports: dict[str, dict] = {}

    def winner(self, model_id: str, protocol: str) -> str:
        key = f"{model_id}_{protocol}"
        w = ftg.EXPECTED_NORMALIZATION_WINNERS.get(key)
        if not w:
            raise InferenceError("unknown_model_protocol", f"{model_id}|{protocol}")
        return w

    def _verify_checkpoint(self, key: str) -> tuple[Path, str]:
        meta = ftg.LOCK_B_ARTIFACT_PATHS[key]
        path = self.root / meta["checkpoint"]
        if not path.is_file():
            raise InferenceError("artifact_missing", "artifact_missing")
        expected = cfg.EXPECTED_CHECKPOINT_SHA256.get(key)
        if not expected:
            raise InferenceError("artifact_untrusted", "artifact_no_expected_hash")
        # Hash BEFORE unsafe deserialization
        actual = _sha256_file(path)
        if actual.lower() != expected.lower():
            raise InferenceError("artifact_hash_mismatch", "artifact_hash_mismatch")
        return path, actual

    def _ensure_classic(self, model_id: str, protocol: str):
        key = (model_id, protocol)
        if key in self._classic:
            return self._classic[key]
        lock_key = f"{model_id}_{protocol}"
        t0 = time.perf_counter()
        _path, sha = self._verify_checkpoint(lock_key)
        pipe, _p, loaded_sha = base.load_classic(model_id, protocol)
        if loaded_sha.lower() != sha.lower():
            raise InferenceError("artifact_hash_mismatch", "artifact_hash_mismatch")
        self._classic[key] = pipe
        self._classic_sha[key] = sha
        self._stats["last_load_s"] = time.perf_counter() - t0
        self._restore_reports[lock_key] = {
            "family": "classic",
            "sha256": sha,
            "verified_before_deserialize": True,
            "hash_match": True,
        }
        return pipe

    def _unload_berturk(self) -> None:
        for protocol, bundle in list(self._berturk.items()):
            model = bundle[0]
            try:
                del model
            except Exception:
                pass
            self._berturk.pop(protocol, None)
        self._loaded_berturk_protocol = None
        import gc

        gc.collect()

    def _ensure_berturk(self, protocol: str):
        if self._loaded_berturk_protocol == protocol and protocol in self._berturk:
            return self._berturk[protocol]
        if self._loaded_berturk_protocol is not None and self._loaded_berturk_protocol != protocol:
            self._unload_berturk()
        lock_key = f"berturk_{protocol}"
        t0 = time.perf_counter()
        path, sha = self._verify_checkpoint(lock_key)
        device = torch.device("cpu")

        # Explicit restore path with head coverage check (fail closed).
        import r9_berturk as r9  # frozen local checkpoint id (same as load_berturk)
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        obj = torch.load(path, map_location="cpu", weights_only=True)
        state = obj["model_state"]
        del obj
        # from_pretrained base may report MISSING classifier.* until state_dict restore
        model = AutoModelForSequenceClassification.from_pretrained(
            r9.CHECKPOINT, num_labels=2, local_files_only=True
        )
        ckpt_keys = set(state.keys())
        head_keys = [k for k in ckpt_keys if k.startswith("classifier.")]
        if "classifier.weight" not in ckpt_keys or "classifier.bias" not in ckpt_keys:
            raise InferenceError("artifact_incomplete", "artifact_missing_classifier_head")
        ckpt_w = state["classifier.weight"].detach().cpu().clone()
        ckpt_b = state["classifier.bias"].detach().cpu().clone()
        incompatible = model.load_state_dict(state, strict=True)
        miss = list(getattr(incompatible, "missing_keys", []) or [])
        unexp = list(getattr(incompatible, "unexpected_keys", []) or [])
        if miss or unexp:
            raise InferenceError("artifact_state_dict", "artifact_state_dict_incomplete")
        del state
        with torch.no_grad():
            w = model.classifier.weight.detach().cpu()
            b = model.classifier.bias.detach().cpu()
            if tuple(w.shape) != (2, w.shape[1]) or tuple(b.shape) != (2,):
                raise InferenceError("artifact_shape", "artifact_classifier_shape")
            if not torch.equal(w, ckpt_w):
                raise InferenceError("artifact_value", "artifact_classifier_weight_mismatch")
            if not torch.equal(b, ckpt_b):
                raise InferenceError("artifact_value", "artifact_classifier_bias_mismatch")
            w_shape = list(w.shape)
            b_shape = list(b.shape)
        model.to(device)
        model.eval()
        tok = AutoTokenizer.from_pretrained(r9.CHECKPOINT, local_files_only=True)
        restore = {
            "family": "berturk",
            "protocol": protocol,
            "sha256": sha,
            "verified_before_deserialize": True,
            "hash_match": True,
            "base_from_pretrained_then_state_dict": True,
            "missing_classifier_before_restore_expected": True,
            "classifier_keys_in_checkpoint": sorted(head_keys),
            "strict_load_ok": True,
            "missing_keys_after_load": miss,
            "unexpected_keys_after_load": unexp,
            "classifier_shape": {"weight": w_shape, "bias": b_shape},
            "classifier_values_match_checkpoint": True,
            "note": (
                "MISSING classifier.weight/bias in from_pretrained base report is expected; "
                "fine-tuned head restored via strict load_state_dict from trusted checkpoint."
            ),
            "load_seconds": time.perf_counter() - t0,
        }
        self._restore_reports[lock_key] = restore
        self._berturk[protocol] = (model, tok, sha, restore)
        self._loaded_berturk_protocol = protocol
        self._stats["last_load_s"] = restore["load_seconds"]
        return self._berturk[protocol]

    def preprocess(self, text: str) -> str:
        return ip.apply_h4_safe(text)

    def infer(
        self,
        *,
        email: str,
        model_id: str,
        protocol: str,
        apply_normalization: bool = True,
    ) -> dict:
        try:
            return self.analyze(
                text=email,
                model_id=model_id,
                protocol=protocol,
                apply_selected_normalization=apply_normalization,
            )
        except InferenceError as e:
            if e.code == "inference_busy":
                raise RuntimeError("busy") from e
            if e.code.startswith("artifact_"):
                raise RuntimeError(e.code) from e
            if e.code in ("invalid_model_id", "invalid_protocol", "invalid_text", "text_too_long", "empty_text"):
                raise
            raise RuntimeError("infer_failed") from e

    def analyze(
        self,
        *,
        text: str,
        model_id: str,
        protocol: str,
        apply_selected_normalization: bool = True,
    ) -> dict:
        if model_id not in cfg.MODELS:
            raise InferenceError("invalid_model_id", model_id)
        if protocol not in cfg.PROTOCOLS:
            raise InferenceError("invalid_protocol", protocol)
        if not isinstance(text, str):
            raise InferenceError("invalid_text", "text must be string")
        if len(text) > cfg.MAX_EMAIL_CHARS:
            raise InferenceError("text_too_long", f"max={cfg.MAX_EMAIL_CHARS}")
        if not text.strip():
            raise InferenceError("empty_text", "empty input")

        if not self._lock.acquire(blocking=False):
            raise InferenceError(
                "inference_busy",
                "Another inference is running; Research Edition serializes CPU inference.",
            )
        t0 = time.perf_counter()
        try:
            h4 = self.preprocess(text)
            winner = self.winner(model_id, protocol)
            texts = [h4]
            norm_text = None
            if apply_selected_normalization and winner != "identity":
                norm_text = ttn.apply_candidate(winner, h4)
            elif apply_selected_normalization:
                # identity: reuse same prediction — no duplicate forward when texts equal
                norm_text = h4

            local = None
            if model_id in cfg.CLASSICAL:
                pipe = self._ensure_classic(model_id, protocol)
                t_inf = time.perf_counter()
                pred, secs = base.predict_classic(pipe, texts)
                score = float(pipe.decision_function(texts)[0])
                y_pred = int(pred[0])
                artifact_sha = self._classic_sha[(model_id, protocol)]
                loc = r12c.local_linear_contributions(
                    pipe,
                    h4,
                    model_id=model_id,
                    protocol=protocol,
                    condition_id=f"{model_id}|{protocol}|live",
                    local_ref="LIVE",
                    y_true=-1,
                    y_pred=y_pred,
                    error_or_transition="live_inference",
                )
                local = {
                    "decision_score": loc.decision_score,
                    "intercept": loc.intercept,
                    "reconstructed_score": loc.reconstructed_score,
                    "residual": loc.residual,
                    "reconstruction_ok": abs(loc.residual) < 1e-6,
                    "positive_features": loc.positive_features,
                    "negative_features": loc.negative_features,
                    "n_nonzero_features": loc.n_nonzero_features,
                    "margin_not_probability": model_id == "char_tfidf_linearsvc",
                    "analyzed_text": "h4_safe_original",
                    "note": "Local TF-IDF×coef contributions on H4-SAFE original; associative not causal.",
                }
                score_out = score
                infer_s = secs
                self._stats["last_infer_s"] = time.perf_counter() - t_inf
            else:
                model, tok, artifact_sha, _restore = self._ensure_berturk(protocol)
                device = torch.device("cpu")
                t_inf = time.perf_counter()
                preds, secs, _meta = base.predict_berturk(
                    model,
                    tok,
                    texts,
                    [0],
                    device,
                    batch_size=1,
                    max_len=128,
                    use_fp16=False,
                    thermal=False,
                )
                y_pred = int(preds[0])
                score_out = None
                infer_s = secs
                self._stats["last_infer_s"] = time.perf_counter() - t_inf
                local = {
                    "berturk_token_attribution_available": False,
                    "note": "BERTurk token-level attribution is not provided in this edition.",
                }

            norm_pred = None
            norm_secs = None
            identity_reused = False
            if norm_text is not None and apply_selected_normalization:
                if winner == "identity" or norm_text == h4:
                    norm_pred = y_pred
                    norm_secs = 0.0
                    identity_reused = True
                elif model_id in cfg.CLASSICAL:
                    pipe = self._ensure_classic(model_id, protocol)
                    np_, ns = base.predict_classic(pipe, [norm_text])
                    norm_pred = int(np_[0])
                    norm_secs = ns
                else:
                    model, tok, _, _ = self._ensure_berturk(protocol)
                    np_, ns, _ = base.predict_berturk(
                        model,
                        tok,
                        [norm_text],
                        [0],
                        torch.device("cpu"),
                        batch_size=1,
                        max_len=128,
                        use_fp16=False,
                        thermal=False,
                    )
                    norm_pred = int(np_[0])
                    norm_secs = ns

            elapsed = time.perf_counter() - t0
            self._stats["n_calls"] += 1
            self._stats["last_latency_s"] = elapsed
            self._stats["last_rss_bytes"] = _rss_bytes()
            return {
                "ok": True,
                "result_mode": cfg.RESULT_MODE_LIVE,
                "disclaimer": (
                    "Araştırma tahmini; gerçek dünya e-posta güvenliğinin kanıtı değildir. "
                    "Etiket 'legitimate' güvenlik garantisi değildir. "
                    "SVM karar skorları olasılık değildir."
                ),
                "model_id": model_id,
                "protocol": protocol,
                "artifact_sha256_12": artifact_sha[:12],
                "selected_normalization": winner,
                "input_policy": "H4-SAFE",
                "baseline": {
                    "label": "H4-SAFE original (normalization off path uses this text)",
                    "prediction_label": cfg.LABEL_NAMES[y_pred],
                },
                "prediction": {
                    "label_id": y_pred,
                    "label_name": cfg.LABEL_NAMES[y_pred],
                    "decision_score": score_out,
                    "decision_score_is_probability": False,
                    "inference_seconds": infer_s,
                },
                "normalized_prediction": (
                    None
                    if norm_pred is None
                    else {
                        "label_id": norm_pred,
                        "label_name": cfg.LABEL_NAMES[norm_pred],
                        "normalization": winner,
                        "inference_seconds": norm_secs,
                        "identity_prediction_reused": identity_reused,
                    }
                ),
                "local_explainability": local,
                "wall_seconds": elapsed,
                "load_seconds_last": self._stats.get("last_load_s"),
                "device": "cpu",
                "user_text_persisted": False,
                "input_echoed": False,
            }
        except InferenceError:
            raise
        except Exception as e:
            # Do not include raw input or absolute paths in message
            raise InferenceError("inference_failed", type(e).__name__) from e
        finally:
            self._lock.release()

    def stats(self) -> dict:
        return self.status()

    def status(self) -> dict:
        return {
            **self._stats,
            "classic_loaded": [f"{m}|{p}" for (m, p) in self._classic],
            "berturk_loaded_protocol": self._loaded_berturk_protocol,
            "restore_reports": {
                k: {kk: vv for kk, vv in rep.items() if kk != "sha256"}
                | {"sha256_12": rep.get("sha256", "")[:12]}
                for k, rep in self._restore_reports.items()
            },
            "expected_hashes_configured": list(cfg.EXPECTED_CHECKPOINT_SHA256.keys()),
        }

    def restore_report(self, key: str) -> dict | None:
        return self._restore_reports.get(key)


SERVICE = InferenceService()

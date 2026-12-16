"""Targeted tests for R12 explainability helpers (fixtures + real local evidence)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import r12_explainability_core as r12c  # noqa: E402
import run_r10_r11_validation as base  # noqa: E402


def test_sampling_reproducible():
    a = r12c.deterministic_sample_indices(list(range(100)), k=5, seed=42, salt="s")
    b = r12c.deterministic_sample_indices(list(range(100)), k=5, seed=42, salt="s")
    c = r12c.deterministic_sample_indices(list(range(100)), k=5, seed=42, salt="other")
    assert a == b
    assert a != c
    assert a == sorted(a)


def test_transition_conservation():
    y = [0, 0, 1, 1, 1]
    a = [0, 1, 1, 0, 0]
    b = [0, 0, 1, 1, 0]
    tr = r12c.transition_counts(y, a, b)
    assert tr["conservation_ok"] is True
    assert tr["n"] == 5


def test_duplicate_text_hash_not_unique_record_id():
    """Same text hash can appear for different logical records; linkage must not use hash alone."""
    t = "aynı metin"
    h1 = base.PredCache.thash(t)
    h2 = base.PredCache.thash(t)
    assert h1 == h2
    # Two records, one hash — document principle
    records = [{"ord": 0, "label": 0, "text": t}, {"ord": 1, "label": 1, "text": t}]
    assert len({base.PredCache.thash(r["text"]) for r in records}) == 1
    assert len(records) == 2


def test_privacy_mask_redacts_email_and_url():
    raw = "Merhaba user@example.com bakın https://evil.example/phish ve 12345678901"
    out = r12c.privacy_mask_text(raw)
    assert "user@example.com" not in out["excerpt"]
    assert "https://evil.example/phish" not in out["excerpt"]
    assert "[EMAIL]" in out["excerpt"]
    assert "[URL]" in out["excerpt"]
    assert out["masked"] is True


def test_class_orientation_and_local_reconstruction_real_pipeline():
    pipe, _, _ = base.load_classic("word_tfidf_logreg", "normal")
    doc = r12c.extract_global_coefficients(pipe, model_id="word_tfidf_logreg", protocol="normal", top_k=5)
    assert doc["classes"] == [0, 1]
    assert doc["positive_score_direction"].startswith("phishing")
    assert len(doc["top_positive"]) == 5
    text = "acil güvenlik doğrulama hesabınızı güncelleyin tıklayın"
    loc = r12c.local_linear_contributions(
        pipe,
        text,
        model_id="word_tfidf_logreg",
        protocol="normal",
        condition_id="word_tfidf_logreg|normal|clean",
        local_ref="T001",
        y_true=1,
        y_pred=1,
        error_or_transition="synthetic_fixture_not_scientific_result",
    )
    assert abs(loc.residual) < 1e-6


def test_population_vs_sample_reporting_flag_in_transition_schema():
    # Ensure helper does not invent population counts from empty
    tr = r12c.transition_counts([0], [0], [1])
    assert tr["n"] == 1
    assert tr["correct_to_wrong"] == 1


def test_sensitive_feature_flagging():
    assert r12c.flag_sensitive_feature("http://x.com") is True
    assert r12c.flag_sensitive_feature("ödeme") is False
    lab = r12c.safe_feature_label("password1234567")
    assert lab.startswith("[REDACTED_FEATURE")


def test_frozen_readiness_artifacts_exist():
    r12 = ROOT / "results" / "r12_explainability"
    assert (r12 / "R12_ANALYSIS_PLAN.json").is_file()
    plan = json.loads((r12 / "R12_ANALYSIS_PLAN.json").read_text(encoding="utf-8"))
    assert plan["sampling"]["seed"] == 42
    assert plan["post_hoc_only"] is True


class _FakeTokenizer:
    """Controlled fixture: UNK is listed in all_special_ids (BERTurk-like trap)."""

    unk_token_id = 100
    pad_token_id = 0
    cls_token_id = 1
    sep_token_id = 2
    all_special_ids = [0, 1, 2, 100]  # includes UNK — must not zero UNK counts

    def __init__(self) -> None:
        self.vocab = {"merhaba": 10, "dünya": 11, "test": 12}

    def encode(self, text: str, add_special_tokens: bool = True, truncation: bool = False):
        pieces = (text or "").split()
        ids = [self.vocab.get(p, self.unk_token_id) for p in pieces]
        if add_special_tokens:
            ids = [self.cls_token_id] + ids + [self.sep_token_id]
        return ids

    def __call__(
        self,
        text: str,
        padding: str = "max_length",
        truncation: bool = True,
        max_length: int = 128,
        return_attention_mask: bool = True,
    ):
        ids = self.encode(text, add_special_tokens=True, truncation=False)
        if truncation and len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.sep_token_id]
        mask = [1] * len(ids)
        if padding == "max_length":
            pad_n = max(0, max_length - len(ids))
            ids = ids + [self.pad_token_id] * pad_n
            mask = mask + [0] * pad_n
        out = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = mask
        return out


def test_tokenize_stats_one_unknown():
    tok = _FakeTokenizer()
    s = r12c.tokenize_stats(tok, ["merhaba qqzz"], max_length=128)
    assert s["unk_token_count_total_content_before_trunc"] == 1
    assert s["content_token_total"] == 2
    assert abs(s["unk_rate_per_content_token"] - 0.5) < 1e-12


def test_tokenize_stats_multiple_unknown():
    tok = _FakeTokenizer()
    s = r12c.tokenize_stats(tok, ["aa bb cc"], max_length=128)
    assert s["unk_token_count_total_content_before_trunc"] == 3
    assert s["content_token_total"] == 3


def test_tokenize_stats_no_unknown():
    tok = _FakeTokenizer()
    s = r12c.tokenize_stats(tok, ["merhaba dünya"], max_length=128)
    assert s["unk_token_count_total_content_before_trunc"] == 0
    assert s["content_token_total"] == 2
    assert s["unk_rate_per_content_token"] == 0.0


def test_tokenize_stats_empty_input():
    tok = _FakeTokenizer()
    s = r12c.tokenize_stats(tok, [""], max_length=128)
    assert s["n_texts"] == 1
    assert s["unk_token_count_total_content_before_trunc"] == 0
    assert s["content_token_total"] == 0
    assert s["unk_rate_per_content_token"] == 0.0
    # with specials only: CLS+SEP
    assert s["mean_tokens_before_truncation"] == 2.0


def test_tokenize_stats_padding_and_cls_sep():
    tok = _FakeTokenizer()
    s = r12c.tokenize_stats(tok, ["test"], max_length=8)
    assert s["mean_tokens_before_truncation"] == 3.0  # CLS test SEP
    assert s["mean_non_padding_tokens_after_production_encode"] == 3.0
    assert s["unk_token_count_total_content_before_trunc"] == 0
    assert s["content_token_total"] == 1


def test_tokenize_stats_sequence_above_128():
    tok = _FakeTokenizer()
    long = " ".join(["qq"] * 200)
    s = r12c.tokenize_stats(tok, [long], max_length=128)
    assert s["truncation_count"] == 1
    assert s["truncation_rate"] == 1.0
    assert s["mean_tokens_before_truncation"] == 202.0  # CLS + 200 + SEP
    assert s["unk_token_count_total_content_before_trunc"] == 200
    assert s["content_token_total"] == 200

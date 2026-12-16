#!/usr/bin/env python3
"""R4-A / R4-B exact and normalized duplicate audit for OLTA-TR.

Uses only the Python standard library. Does not modify raw data.
Does not publish email bodies, URLs, addresses, record IDs, or text hashes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EXPECTED_FILES = {
    "legitimate.csv": {
        "size": 8648748,
        "md5": "7f8ae5b70a8cdaaa06838d39bdd9c663",
        "rows": 7223,
        "label": "legitimate",
        "header": [
            "sector",
            "category",
            "tone",
            "grammar_level",
            "length_level",
            "email_with_url",
            "email_without_url",
            "url",
        ],
    },
    "phishing.csv": {
        "size": 13152335,
        "md5": "422006159092ef69d129d1f3c9ec0032",
        "rows": 11082,
        "label": "phishing",
        "header": [
            "sector",
            "category",
            "tone",
            "cialdini",
            "credibility",
            "grammar_level",
            "length_level",
            "email_with_url",
            "email_without_url",
            "url",
        ],
    },
}

ENCODING = "utf-8-sig"
DELIMITER = ","
WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class Record:
    source_file: str
    row_index: int  # 1-based logical CSV data row order within source file
    label: str
    sector: str | None
    text: str
    is_empty_or_whitespace: bool


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def md5_hex(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_integrity(path: Path, expected_size: int, expected_md5: str) -> dict:
    size = path.stat().st_size
    digest = md5_hex(path)
    return {
        "file_name": path.name,
        "byte_size": size,
        "expected_byte_size": expected_size,
        "md5": digest,
        "expected_md5": expected_md5.lower(),
        "match": size == expected_size and digest == expected_md5.lower(),
    }


def normalize_for_audit(text: str) -> str:
    """Conservative audit-only normalization.

    Applied steps:
    1. Unicode NFC normalization
    2. Collapse consecutive whitespace to a single ASCII space
    3. Strip leading/trailing whitespace

    Not applied:
    - Turkish character folding
    - case folding / case conversion
    - punctuation removal
    - digit removal
    - stopword removal
    - stemming / lemmatization
    - URL rewriting
    """
    nfc = unicodedata.normalize("NFC", text)
    collapsed = WHITESPACE_RE.sub(" ", nfc)
    return collapsed.strip()


def is_empty_or_whitespace(text: str) -> bool:
    return text.strip() == ""


def load_records(path: Path, expected: dict) -> list[Record]:
    records: list[Record] = []
    with path.open("r", encoding=ENCODING, newline="") as handle:
        reader = csv.reader(handle, delimiter=DELIMITER, strict=True)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise RuntimeError(f"{path.name}: empty file") from exc
        except csv.Error as exc:
            raise RuntimeError(f"{path.name}: header parse error") from exc

        header = [col.strip("\ufeff") for col in header]
        if header != expected["header"]:
            raise RuntimeError(f"{path.name}: unexpected header")

        text_idx = header.index("email_without_url")
        sector_idx = header.index("sector")
        expected_fields = len(header)

        row_index = 0
        while True:
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error as exc:
                raise RuntimeError(
                    f"{path.name}: CSV parse error after data row {row_index}"
                ) from exc

            row_index += 1
            if len(row) != expected_fields:
                raise RuntimeError(
                    f"{path.name}: field count mismatch at data row {row_index}"
                )

            text = row[text_idx]
            sector_raw = row[sector_idx]
            sector = None if is_empty_or_whitespace(sector_raw) else sector_raw
            empty = is_empty_or_whitespace(text)
            records.append(
                Record(
                    source_file=path.name,
                    row_index=row_index,
                    label=expected["label"],
                    sector=sector,
                    text=text,
                    is_empty_or_whitespace=empty,
                )
            )

    if row_index != expected["rows"]:
        raise RuntimeError(
            f"{path.name}: row count mismatch: expected {expected['rows']}, got {row_index}"
        )
    return records


def _group_stats(groups: dict[str, list[Record]]) -> dict:
    unique_text_count = len(groups)
    duplicate_groups = {k: v for k, v in groups.items() if len(v) >= 2}
    duplicate_group_count = len(duplicate_groups)
    records_in_duplicate_groups = sum(len(v) for v in duplicate_groups.values())
    excess_records = sum(len(v) - 1 for v in duplicate_groups.values())
    max_group_size = max((len(v) for v in groups.values()), default=0)
    analyzed = sum(len(v) for v in groups.values())
    return {
        "analyzed_record_count": analyzed,
        "unique_text_count": unique_text_count,
        "duplicate_group_count": duplicate_group_count,
        "records_in_duplicate_groups": records_in_duplicate_groups,
        "excess_records": excess_records,
        "max_duplicate_group_size": max_group_size,
    }


def build_groups(
    records: Iterable[Record],
    *,
    normalized: bool,
) -> dict[str, list[Record]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        if record.is_empty_or_whitespace:
            continue
        key = normalize_for_audit(record.text) if normalized else record.text
        groups[key].append(record)
    return groups


def scope_stats(records: list[Record], *, normalized: bool) -> dict:
    empty_count = sum(1 for r in records if r.is_empty_or_whitespace)
    groups = build_groups(records, normalized=normalized)
    stats = _group_stats(groups)
    stats["empty_or_whitespace_only_count"] = empty_count
    return stats


def cross_class_duplicate_stats(
    legitimate: list[Record],
    phishing: list[Record],
    *,
    normalized: bool,
) -> dict:
    """Duplicate groups that contain at least one legitimate and one phishing record."""
    all_records = legitimate + phishing
    groups = build_groups(all_records, normalized=normalized)
    conflict_groups = []
    for members in groups.values():
        labels = {r.label for r in members}
        if "legitimate" in labels and "phishing" in labels:
            conflict_groups.append(members)

    total_records = sum(len(g) for g in conflict_groups)
    legit_count = sum(1 for g in conflict_groups for r in g if r.label == "legitimate")
    phish_count = sum(1 for g in conflict_groups for r in g if r.label == "phishing")
    max_size = max((len(g) for g in conflict_groups), default=0)
    return {
        "conflicting_group_count": len(conflict_groups),
        "records_in_conflicting_groups": total_records,
        "legitimate_record_count": legit_count,
        "phishing_record_count": phish_count,
        "max_conflicting_group_size": max_size,
    }


def sector_repeat_risk(records: list[Record], *, normalized: bool) -> dict:
    groups = build_groups(records, normalized=normalized)
    duplicate_groups = [v for v in groups.values() if len(v) >= 2]

    same_sector = 0
    multi_sector = 0
    missing_sector = 0

    for members in duplicate_groups:
        sectors = [r.sector for r in members]
        if any(s is None for s in sectors):
            missing_sector += 1
        distinct = {s for s in sectors if s is not None}
        if len(distinct) >= 2:
            multi_sector += 1
        elif len(distinct) == 1 and all(s is not None for s in sectors):
            same_sector += 1
        elif len(distinct) == 0:
            # all missing already counted in missing_sector
            pass
        elif len(distinct) == 1 and any(s is None for s in sectors):
            # one known sector plus missing: counted as missing_sector only
            pass

    return {
        "duplicate_group_count": len(duplicate_groups),
        "same_sector_duplicate_group_count": same_sector,
        "multi_sector_duplicate_group_count": multi_sector,
        "missing_sector_in_duplicate_group_count": missing_sector,
        "note": (
            "Observational only. Not a held-out sector decision. "
            "Held-out applicability remains deferred to R5."
        ),
    }


def normalized_extra_matches(
    records: list[Record],
) -> dict:
    """Groups that are duplicates under normalized keys but not under exact keys.

    A normalized duplicate group is 'extra' if the member records do not all share
    one identical exact text (i.e., normalization created the merge).

    For an extra group with n members and k distinct exact texts:
    - normalized excess in group: n - 1
    - exact excess within group: n - k
    - additional excess due to normalization: k - 1
    Identity: (n - 1) - (n - k) = k - 1
    """
    # Map record identity -> exact text for membership checks
    record_exact = {
        (r.source_file, r.row_index): r.text
        for r in records
        if not r.is_empty_or_whitespace
    }

    norm_groups = build_groups(records, normalized=True)
    extra_groups: list[list[Record]] = []
    total_norm_excess_in_extra = 0
    total_exact_excess_in_extra = 0
    total_additional_due_to_norm = 0
    for members in norm_groups.values():
        if len(members) < 2:
            continue
        exact_texts = {
            record_exact[(r.source_file, r.row_index)] for r in members
        }
        if len(exact_texts) < 2:
            continue
        n = len(members)
        k = len(exact_texts)
        extra_groups.append(members)
        total_norm_excess_in_extra += n - 1
        total_exact_excess_in_extra += n - k
        total_additional_due_to_norm += k - 1

    return {
        "extra_normalized_duplicate_group_count": len(extra_groups),
        "records_in_extra_normalized_duplicate_groups": sum(
            len(g) for g in extra_groups
        ),
        # Backward-compatible: total normalized excess inside extra groups (n-1 each).
        "excess_records_in_extra_normalized_duplicate_groups": total_norm_excess_in_extra,
        "exact_excess_within_extra_normalized_duplicate_groups": total_exact_excess_in_extra,
        "additional_excess_due_to_normalization": total_additional_due_to_norm,
        "max_extra_normalized_duplicate_group_size": max(
            (len(g) for g in extra_groups), default=0
        ),
        "accounting_identity_ok": (
            total_norm_excess_in_extra - total_exact_excess_in_extra
            == total_additional_due_to_norm
        ),
        "note": (
            "Extra groups are normalized merges spanning multiple exact texts. "
            "excess_records_in_extra_normalized_duplicate_groups is total normalized "
            "excess (n-1) inside those groups. additional_excess_due_to_normalization "
            "is the portion created by normalization (k-1). Do not add exact and "
            "normalized corpus totals."
        ),
    }


def compute_audit(records_by_file: dict[str, list[Record]]) -> dict:
    legitimate = records_by_file["legitimate.csv"]
    phishing = records_by_file["phishing.csv"]
    overall = legitimate + phishing

    exact = {
        "legitimate": scope_stats(legitimate, normalized=False),
        "phishing": scope_stats(phishing, normalized=False),
        "cross_class": cross_class_duplicate_stats(
            legitimate, phishing, normalized=False
        ),
        "overall": scope_stats(overall, normalized=False),
    }
    # For cross-class under exact, also expose as duplicate-style summary
    # using conflicting groups as the cross-class exact duplicates.
    exact["cross_class_duplicate_summary"] = {
        "duplicate_group_count": exact["cross_class"]["conflicting_group_count"],
        "records_in_duplicate_groups": exact["cross_class"][
            "records_in_conflicting_groups"
        ],
        "excess_records": (
            exact["cross_class"]["records_in_conflicting_groups"]
            - exact["cross_class"]["conflicting_group_count"]
            if exact["cross_class"]["conflicting_group_count"]
            else 0
        ),
        "max_duplicate_group_size": exact["cross_class"][
            "max_conflicting_group_size"
        ],
        "legitimate_record_count": exact["cross_class"]["legitimate_record_count"],
        "phishing_record_count": exact["cross_class"]["phishing_record_count"],
    }

    normalized_overall = scope_stats(overall, normalized=True)
    exact_overall = exact["overall"]
    extra_beyond = normalized_extra_matches(overall)
    normalized = {
        "legitimate": scope_stats(legitimate, normalized=True),
        "phishing": scope_stats(phishing, normalized=True),
        "cross_class": cross_class_duplicate_stats(
            legitimate, phishing, normalized=True
        ),
        "overall": normalized_overall,
        "extra_beyond_exact": extra_beyond,
        "excess_accounting": {
            "exact_excess": exact_overall["excess_records"],
            "normalized_excess": normalized_overall["excess_records"],
            "additional_excess_due_to_normalization": extra_beyond[
                "additional_excess_due_to_normalization"
            ],
            "identity_normalized_minus_exact_equals_additional": (
                normalized_overall["excess_records"] - exact_overall["excess_records"]
                == extra_beyond["additional_excess_due_to_normalization"]
            ),
        },
    }
    normalized["cross_class_duplicate_summary"] = {
        "duplicate_group_count": normalized["cross_class"]["conflicting_group_count"],
        "records_in_duplicate_groups": normalized["cross_class"][
            "records_in_conflicting_groups"
        ],
        "excess_records": (
            normalized["cross_class"]["records_in_conflicting_groups"]
            - normalized["cross_class"]["conflicting_group_count"]
            if normalized["cross_class"]["conflicting_group_count"]
            else 0
        ),
        "max_duplicate_group_size": normalized["cross_class"][
            "max_conflicting_group_size"
        ],
        "legitimate_record_count": normalized["cross_class"][
            "legitimate_record_count"
        ],
        "phishing_record_count": normalized["cross_class"]["phishing_record_count"],
    }

    label_conflict = {
        "exact": exact["cross_class"],
        "normalized": normalized["cross_class"],
        "policy_note": (
            "Conflicts are reported only. Labels were not changed, records were not "
            "deleted, majority label was not accepted automatically."
        ),
    }

    sector_risk = {
        "exact": sector_repeat_risk(overall, normalized=False),
        "normalized": sector_repeat_risk(overall, normalized=True),
    }

    return {
        "method": {
            "text_field": "email_without_url",
            "labels": {
                "legitimate.csv": "legitimate",
                "phishing.csv": "phishing",
            },
            "exact_definition": (
                "Character-identical email_without_url values with no transformation."
            ),
            "normalization": {
                "purpose": "audit-only; not a model preprocessing policy",
                "steps": [
                    "Unicode NFC",
                    "collapse consecutive whitespace to a single ASCII space",
                    "strip leading/trailing whitespace",
                ],
                "not_applied": [
                    "Turkish character folding",
                    "case conversion",
                    "punctuation removal",
                    "digit removal",
                    "stopword removal",
                    "stemming",
                    "lemmatization",
                    "URL rewriting",
                ],
            },
            "empty_text_policy": (
                "Empty and whitespace-only texts are counted separately and excluded "
                "from duplicate statistics."
            ),
            "privacy": (
                "Raw email bodies, addresses, URLs, record ID lists, and text hash "
                "lists are not published in outputs."
            ),
        },
        "record_counts": {
            "legitimate_total": len(legitimate),
            "phishing_total": len(phishing),
            "overall_total": len(overall),
            "legitimate_empty_or_whitespace_only": sum(
                1 for r in legitimate if r.is_empty_or_whitespace
            ),
            "phishing_empty_or_whitespace_only": sum(
                1 for r in phishing if r.is_empty_or_whitespace
            ),
            "overall_empty_or_whitespace_only": sum(
                1 for r in overall if r.is_empty_or_whitespace
            ),
            "legitimate_analyzed_non_empty": sum(
                1 for r in legitimate if not r.is_empty_or_whitespace
            ),
            "phishing_analyzed_non_empty": sum(
                1 for r in phishing if not r.is_empty_or_whitespace
            ),
            "overall_analyzed_non_empty": sum(
                1 for r in overall if not r.is_empty_or_whitespace
            ),
        },
        "exact_duplicates": exact,
        "normalized_duplicates": normalized,
        "label_conflicts": label_conflict,
        "sector_repeat_risk": sector_risk,
    }


def build_markdown(
    *,
    precheck: dict,
    integrity_before: dict,
    integrity_after: dict,
    audit: dict,
    test_summary: dict,
    r4a: str,
    r4b: str,
) -> str:
    lines: list[str] = []
    lines.append("# R4-A ve R4-B Duplicate Denetimi")
    lines.append("")
    lines.append("## 1. Ön Kontrol")
    lines.append("")
    for key, value in precheck.items():
        lines.append(f"- {key}: {value}")
    lines.append("")

    lines.append("## 2. Ham Veri Bütünlüğü")
    lines.append("")
    lines.append("### Analiz öncesi")
    lines.append("")
    for name, info in integrity_before.items():
        lines.append(
            f"- `{name}`: size={info['byte_size']} expected={info['expected_byte_size']}; "
            f"md5=`{info['md5']}` match={info['match']}"
        )
    lines.append("")
    lines.append("### Analiz sonrası")
    lines.append("")
    for name, info in integrity_after.items():
        lines.append(
            f"- `{name}`: size={info['byte_size']} expected={info['expected_byte_size']}; "
            f"md5=`{info['md5']}` match={info['match']}"
        )
    lines.append("")

    method = audit["method"]
    lines.append("## 3. Yöntem ve Tanımlar")
    lines.append("")
    lines.append(f"- Metin alanı: `{method['text_field']}`")
    lines.append(f"- Exact tanım: {method['exact_definition']}")
    lines.append("- Normalizasyon (yalnız denetim):")
    for step in method["normalization"]["steps"]:
        lines.append(f"  - {step}")
    lines.append("- Uygulanmayan dönüşümler:")
    for step in method["normalization"]["not_applied"]:
        lines.append(f"  - {step}")
    lines.append(f"- Boş metin politikası: {method['empty_text_policy']}")
    lines.append(f"- Gizlilik: {method['privacy']}")
    lines.append("")
    lines.append(
        "Tanım: Bir metin 4 kez geçiyorsa duplicate grup sayısı=1, "
        "gruptaki kayıt sayısı=4, fazla kayıt sayısı=3."
    )
    lines.append("")

    counts = audit["record_counts"]
    lines.append("## 4. Analiz Edilen Kayıtlar ve Boş Metinler")
    lines.append("")
    lines.append(f"- legitimate toplam: {counts['legitimate_total']}")
    lines.append(f"- phishing toplam: {counts['phishing_total']}")
    lines.append(f"- genel toplam: {counts['overall_total']}")
    lines.append(
        f"- legitimate boş/whitespace: {counts['legitimate_empty_or_whitespace_only']}"
    )
    lines.append(
        f"- phishing boş/whitespace: {counts['phishing_empty_or_whitespace_only']}"
    )
    lines.append(
        f"- genel boş/whitespace: {counts['overall_empty_or_whitespace_only']}"
    )
    lines.append(
        f"- legitimate analiz edilen (boş olmayan): {counts['legitimate_analyzed_non_empty']}"
    )
    lines.append(
        f"- phishing analiz edilen (boş olmayan): {counts['phishing_analyzed_non_empty']}"
    )
    lines.append(
        f"- genel analiz edilen (boş olmayan): {counts['overall_analyzed_non_empty']}"
    )
    lines.append("")

    def emit_scope(title: str, stats: dict) -> None:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"- Analiz edilen kayıt: {stats['analyzed_record_count']}")
        lines.append(f"- Benzersiz metin: {stats['unique_text_count']}")
        lines.append(f"- Duplicate grup sayısı: {stats['duplicate_group_count']}")
        lines.append(
            f"- Duplicate gruplarındaki toplam kayıt: {stats['records_in_duplicate_groups']}"
        )
        lines.append(f"- Fazla kayıt sayısı: {stats['excess_records']}")
        lines.append(
            f"- En büyük duplicate grup boyutu: {stats['max_duplicate_group_size']}"
        )
        if "empty_or_whitespace_only_count" in stats:
            lines.append(
                f"- Boş/whitespace (bu kapsamda, duplicate dışı): "
                f"{stats['empty_or_whitespace_only_count']}"
            )
        lines.append("")

    lines.append("## 5. Exact Duplicate Sonuçları")
    lines.append("")
    emit_scope("legitimate", audit["exact_duplicates"]["legitimate"])
    emit_scope("phishing", audit["exact_duplicates"]["phishing"])
    lines.append("### iki sınıf arasında (cross-class)")
    lines.append("")
    cc = audit["exact_duplicates"]["cross_class_duplicate_summary"]
    lines.append(f"- Duplicate grup sayısı: {cc['duplicate_group_count']}")
    lines.append(
        f"- Duplicate gruplarındaki toplam kayıt: {cc['records_in_duplicate_groups']}"
    )
    lines.append(f"- Fazla kayıt sayısı: {cc['excess_records']}")
    lines.append(f"- En büyük grup boyutu: {cc['max_duplicate_group_size']}")
    lines.append(f"- Legitimate kayıt: {cc['legitimate_record_count']}")
    lines.append(f"- Phishing kayıt: {cc['phishing_record_count']}")
    lines.append("")
    emit_scope("tüm veri", audit["exact_duplicates"]["overall"])

    lines.append("## 6. Normalized Duplicate Sonuçları")
    lines.append("")
    emit_scope("legitimate", audit["normalized_duplicates"]["legitimate"])
    emit_scope("phishing", audit["normalized_duplicates"]["phishing"])
    lines.append("### iki sınıf arasında (cross-class)")
    lines.append("")
    ncc = audit["normalized_duplicates"]["cross_class_duplicate_summary"]
    lines.append(f"- Duplicate grup sayısı: {ncc['duplicate_group_count']}")
    lines.append(
        f"- Duplicate gruplarındaki toplam kayıt: {ncc['records_in_duplicate_groups']}"
    )
    lines.append(f"- Fazla kayıt sayısı: {ncc['excess_records']}")
    lines.append(f"- En büyük grup boyutu: {ncc['max_duplicate_group_size']}")
    lines.append(f"- Legitimate kayıt: {ncc['legitimate_record_count']}")
    lines.append(f"- Phishing kayıt: {ncc['phishing_record_count']}")
    lines.append("")
    emit_scope("tüm veri", audit["normalized_duplicates"]["overall"])
    extra = audit["normalized_duplicates"]["extra_beyond_exact"]
    lines.append("### Exact üzerinde ek normalized eşleşmeler")
    lines.append("")
    lines.append(
        f"- Ek normalized duplicate grup sayısı: "
        f"{extra['extra_normalized_duplicate_group_count']}"
    )
    lines.append(
        f"- Bu gruplardaki toplam kayıt: "
        f"{extra['records_in_extra_normalized_duplicate_groups']}"
    )
    lines.append(
        f"- Bu gruplardaki normalized fazla (n-1 toplamı): "
        f"{extra['excess_records_in_extra_normalized_duplicate_groups']}"
    )
    lines.append(
        f"- Bu gruplardaki exact fazla (n-k toplamı): "
        f"{extra.get('exact_excess_within_extra_normalized_duplicate_groups')}"
    )
    lines.append(
        f"- Normalizasyonun oluşturduğu ek fazla (k-1 toplamı): "
        f"{extra.get('additional_excess_due_to_normalization')}"
    )
    lines.append(
        f"- En büyük ek grup: {extra['max_extra_normalized_duplicate_group_size']}"
    )
    lines.append(f"- Not: {extra['note']}")
    lines.append("")

    lines.append("## 7. Label Conflict Sonuçları")
    lines.append("")
    for mode in ("exact", "normalized"):
        info = audit["label_conflicts"][mode]
        lines.append(f"### {mode}")
        lines.append("")
        lines.append(f"- Çelişkili grup sayısı: {info['conflicting_group_count']}")
        lines.append(
            f"- Bu gruplardaki toplam kayıt: {info['records_in_conflicting_groups']}"
        )
        lines.append(f"- Legitimate kayıt: {info['legitimate_record_count']}")
        lines.append(f"- Phishing kayıt: {info['phishing_record_count']}")
        lines.append(
            f"- En büyük çelişkili grup: {info['max_conflicting_group_size']}"
        )
        lines.append("")
    lines.append(f"Politika: {audit['label_conflicts']['policy_note']}")
    lines.append("")

    lines.append("## 8. Sektörler Arası Tekrar Riskleri")
    lines.append("")
    for mode in ("exact", "normalized"):
        info = audit["sector_repeat_risk"][mode]
        lines.append(f"### {mode}")
        lines.append("")
        lines.append(f"- Duplicate grup sayısı: {info['duplicate_group_count']}")
        lines.append(
            f"- Aynı sektör içi tekrar grupları: "
            f"{info['same_sector_duplicate_group_count']}"
        )
        lines.append(
            f"- Birden fazla sektör içeren tekrar grupları: "
            f"{info['multi_sector_duplicate_group_count']}"
        )
        lines.append(
            f"- Eksik sektör değeri bulunan gruplar: "
            f"{info['missing_sector_in_duplicate_group_count']}"
        )
        lines.append(f"- Not: {info['note']}")
        lines.append("")

    lines.append("## 9. Otomatik Test Sonuçları")
    lines.append("")
    lines.append(f"- Çalıştırılan test: {test_summary.get('tests_run')}")
    lines.append(f"- Başarılı: {test_summary.get('successes')}")
    lines.append(f"- Başarısız: {test_summary.get('failures')}")
    lines.append(f"- Hata: {test_summary.get('errors')}")
    lines.append(f"- Sonuç: {test_summary.get('result')}")
    lines.append("")

    lines.append("## 10. Veri Sızıntısı Risk Değerlendirmesi")
    lines.append("")
    lines.append(
        "Bu aşamada gerçek train/validation/test split bulunmadığı için gözlenen "
        "tekrarlar gerçekleşmiş test leakage olarak tanımlanmamıştır. Bunlar "
        "potansiyel leakage riski olarak kaydedilmiştir."
    )
    lines.append("")
    lines.append(
        f"- Exact genel fazla kayıt: "
        f"{audit['exact_duplicates']['overall']['excess_records']}"
    )
    lines.append(
        f"- Exact cross-class çelişkili grup: "
        f"{audit['label_conflicts']['exact']['conflicting_group_count']}"
    )
    lines.append(
        f"- Normalized ek (exact-ötesi) grup: "
        f"{audit['normalized_duplicates']['extra_beyond_exact']['extra_normalized_duplicate_group_count']}"
    )
    lines.append(
        f"- Exact çok-sektörlü duplicate grup: "
        f"{audit['sector_repeat_risk']['exact']['multi_sector_duplicate_group_count']}"
    )
    lines.append("")

    lines.append("## 11. Sınırlılıklar")
    lines.append("")
    lines.append("- Near-duplicate analizi yapılmamıştır (R4-C).")
    lines.append("- Leakage temizleme politikası henüz kilitlenmemiştir (R4-D).")
    lines.append("- Split oluşturulmamıştır.")
    lines.append("- Held-out sektör kararı verilmemiştir (R5).")
    lines.append("- Denetim normalizasyonu model preprocessing politikası değildir.")
    lines.append("- Sonuçlarda ham metin/URL/kimlik yayımlanmamıştır.")
    lines.append("")

    lines.append("## 12. R4-C ve R4-D'ye Ertelenen Hususlar")
    lines.append("")
    lines.append("- R4-C: near-duplicate denetimi")
    lines.append("- R4-D: leakage risk değerlendirmesi ve temizleme politikası")
    lines.append("")

    lines.append("## 13. R4-A / R4-B Sonucu")
    lines.append("")
    lines.append(f"- R4-A: {r4a}")
    lines.append(f"- R4-B: {r4b}")
    lines.append("")
    lines.append(
        "PASS, duplicate sayısının sıfır olması anlamına gelmez; denetimin doğru ve "
        "eksiksiz yürütüldüğü anlamına gelir."
    )
    lines.append("")
    lines.append(
        "R4 genel durumu bu aşamada TAMAMLANDI yapılmamıştır; R4-C ve R4-D beklenmektedir."
    )
    lines.append("")
    return "\n".join(lines)


def run_unittest_summary() -> dict:
    import unittest

    loader = unittest.TestLoader()
    start_dir = str(project_root() / "tests")
    suite = loader.discover(start_dir, pattern="test_duplicate_audit.py")
    runner = unittest.TextTestRunner(verbosity=0, stream=open(sys.stdout.fileno(), mode="w", encoding="utf-8", closefd=False))
    result = runner.run(suite)
    successes = (
        result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped)
    )
    return {
        "tests_run": result.testsRun,
        "successes": successes,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "result": "PASS" if result.wasSuccessful() else "FAIL",
    }


def main() -> int:
    root = project_root()
    raw_dir = root / "data" / "raw"
    out_dir = root / "results" / "data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    precheck = {
        "R1_R2_R3": "TAMAMLANDI (docs/REVISION_PLAN.md)",
        "R4_R20": "BEKLEMEDE",
        "D001": "BEKLEMEDE; etkilenen aşamalarda R14 mevcut",
        "D002": "KABUL",
        "raw_csv_gitignored": "evet (.gitignore data/raw/*)",
        "git_working_tree": "NOT_RUN",
        "R3_parse_encoding": "kritik hata yok",
        "email_without_url": "her iki dosyada mevcut",
        "R3_privacy": "ham gövde/URL yayımlanmamış",
        "data_README_typo_note": (
            "Kritik yazım hatası görülmedi; otomatik düzeltme yapılmadı"
        ),
    }

    integrity_before: dict[str, dict] = {}
    for name, expected in EXPECTED_FILES.items():
        path = raw_dir / name
        if not path.is_file():
            print(f"ERROR: missing {path}", file=sys.stderr)
            return 1
        integrity_before[name] = verify_integrity(
            path, expected["size"], expected["md5"]
        )
    if not all(v["match"] for v in integrity_before.values()):
        print("ERROR: integrity check failed before analysis", file=sys.stderr)
        for name, info in integrity_before.items():
            print(info, file=sys.stderr)
        return 1

    records_by_file: dict[str, list[Record]] = {}
    try:
        for name, expected in EXPECTED_FILES.items():
            records_by_file[name] = load_records(raw_dir / name, expected)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: data load aborted: {exc}", file=sys.stderr)
        return 1

    audit = compute_audit(records_by_file)

    integrity_after: dict[str, dict] = {}
    for name, expected in EXPECTED_FILES.items():
        integrity_after[name] = verify_integrity(
            raw_dir / name, expected["size"], expected["md5"]
        )
    if not all(v["match"] for v in integrity_after.values()):
        print("ERROR: raw files changed during analysis", file=sys.stderr)
        return 1

    sidecar = out_dir / "r4_unittest_summary.json"
    try:
        from evidence import (
            accept_only_real_pass,
            git_working_tree_status,
            load_unittest_sidecar,
            source_and_tests_fingerprints,
        )
    except ImportError:  # pragma: no cover - package-style import fallback
        from src.evidence import (  # type: ignore
            accept_only_real_pass,
            git_working_tree_status,
            load_unittest_sidecar,
            source_and_tests_fingerprints,
        )
    test_summary = load_unittest_sidecar(
        sidecar, expected_fingerprints=source_and_tests_fingerprints(root)
    )
    git_ev = git_working_tree_status(root)
    precheck["git_working_tree"] = git_ev.get("detail", "NOT_VERIFIED")
    precheck["git_working_tree_status"] = git_ev.get("status", "NOT_VERIFIED")

    r4a = "PASS"
    r4b = "PASS"
    if not all(v["match"] for v in integrity_before.values()):
        r4a = "FAIL"
        r4b = "FAIL"
    if not accept_only_real_pass(test_summary.get("result")):
        r4a = "FAIL"
        r4b = "FAIL"
        test_summary = dict(test_summary)
        test_summary["note"] = (
            test_summary.get("note", "")
            + " Unverified/NOT_RUN unittest evidence cannot mark R4 PASS."
        ).strip()

    payload = {
        "stage": "R4-A / R4-B",
        "python_version": sys.version,
        "precheck": precheck,
        "integrity_before": integrity_before,
        "integrity_after": integrity_after,
        "audit": audit,
        "unit_tests": test_summary,
        "r4a_result": r4a,
        "r4b_result": r4b,
        "deferred": {
            "R4-C": "near-duplicate",
            "R4-D": "leakage cleaning policy",
            "R5": "held-out sector decision",
        },
        "notes": [
            "Raw CSV files were not modified.",
            "No cleaned dataset or split was created.",
            "No third-party packages were used.",
            "REVISION_PLAN.md and DECISIONS.md were not modified.",
            "Exact and normalized totals must not be summed.",
            "Observed repeats are potential leakage risk, not realized split leakage.",
        ],
    }

    json_path = out_dir / "r4_exact_duplicate_audit.json"
    md_path = out_dir / "R4_EXACT_DUPLICATE_AUDIT.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(
        build_markdown(
            precheck=precheck,
            integrity_before=integrity_before,
            integrity_after=integrity_after,
            audit=audit,
            test_summary=test_summary,
            r4a=r4a,
            r4b=r4b,
        ),
        encoding="utf-8",
    )

    print(f"R4-A: {r4a}")
    print(f"R4-B: {r4b}")
    print(f"Wrote: {json_path}")
    print(f"Wrote: {md_path}")
    return 0 if r4a == "PASS" and r4b == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

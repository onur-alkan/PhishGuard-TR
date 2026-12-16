#!/usr/bin/env python3
"""R3-B schema and basic data audit for OLTA-TR raw CSV files.

Uses only the Python standard library. Does not modify raw data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path


EXPECTED = {
    "legitimate.csv": {
        "size": 8648748,
        "md5": "7f8ae5b70a8cdaaa06838d39bdd9c663",
        "rows": 7223,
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

EXPECTED_TOTAL_ROWS = 18305

LONG_TEXT_COLUMN_NAMES = {
    "email_with_url",
    "email_without_url",
}

# Never publish real values for these columns.
NEVER_PUBLISH_VALUE_COLUMNS = frozenset(
    {
        "url",
        "email_with_url",
        "email_without_url",
    }
)

# Only these categorical metadata columns may publish value frequencies,
# and only when individual values pass the safe-value check.
FREQUENCY_ALLOWLIST_COLUMNS = frozenset(
    {
        "sector",
        "category",
        "tone",
        "grammar_level",
        "length_level",
        "cialdini",
        "credibility",
    }
)

SENSITIVE_COLUMN_NAME_HINTS = frozenset(
    {
        "email",
        "password",
        "token",
        "api_key",
        "secret",
        "phone",
        "address",
        "url",
    }
)

# Closed categorical value allowlist for OLTA-TR metadata reporting.
# Unknown values are never published even on allowlisted columns.
ALLOWED_CATEGORICAL_VALUES: dict[str, frozenset[str]] = {
    "sector": frozenset(
        {
            "Defense Industry",
            "Education",
            "Finance",
            "Public Institutions",
            "Retail",
            "Technology",
        }
    ),
    "category": frozenset(
        {
            "Academic Notification",
            "Announcement",
            "Bank Security",
            "Campaign Announcement",
            "Citizen Information",
            "Credit Reminder",
            "Discount Notification",
            "Exam Announcement",
            "Investment Offer",
            "Invoice Notification",
            "Official Correspondence",
            "Product Update",
            "Project Update",
            "Registration Confirmation",
            "Security Warning",
            "Seminar Participation",
            "Service Outage",
            "Software Security Warning",
            "Technical Report Sharing",
            "Tender Announcement",
        }
    ),
    "tone": frozenset(
        {"Formal", "Informational", "Neutral", "Notification", "Urgent"}
    ),
    "grammar_level": frozenset({"Major Errors", "Minor Errors", "Very Good"}),
    "length_level": frozenset(
        {"Long (75–120 words)", "Short (30–75 words)"}
    ),
    "cialdini": frozenset(
        {
            "Authority",
            "Consistency",
            "Liking",
            "Reciprocity",
            "Scarcity",
            "Social Proof",
            "Unity",
        }
    ),
    "credibility": frozenset({"High", "Low"}),
}

LOW_CARDINALITY_MAX_UNIQUE = 50
_URL_LIKE_RE = re.compile(
    r"(?i)(https?://|ftps?://|www\.|[A-Za-z0-9.-]+\.[A-Za-z]{2,}/)"
)
_EMAIL_LIKE_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_LIKE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)")
_TOKEN_LIKE_RE = re.compile(
    r"(?i)(password\s*=|api[_-]?key|secret\s*=|bearer\s+[a-z0-9._-]+)"
)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def file_size_bytes(path: Path) -> int:
    return path.stat().st_size


def md5_hex(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_integrity(path: Path, expected_size: int, expected_md5: str) -> dict:
    size = file_size_bytes(path)
    digest = md5_hex(path)
    ok = size == expected_size and digest.lower() == expected_md5.lower()
    return {
        "path": str(path),
        "file_name": path.name,
        "byte_size": size,
        "expected_byte_size": expected_size,
        "md5": digest.lower(),
        "expected_md5": expected_md5.lower(),
        "match": ok,
    }


def detect_encoding(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        sample = raw[len(b"\xef\xbb\xbf") : len(b"\xef\xbb\xbf") + 65536]
        sample.decode("utf-8")
        return "utf-8-sig"
    sample = raw[:65536]
    try:
        sample.decode("utf-8")
        # Full-file decode check for validity
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError as exc:
        raise RuntimeError(
            f"Encoding detection failed for {path.name}: not valid UTF-8 / UTF-8-SIG. "
            f"Refusing to guess. Detail: {exc}"
        ) from exc


def detect_delimiter(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, newline="") as handle:
        sample = handle.read(65536)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error as exc:
        raise RuntimeError(
            f"Delimiter detection failed for {path.name}. Refusing to guess. Detail: {exc}"
        ) from exc
    if delimiter not in {",", ";", "\t", "|"}:
        raise RuntimeError(
            f"Unexpected delimiter {delimiter!r} detected for {path.name}."
        )
    return delimiter


def is_missing(value: object) -> bool:
    if value is None:
        return True
    if not isinstance(value, str):
        value = str(value)
    return value.strip() == ""


def is_long_text_column(name: str) -> bool:
    return name in LONG_TEXT_COLUMN_NAMES or name.lower() in LONG_TEXT_COLUMN_NAMES


def may_publish_value_frequencies(column_name: str) -> bool:
    if column_name in NEVER_PUBLISH_VALUE_COLUMNS:
        return False
    if column_name not in FREQUENCY_ALLOWLIST_COLUMNS:
        return False
    lowered = column_name.casefold()
    if any(hint in lowered for hint in SENSITIVE_COLUMN_NAME_HINTS):
        # Allowlist already excludes these; belt-and-suspenders.
        if column_name not in FREQUENCY_ALLOWLIST_COLUMNS:
            return False
    return True


def value_looks_sensitive(value: str) -> bool:
    if _URL_LIKE_RE.search(value) or _EMAIL_LIKE_RE.search(value):
        return True
    if _PHONE_LIKE_RE.search(value) or _TOKEN_LIKE_RE.search(value):
        return True
    return False


def value_is_publishable(column_name: str, value: str) -> bool:
    """Column allowlist + closed value allowlist + non-sensitive content."""
    if not may_publish_value_frequencies(column_name):
        return False
    allowed = ALLOWED_CATEGORICAL_VALUES.get(column_name)
    if allowed is None or value not in allowed:
        return False
    if value_looks_sensitive(value):
        return False
    return True


def safe_value_frequencies(
    counter: Counter[str], *, column_name: str | None = None
) -> tuple[list[dict], int, int, int]:
    """Return publishable frequencies; redact unknown/sensitive values.

    Returns (items, safe_count, redacted_sensitive_count, redacted_unknown_count).
    """
    items: list[dict] = []
    safe = 0
    redacted_sensitive = 0
    redacted_unknown = 0
    allowed = (
        ALLOWED_CATEGORICAL_VALUES.get(column_name) if column_name is not None else None
    )
    for value, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        if value_looks_sensitive(value):
            redacted_sensitive += count
            continue
        if allowed is not None and value not in allowed:
            redacted_unknown += count
            continue
        if column_name is not None and not may_publish_value_frequencies(column_name):
            redacted_unknown += count
            continue
        items.append({"value": value, "count": count})
        safe += count
    return items, safe, redacted_sensitive, redacted_unknown


def validate_header(path_name: str, columns: list[str], expected_header: list[str]) -> list[dict]:
    errors: list[dict] = []
    if not columns or all(name == "" for name in columns):
        errors.append({"type": "empty_header", "message": "header row is empty"})
        return errors
    if any(name == "" for name in columns):
        errors.append({"type": "empty_header_name", "message": "empty header column name"})
    if len(columns) != len(set(columns)):
        errors.append({"type": "duplicate_header", "message": "duplicate header names"})
    if columns != expected_header:
        errors.append(
            {
                "type": "header_mismatch",
                "message": "header does not match expected schema/order",
                "expected_column_count": len(expected_header),
                "observed_column_count": len(columns),
            }
        )
    return errors


def audit_csv(
    path: Path,
    encoding: str,
    delimiter: str,
    *,
    expected_header: list[str] | None = None,
    expected_rows: int | None = None,
) -> dict:
    parse_errors: list[dict] = []
    completely_empty_rows = 0
    columns: list[str] | None = None
    # Frequencies only for allowlisted categorical columns.
    column_counts: dict[str, Counter] = {}
    unique_trackers: dict[str, set[str]] = {}
    non_null_counts: Counter = Counter()
    null_counts: Counter = Counter()
    total_rows = 0
    field_count_mismatches = 0
    empty_required_text = 0
    email_lengths: list[int] = []

    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter, strict=True)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise RuntimeError(f"{path.name} is empty; header could not be read.") from exc
        except csv.Error as exc:
            raise RuntimeError(f"CSV header parse failed for {path.name}") from exc

        columns = [col.strip("\ufeff") for col in header]
        expected = expected_header or columns
        header_errors = validate_header(path.name, columns, expected)
        parse_errors.extend(header_errors)
        # Hard-fail on critical header problems before treating rows as valid.
        critical_header = any(
            e["type"] in {"empty_header", "header_mismatch", "duplicate_header", "empty_header_name"}
            for e in header_errors
        )
        if critical_header and expected_header is not None and columns != expected_header:
            raise RuntimeError(f"{path.name}: header validation failed")

        for name in columns:
            if may_publish_value_frequencies(name):
                column_counts[name] = Counter()
            elif name not in NEVER_PUBLISH_VALUE_COLUMNS and not is_long_text_column(name):
                unique_trackers[name] = set()

        expected_field_count = len(columns)
        text_idx = columns.index("email_without_url") if "email_without_url" in columns else None

        while True:
            try:
                row = next(reader)
            except StopIteration:
                break
            except csv.Error as exc:
                parse_errors.append(
                    {
                        "type": "csv_error",
                        "row_number_1based_data": total_rows + 1,
                        "message": "csv_error",
                    }
                )
                # Do not invent a valid record for an unreadable row.
                continue

            total_rows += 1

            if len(row) != expected_field_count:
                field_count_mismatches += 1
                parse_errors.append(
                    {
                        "type": "field_count_mismatch",
                        "row_number_1based_data": total_rows,
                        "expected_fields": expected_field_count,
                        "observed_fields": len(row),
                    }
                )
                # Mismatched rows are counted as errors, not coerced into valid stats.
                continue

            if all(is_missing(cell) for cell in row):
                completely_empty_rows += 1

            if text_idx is not None and is_missing(row[text_idx]):
                empty_required_text += 1
            elif text_idx is not None:
                email_lengths.append(len(row[text_idx]))

            for name, value in zip(columns, row):
                if is_missing(value):
                    null_counts[name] += 1
                else:
                    non_null_counts[name] += 1
                    if name in column_counts:
                        column_counts[name][value] += 1
                    elif name in unique_trackers:
                        unique_trackers[name].add(value)

    if expected_rows is not None and total_rows != expected_rows:
        parse_errors.append(
            {
                "type": "row_count_mismatch",
                "expected_rows": expected_rows,
                "observed_rows": total_rows,
            }
        )

    column_summaries = []
    low_cardinality_fields = []
    for name in columns:
        if name in column_counts:
            unique_non_null = len(column_counts[name])
        elif name in unique_trackers:
            unique_non_null = len(unique_trackers[name])
        elif is_long_text_column(name) or name in NEVER_PUBLISH_VALUE_COLUMNS:
            unique_non_null = None
        else:
            unique_non_null = None
        summary = {
            "column": name,
            "total_records": total_rows,
            "missing_like_count": int(null_counts[name]),
            "non_missing_count": int(non_null_counts[name]),
            "unique_non_missing_count": unique_non_null,
            "is_long_text_column": is_long_text_column(name),
            "values_published": False,
        }
        column_summaries.append(summary)

        if (
            may_publish_value_frequencies(name)
            and unique_non_null is not None
            and unique_non_null <= LOW_CARDINALITY_MAX_UNIQUE
            and non_null_counts[name] > 0
        ):
            value_freq, _safe, redacted_sens, redacted_unk = safe_value_frequencies(
                column_counts[name], column_name=name
            )
            entry = {
                "column": name,
                "unique_non_missing_count": unique_non_null,
                "value_frequencies": value_freq,
                "redacted_sensitive_value_count": redacted_sens,
                "redacted_unknown_value_count": redacted_unk,
            }
            notes = []
            if redacted_sens:
                notes.append(
                    "URL/email/phone/token-like values were not published."
                )
            if redacted_unk:
                notes.append(
                    "Values outside the closed categorical allowlist were not published."
                )
            if notes:
                entry["privacy_note"] = " ".join(notes)
            low_cardinality_fields.append(entry)
            summary["values_published"] = bool(value_freq)

    email_without_url = {"present": False}
    if "email_without_url" in columns:
        missing = int(null_counts["email_without_url"])
        non_missing = int(non_null_counts["email_without_url"])
        email_without_url = {
            "present": True,
            "missing_like_count": missing,
            "non_missing_count": non_missing,
            "char_length_stats": None,
        }
        if email_lengths:
            email_without_url["char_length_stats"] = {
                "min": min(email_lengths),
                "max": max(email_lengths),
                "mean": float(statistics.fmean(email_lengths)),
                "median": float(statistics.median(email_lengths)),
            }

    sector_info = {"present": False}
    if "sector" in columns:
        freqs, _safe, redacted_sens, redacted_unk = safe_value_frequencies(
            column_counts.get("sector", Counter()), column_name="sector"
        )
        sector_info = {
            "present": True,
            "missing_like_count": int(null_counts["sector"]),
            "non_missing_count": int(non_null_counts["sector"]),
            "unique_non_missing_count": len(column_counts.get("sector", {})),
            "value_frequencies": freqs,
            "redacted_sensitive_value_count": redacted_sens,
            "redacted_unknown_value_count": redacted_unk,
        }

    schema_valid = (
        expected_header is None or columns == expected_header
    ) and not any(
        e["type"] in {"empty_header", "header_mismatch", "duplicate_header", "empty_header_name"}
        for e in parse_errors
    )
    rows_valid = expected_rows is None or total_rows == expected_rows
    # Exploratory audits (no expected schema/rows) are never modeling acceptance.
    required_text_present = "email_without_url" in (columns or [])
    modeling_valid = (
        expected_header is not None
        and expected_rows is not None
        and schema_valid
        and rows_valid
        and required_text_present
        and field_count_mismatches == 0
        and empty_required_text == 0
        and completely_empty_rows == 0
        and all(e["type"] != "csv_error" for e in parse_errors)
    )


    return {
        "file_name": path.name,
        "encoding": encoding,
        "delimiter": delimiter,
        "header_columns": columns,
        "column_count": len(columns),
        "data_row_count": total_rows,
        "expected_data_row_count": expected_rows,
        "completely_empty_row_count": completely_empty_rows,
        "empty_required_text_count": empty_required_text,
        "field_count_mismatch_count": field_count_mismatches,
        "parse_error_count": len(parse_errors),
        "parse_errors": parse_errors,
        "schema_valid": schema_valid,
        "row_count_valid": rows_valid,
        "modeling_record_acceptance_ok": modeling_valid,
        "column_summaries": column_summaries,
        "low_cardinality_fields": low_cardinality_fields,
        "email_without_url": email_without_url,
        "sector": sector_info,
        "class_note": "Kaynak dosya düzeyinde sınıf ayrımı mevcut",
    }


def compare_schemas(legit: dict, phish: dict) -> dict:
    legit_cols = legit["header_columns"]
    phish_cols = phish["header_columns"]
    shared = [c for c in legit_cols if c in phish_cols]
    only_legit = [c for c in legit_cols if c not in phish_cols]
    only_phish = [c for c in phish_cols if c not in legit_cols]
    order_differs = shared and [c for c in legit_cols if c in set(phish_cols)] != [
        c for c in phish_cols if c in set(legit_cols)
    ]
    return {
        "shared_columns": shared,
        "only_in_legitimate": only_legit,
        "only_in_phishing": only_phish,
        "column_order_differs_for_shared": order_differs,
        "identical_headers": legit_cols == phish_cols,
    }


def build_markdown(result: dict) -> str:
    legit = result["files"]["legitimate.csv"]
    phish = result["files"]["phishing.csv"]
    integrity = result["integrity"]
    schema_cmp = result["schema_comparison"]

    lines: list[str] = []
    lines.append("# R3 Veri Şeması ve Temel Veri Denetimi")
    lines.append("")
    lines.append("## 1. Ham Veri Bütünlüğü")
    lines.append("")
    for name, info in integrity.items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- Byte boyutu: {info['byte_size']} (beklenen: {info['expected_byte_size']})")
        lines.append(f"- MD5: `{info['md5']}`")
        lines.append(f"- Beklenen MD5: `{info['expected_md5']}`")
        lines.append(f"- Eşleşme: {'EVET' if info['match'] else 'HAYIR'}")
        lines.append("")
    lines.append(
        "Not: Beklenen hash değerleri kullanıcı tarafından PowerShell ile doğrulanmış "
        "ve bu script tarafından yeniden hesaplanarak teyit edilmiştir."
    )
    lines.append("")

    def schema_section(title: str, audit: dict) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- Dosya adı: `{audit['file_name']}`")
        lines.append(f"- Encoding: `{audit['encoding']}`")
        lines.append(f"- Delimiter: `{audit['delimiter']}`")
        lines.append(f"- Sütun sayısı: {audit['column_count']}")
        lines.append(f"- Veri satırı sayısı: {audit['data_row_count']}")
        lines.append(f"- Header / sütun isimleri: {', '.join(f'`{c}`' for c in audit['header_columns'])}")
        lines.append(f"- Tamamen boş satır sayısı: {audit['completely_empty_row_count']}")
        lines.append(f"- Parse hata sayısı: {audit['parse_error_count']}")
        lines.append(f"- Alan sayısı uyuşmazlığı: {audit['field_count_mismatch_count']}")
        lines.append(f"- Sınıf notu: {audit['class_note']}")
        lines.append("")
        lines.append("Sütun özeti:")
        lines.append("")
        lines.append("| Sütun | Toplam | Boş/null benzeri | Boş olmayan | Benzersiz (boş olmayan) | Uzun metin |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for col in audit["column_summaries"]:
            unique = (
                "N/A (uzun metin)"
                if col["is_long_text_column"]
                else str(col["unique_non_missing_count"])
            )
            lines.append(
                f"| `{col['column']}` | {col['total_records']} | {col['missing_like_count']} | "
                f"{col['non_missing_count']} | {unique} | "
                f"{'evet' if col['is_long_text_column'] else 'hayır'} |"
            )
        lines.append("")

    schema_section("2. legitimate.csv Şeması", legit)
    schema_section("3. phishing.csv Şeması", phish)

    lines.append("## 4. Satır ve Sütun Sayıları")
    lines.append("")
    lines.append(
        f"- `legitimate.csv`: {legit['data_row_count']} veri satırı, {legit['column_count']} sütun"
    )
    lines.append(
        f"- `phishing.csv`: {phish['data_row_count']} veri satırı, {phish['column_count']} sütun"
    )
    lines.append("")

    lines.append("## 5. Eksik / Boş Değerler")
    lines.append("")
    for label, audit in (("legitimate.csv", legit), ("phishing.csv", phish)):
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| Sütun | Boş/null benzeri | Boş olmayan |")
        lines.append("|---|---:|---:|")
        for col in audit["column_summaries"]:
            lines.append(
                f"| `{col['column']}` | {col['missing_like_count']} | {col['non_missing_count']} |"
            )
        lines.append("")

    lines.append("## 6. Düşük Kardinaliteli Metadata Alanları")
    lines.append("")
    lines.append(
        "Benzersiz boş olmayan değer sayısı ≤ 50 olan ve uzun metin olmayan sütunlar "
        "aşağıda listelenmiştir. E-posta gövdesi sütunlarının değerleri listelenmemiştir."
    )
    lines.append("")
    for label, audit in (("legitimate.csv", legit), ("phishing.csv", phish)):
        lines.append(f"### {label}")
        lines.append("")
        if not audit["low_cardinality_fields"]:
            lines.append("Düşük kardinaliteli metadata alanı yok veya raporlanabilir değer bulunamadı.")
            lines.append("")
            continue
        for field in audit["low_cardinality_fields"]:
            lines.append(
                f"- `{field['column']}` — benzersiz boş olmayan: {field['unique_non_missing_count']}"
            )
            for item in field["value_frequencies"]:
                lines.append(f"  - `{item['value']}`: {item['count']}")
            lines.append("")

    lines.append("## 7. email_without_url Kontrolü")
    lines.append("")
    for label, audit in (("legitimate.csv", legit), ("phishing.csv", phish)):
        info = audit["email_without_url"]
        lines.append(f"### {label}")
        lines.append("")
        if not info["present"]:
            lines.append("email_without_url bulunamadı")
        else:
            lines.append("- Alan mevcut: evet")
            lines.append(f"- Boş/null benzeri: {info['missing_like_count']}")
            lines.append(f"- Boş olmayan: {info['non_missing_count']}")
            stats = info.get("char_length_stats")
            if stats:
                lines.append(f"- Karakter uzunluğu min: {stats['min']}")
                lines.append(f"- Karakter uzunluğu max: {stats['max']}")
                lines.append(f"- Karakter uzunluğu ortalama: {stats['mean']:.2f}")
                lines.append(f"- Karakter uzunluğu medyan: {stats['median']:.2f}")
            else:
                lines.append("- Karakter uzunluğu istatistikleri: hesaplanamadı (boş olmayan metin yok)")
            lines.append("- Not: E-posta gövdeleri bu rapora yazdırılmamıştır.")
        lines.append("")

    lines.append("## 8. Sektör Alanının Gözlemsel Durumu")
    lines.append("")
    lines.append(
        "Bu bölüm yalnız gözlemseldir. Held-out sektör deneyi kararı verilmemiştir; karar R5'e aittir."
    )
    lines.append("")
    for label, audit in (("legitimate.csv", legit), ("phishing.csv", phish)):
        info = audit["sector"]
        lines.append(f"### {label}")
        lines.append("")
        if not info["present"]:
            lines.append("`sector` sütunu bulunamadı.")
        else:
            lines.append("- `sector` sütunu mevcut.")
            lines.append(f"- Boş/null benzeri: {info['missing_like_count']}")
            lines.append(f"- Boş olmayan: {info['non_missing_count']}")
            lines.append(f"- Benzersiz değer sayısı: {info['unique_non_missing_count']}")
            lines.append("- Değer frekansları:")
            for item in info["value_frequencies"]:
                lines.append(f"  - `{item['value']}`: {item['count']}")
        lines.append("")

    lines.append("## 9. Dosyalar Arası Şema Farkları")
    lines.append("")
    lines.append(f"- Ortak sütunlar: {', '.join(f'`{c}`' for c in schema_cmp['shared_columns']) or '(yok)'}")
    lines.append(
        f"- Yalnız `legitimate.csv`: "
        f"{', '.join(f'`{c}`' for c in schema_cmp['only_in_legitimate']) or '(yok)'}"
    )
    lines.append(
        f"- Yalnız `phishing.csv`: "
        f"{', '.join(f'`{c}`' for c in schema_cmp['only_in_phishing']) or '(yok)'}"
    )
    lines.append(
        f"- Ortak sütunların sırası farklı mı: "
        f"{'EVET' if schema_cmp['column_order_differs_for_shared'] else 'HAYIR'}"
    )
    lines.append(
        f"- Header'lar birebir aynı mı: {'EVET' if schema_cmp['identical_headers'] else 'HAYIR'}"
    )
    lines.append("")

    lines.append("## 10. CSV Parse / Encoding Kontrolü")
    lines.append("")
    for label, audit in (("legitimate.csv", legit), ("phishing.csv", phish)):
        lines.append(f"### {label}")
        lines.append("")
        lines.append(f"- Encoding: `{audit['encoding']}`")
        lines.append(f"- Delimiter: `{audit['delimiter']}`")
        lines.append(f"- Parse hata sayısı: {audit['parse_error_count']}")
        lines.append(f"- Alan sayısı uyuşmazlığı: {audit['field_count_mismatch_count']}")
        if audit["parse_errors"]:
            lines.append("- Hata özeti (ilk 20):")
            for err in audit["parse_errors"][:20]:
                lines.append(f"  - {err}")
        else:
            lines.append("- Parse/encoding hatası gözlenmedi.")
        lines.append("")

    lines.append("## 11. R4'e Bırakılan Kontroller")
    lines.append("")
    lines.append("- exact duplicate")
    lines.append("- normalized duplicate")
    lines.append("- label conflict")
    lines.append("- near-duplicate")
    lines.append("- leakage")
    lines.append("")

    lines.append("## 12. R5'e Bırakılan Karar")
    lines.append("")
    lines.append("- sector metadata'sının held-out deney için yeterliliği")
    lines.append("")

    lines.append("## 13. R3-B Sonucu")
    lines.append("")
    lines.append(result["r3b_result"])
    lines.append("")
    lines.append("PASS kriterleri:")
    lines.append("- iki ham dosyanın hash'i doğru olmalı")
    lines.append("- CSV dosyaları başarıyla parse edilmeli")
    lines.append("- şema gerçek veriden çıkarılmış olmalı")
    lines.append("- temel sayımlar üretilebilmeli")
    lines.append("")
    lines.append(
        "Not: Bu script `docs/REVISION_PLAN.md` içindeki R3 durumunu otomatik olarak "
        "TAMAMLANDI yapmaz."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    root = project_root()
    raw_dir = root / "data" / "raw"
    out_dir = root / "results" / "data_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "legitimate.csv": raw_dir / "legitimate.csv",
        "phishing.csv": raw_dir / "phishing.csv",
    }

    for name, path in paths.items():
        if not path.is_file():
            print(f"ERROR: Missing required file: {path}", file=sys.stderr)
            return 1

    integrity: dict[str, dict] = {}
    for name, path in paths.items():
        integrity[name] = verify_integrity(
            path,
            EXPECTED[name]["size"],
            EXPECTED[name]["md5"],
        )

    if not all(item["match"] for item in integrity.values()):
        print("ERROR: Raw file integrity check failed. Analysis aborted.", file=sys.stderr)
        for name, info in integrity.items():
            print(
                f"  {name}: size={info['byte_size']} expected={info['expected_byte_size']} "
                f"md5={info['md5']} expected={info['expected_md5']} match={info['match']}",
                file=sys.stderr,
            )
        return 1

    try:
        encodings = {name: detect_encoding(path) for name, path in paths.items()}
        delimiters = {
            name: detect_delimiter(path, encodings[name]) for name, path in paths.items()
        }
        if any(encodings[name] != "utf-8-sig" for name in paths):
            raise RuntimeError("Expected utf-8-sig encoding for both OLTA-TR CSV files")
        if any(delimiters[name] != "," for name in paths):
            raise RuntimeError("Expected comma delimiter for both OLTA-TR CSV files")
        audits = {
            name: audit_csv(
                path,
                encodings[name],
                delimiters[name],
                expected_header=EXPECTED[name]["header"],
                expected_rows=EXPECTED[name]["rows"],
            )
            for name, path in paths.items()
        }
    except Exception as exc:  # noqa: BLE001 - explicit abort with message
        print(f"ERROR: Audit aborted: {exc}", file=sys.stderr)
        return 1

    schema_comparison = compare_schemas(audits["legitimate.csv"], audits["phishing.csv"])

    parse_ok = all(
        audit["parse_error_count"] == 0 and audit["field_count_mismatch_count"] == 0
        for audit in audits.values()
    )
    schema_ok = all(audit.get("schema_valid", False) for audit in audits.values())
    counts_ok = all(audit.get("row_count_valid", False) for audit in audits.values()) and (
        audits["legitimate.csv"]["data_row_count"]
        + audits["phishing.csv"]["data_row_count"]
        == EXPECTED_TOTAL_ROWS
    )
    modeling_ok = all(
        audit.get("modeling_record_acceptance_ok", False) for audit in audits.values()
    )
    r3b_pass = (
        all(item["match"] for item in integrity.values())
        and parse_ok
        and schema_ok
        and counts_ok
        and modeling_ok
        and encodings["legitimate.csv"] == "utf-8-sig"
        and encodings["phishing.csv"] == "utf-8-sig"
        and delimiters["legitimate.csv"] == ","
        and delimiters["phishing.csv"] == ","
    )

    result = {
        "stage": "R3-B",
        "python_version": sys.version,
        "project_root": ".",
        "project_root_note": "Absolute local paths are omitted from audit artifacts (privacy/portability).",
        "integrity": integrity,
        "acceptance": {
            "integrity_ok": all(item["match"] for item in integrity.values()),
            "encoding_ok": all(v == "utf-8-sig" for v in encodings.values()),
            "delimiter_ok": all(v == "," for v in delimiters.values()),
            "schema_ok": schema_ok,
            "counts_ok": counts_ok,
            "parse_ok": parse_ok,
            "modeling_record_acceptance_ok": modeling_ok,
            "expected_total_rows": EXPECTED_TOTAL_ROWS,
            "observed_total_rows": (
                audits["legitimate.csv"]["data_row_count"]
                + audits["phishing.csv"]["data_row_count"]
            ),
        },
        "files": audits,
        "schema_comparison": schema_comparison,
        "deferred_to_r4": [
            "exact duplicate",
            "normalized duplicate",
            "label conflict",
            "near-duplicate",
            "leakage",
        ],
        "deferred_to_r5": [
            "sector metadata'sının held-out deney için yeterliliği",
        ],
        "r3b_result": "PASS" if r3b_pass else "FAIL",
        "notes": [
            "Ham CSV dosyaları değiştirilmedi.",
            "Üçüncü taraf paket kullanılmadı.",
            "Train/validation/test split oluşturulmadı.",
            "Model eğitimi yapılmadı.",
            "E-posta gövdeleri rapora yazdırılmadı.",
            "docs/REVISION_PLAN.md R3 durumu bu script tarafından değiştirilmedi.",
        ],
    }

    json_path = out_dir / "r3_schema_audit.json"
    md_path = out_dir / "R3_SCHEMA_AUDIT.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(build_markdown(result), encoding="utf-8")

    print(f"R3-B result: {result['r3b_result']}")
    print(f"Wrote: {json_path}")
    print(f"Wrote: {md_path}")
    return 0 if r3b_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())

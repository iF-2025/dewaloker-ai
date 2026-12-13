from __future__ import annotations

import re
from datetime import date

from dewaloker_ai.extraction import DESTINATION, FIELDS, Extraction, FieldName
from dewaloker_ai.schemas.validation import (
    JobDraftInput,
    NormalizedJobDraft,
    ValidationIssue,
    ValidationResult,
)

REQUIRED_FIELDS: tuple[FieldName, ...] = FIELDS

FIELD_LABELS: dict[FieldName, str] = {
    "position": "posisi",
    "company": "perusahaan",
    "location": "lokasi",
    "requirements": "persyaratan",
    "deadline": "tenggat",
    "application": "cara melamar",
}

PLACEHOLDER_VALUES: set[str] = {
    "-",
    "--",
    "n/a",
    "na",
    "null",
    "none",
    "kosong",
    "tidak ada",
    "belum ada",
    "t/a",
}

INDONESIAN_MONTHS: dict[str, int] = {
    "januari": 1,
    "jan": 1,
    "februari": 2,
    "pebruari": 2,
    "feb": 2,
    "peb": 2,
    "maret": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "mei": 5,
    "may": 5,
    "juni": 6,
    "jun": 6,
    "juli": 7,
    "jul": 7,
    "agustus": 8,
    "agu": 8,
    "agt": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "oktober": 10,
    "okt": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "nop": 11,
    "desember": 12,
    "des": 12,
    "dec": 12,
}

ISO_DATE_REGEX = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")
DMY_DATE_REGEX = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$")
TEXT_DATE_REGEX = re.compile(r"^(\d{1,2})\s+([a-zA-Z]+)\.?\s+(\d{4})$")

EMAIL_REGEX = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
URL_REGEX = re.compile(
    r"(?:https?://|www\.)\S+|\b(?:bit\.ly|s\.id|forms\.gle|linktr\.ee|tinyurl\.com|wa\.me)/\S+",
    re.IGNORECASE,
)
PHONE_REGEX = re.compile(r"(?<!\d)(?:\+?62|0)[\s.-]?8\d(?:[\s.-]?\d){7,11}(?!\d)")
ADDRESS_REGEX = re.compile(
    r"\b(?:jl\.?|jalan|gedung|ruko|komplek|perkantoran|kantor)\s+[a-zA-Z0-9][a-zA-Z0-9\s.,/-]{2,}",
    re.IGNORECASE,
)
SOCIAL_HANDLE_REGEX = re.compile(
    r"(?:\b(?:instagram|ig|linkedin|telegram|line)\b.*(?<!\S)@[a-zA-Z0-9._]{2,}"
    r"|(?<!\S)@[a-zA-Z0-9._]{2,}.*\b(?:instagram|ig|linkedin|telegram|line)\b)",
    re.IGNORECASE,
)


def clean_text(value: str | None, *, preserve_newlines: bool = False) -> str:
    """Normalisasi spasi dan ubah nilai kosong atau placeholder menjadi string kosong."""
    if value is None:
        return ""

    if preserve_newlines:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.splitlines()]
        cleaned = "\n".join(line for line in lines if line)
    else:
        cleaned = re.sub(r"\s+", " ", value).strip()

    if not cleaned or cleaned.lower() in PLACEHOLDER_VALUES:
        return ""

    return cleaned


def parse_and_normalize_date(raw_date: str) -> str | None:
    """Parse tanggal format Indonesia atau numerik dan normalkan ke YYYY-MM-DD."""
    text = re.sub(r"\s+", " ", raw_date).strip()

    year: int
    month: int
    day: int

    if match := ISO_DATE_REGEX.match(text):
        year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    elif match := DMY_DATE_REGEX.match(text):
        day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    elif match := TEXT_DATE_REGEX.match(text):
        day = int(match.group(1))
        month_name = match.group(2).lower()
        year = int(match.group(3))
        if month_name not in INDONESIAN_MONTHS:
            return None
        month = INDONESIAN_MONTHS[month_name]
    else:
        return None

    if not (2000 <= year <= 2100):
        return None

    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def has_clear_application_destination(text: str) -> bool:
    """Pastikan cara melamar memuat tujuan konkret (email, link, WA, alamat, atau akun)."""
    return any(
        pattern.search(text) is not None
        for pattern in (
            DESTINATION,
            EMAIL_REGEX,
            URL_REGEX,
            PHONE_REGEX,
            ADDRESS_REGEX,
            SOCIAL_HANDLE_REGEX,
        )
    )


def validate_job_draft(
    draft: JobDraftInput,
    required_fields: tuple[FieldName, ...] = REQUIRED_FIELDS,
) -> ValidationResult:
    """Validasi kelengkapan 6 kolom, bukti sumber, format tanggal, dan cara melamar."""
    issues: list[ValidationIssue] = []
    missing_required_fields: list[FieldName] = []

    normalized_values: dict[FieldName, str] = {
        "position": clean_text(draft.position),
        "company": clean_text(draft.company),
        "location": clean_text(draft.location),
        "requirements": clean_text(draft.requirements, preserve_newlines=True),
        "deadline": clean_text(draft.deadline),
        "application": clean_text(draft.application, preserve_newlines=True),
    }

    if draft.sources is not None:
        for field_name in FIELDS:
            value = normalized_values[field_name]
            snippet = clean_text(draft.sources.get(field_name))
            if value and not snippet:
                normalized_values[field_name] = ""
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="UNSUPPORTED_BY_SOURCE",
                        message=(
                            f"Kolom '{FIELD_LABELS[field_name]}' dikosongkan karena "
                            "tidak memiliki bukti sumber."
                        ),
                    )
                )

    for field_name in required_fields:
        if not normalized_values[field_name]:
            missing_required_fields.append(field_name)
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="MISSING_REQUIRED",
                    message=f"Kolom wajib '{FIELD_LABELS[field_name]}' belum terisi.",
                )
            )

    deadline_value = normalized_values["deadline"]
    if deadline_value:
        normalized_date = parse_and_normalize_date(deadline_value)
        if normalized_date is None:
            issues.append(
                ValidationIssue(
                    field="deadline",
                    code="INVALID_DATE_FORMAT",
                    message=(
                        "Format tanggal pada kolom 'tenggat' tidak valid. "
                        "Gunakan format seperti '20 Desember 2026', '20/12/2026', atau '2026-12-20'"
                    ),
                )
            )
        else:
            normalized_values["deadline"] = normalized_date

    application_value = normalized_values["application"]
    if application_value and not has_clear_application_destination(application_value):
        issues.append(
            ValidationIssue(
                field="application",
                code="UNCLEAR_APPLICATION_METHOD",
                message=(
                    "Kolom 'cara melamar' belum memuat tujuan yang jelas "
                    "(email, tautan pendaftaran, nomor WhatsApp, atau alamat lengkap)."
                ),
            )
        )

    is_valid = not any(issue.severity == "error" for issue in issues)

    return ValidationResult(
        is_valid=is_valid,
        can_approve=is_valid,
        missing_required_fields=missing_required_fields,
        issues=issues,
        normalized_draft=NormalizedJobDraft(
            position=normalized_values["position"],
            company=normalized_values["company"],
            location=normalized_values["location"],
            requirements=normalized_values["requirements"],
            deadline=normalized_values["deadline"],
            application=normalized_values["application"],
        ),
    )


def validate_extraction(extraction: Extraction) -> ValidationResult:
    """Validasi langsung objek Extraction yang dihasilkan extraction.extract()."""
    draft = JobDraftInput(
        position=extraction.fields["position"].value,
        company=extraction.fields["company"].value,
        location=extraction.fields["location"].value,
        requirements=extraction.fields["requirements"].value,
        deadline=extraction.fields["deadline"].value,
        application=extraction.fields["application"].value,
        sources={field: extraction.fields[field].source for field in FIELDS},
    )
    return validate_job_draft(draft)

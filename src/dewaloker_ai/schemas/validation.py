from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr

from dewaloker_ai.extraction import FieldName


class JobDraftInput(BaseModel):
    """Skema input draf lowongan 6 kolom hasil ekstraksi atau koreksi admin."""

    model_config = ConfigDict(extra="forbid")

    position: StrictStr | None = None
    company: StrictStr | None = None
    location: StrictStr | None = None
    requirements: StrictStr | None = None
    deadline: StrictStr | None = None
    application: StrictStr | None = None
    sources: dict[FieldName, StrictStr | None] | None = Field(
        default=None,
        description="Opsional: cuplikan teks sumber per kolom untuk mencegah isian tanpa bukti.",
    )


class NormalizedJobDraft(BaseModel):
    """Draf lowongan yang sudah dibersihkan dan dinormalisasi."""

    model_config = ConfigDict(extra="forbid")

    position: str = ""
    company: str = ""
    location: str = ""
    requirements: str = ""
    deadline: str = ""
    application: str = ""


class ValidationIssue(BaseModel):
    """Detail satu temuan masalah pada kolom tertentu."""

    field: FieldName
    code: Literal[
        "MISSING_REQUIRED",
        "UNSUPPORTED_BY_SOURCE",
        "INVALID_DATE_FORMAT",
        "UNCLEAR_APPLICATION_METHOD",
    ]
    message: str
    severity: Literal["error", "warning"] = "error"


class ValidationResult(BaseModel):
    """Hasil akhir validasi kelengkapan dan format sebelum persetujuan."""

    is_valid: bool
    can_approve: bool
    missing_required_fields: list[FieldName]
    issues: list[ValidationIssue]
    normalized_draft: NormalizedJobDraft

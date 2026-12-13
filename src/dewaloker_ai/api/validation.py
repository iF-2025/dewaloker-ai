from __future__ import annotations

from fastapi import APIRouter

from dewaloker_ai.schemas.validation import JobDraftInput, ValidationResult
from dewaloker_ai.validation import validate_job_draft

router = APIRouter(prefix="/api/v1", tags=["validation"])


@router.post("/validate", response_model=ValidationResult)
def validate_draft_endpoint(payload: JobDraftInput) -> ValidationResult:
    """Validasi kelengkapan dan format draf lowongan sebelum disetujui admin."""
    return validate_job_draft(payload)

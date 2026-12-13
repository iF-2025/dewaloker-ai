from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from dewaloker_ai.extraction import FIELDS, FieldName, development_data, extract
from dewaloker_ai.main import create_app
from dewaloker_ai.schemas.validation import JobDraftInput
from dewaloker_ai.validation import validate_extraction, validate_job_draft


def _valid_payload() -> dict[str, str]:
    return {
        "position": "  Backend Engineer  ",
        "company": "PT Dewa Teknologi",
        "location": "Surabaya, Jawa Timur",
        "requirements": "Minimal S1 Informatika\nMenguasai Python dan FastAPI",
        "deadline": "20 Desember 2026",
        "application": "Kirim CV ke hrd@dewateknologi.example sebelum batas waktu.",
    }


def test_valid_draft_passes_and_normalizes_date() -> None:
    result = validate_job_draft(JobDraftInput.model_validate(_valid_payload()))

    assert result.is_valid is True
    assert result.can_approve is True
    assert result.missing_required_fields == []
    assert result.issues == []
    assert result.normalized_draft.position == "Backend Engineer"
    assert result.normalized_draft.deadline == "2026-12-20"


@pytest.mark.parametrize("field_name", FIELDS)
def test_missing_each_required_field_blocks_approval(field_name: FieldName) -> None:
    payload = _valid_payload()
    payload[field_name] = ""

    result = validate_job_draft(JobDraftInput.model_validate(payload))

    assert result.is_valid is False
    assert result.can_approve is False
    assert field_name in result.missing_required_fields
    assert any(
        issue.field == field_name and issue.code == "MISSING_REQUIRED" for issue in result.issues
    )


@pytest.mark.parametrize("placeholder", ["-", "N/A", "kosong", "   "])
def test_placeholder_treated_as_missing(placeholder: str) -> None:
    payload = _valid_payload()
    payload["location"] = placeholder

    result = validate_job_draft(JobDraftInput.model_validate(payload))

    assert result.can_approve is False
    assert "location" in result.missing_required_fields
    assert result.normalized_draft.location == ""


@pytest.mark.parametrize(
    ("raw_date", "expected_iso"),
    [
        ("2026-12-20", "2026-12-20"),
        ("08/01/2027", "2027-01-08"),
        ("12 Desember 2026", "2026-12-12"),
        ("15 Agt 2026", "2026-08-15"),
    ],
)
def test_valid_date_formats_normalize_to_iso(raw_date: str, expected_iso: str) -> None:
    payload = _valid_payload()
    payload["deadline"] = raw_date

    result = validate_job_draft(JobDraftInput.model_validate(payload))

    assert result.can_approve is True
    assert result.normalized_draft.deadline == expected_iso


@pytest.mark.parametrize(
    "invalid_date",
    ["31 Februari 2026", "32/12/2026", "2026-13-10", "secepatnya", "minggu depan"],
)
def test_invalid_date_rejected(invalid_date: str) -> None:
    payload = _valid_payload()
    payload["deadline"] = invalid_date

    result = validate_job_draft(JobDraftInput.model_validate(payload))

    assert result.can_approve is False
    assert any(
        issue.field == "deadline" and issue.code == "INVALID_DATE_FORMAT" for issue in result.issues
    )


@pytest.mark.parametrize(
    "clear_method",
    [
        "Isi formulir https://paginusa.example/gudang",
        "Kirim CV ke kurir@sakureka.example",
        "Hubungi WhatsApp 0812-3456-7890",
        "Antar langsung ke Jl. Ahmad Yani No. 12, Surabaya",
        "DM Instagram @dewaloker.id dengan melampirkan CV",
    ],
)
def test_clear_application_methods_accepted(clear_method: str) -> None:
    payload = _valid_payload()
    payload["application"] = clear_method

    result = validate_job_draft(JobDraftInput.model_validate(payload))

    assert result.can_approve is True


@pytest.mark.parametrize(
    "vague_method",
    ["Kirim CV segera", "Hubungi HRD kami", "Daftar sekarang juga"],
)
def test_unclear_application_method_flagged(vague_method: str) -> None:
    payload = _valid_payload()
    payload["application"] = vague_method

    result = validate_job_draft(JobDraftInput.model_validate(payload))

    assert result.can_approve is False
    assert any(
        issue.field == "application" and issue.code == "UNCLEAR_APPLICATION_METHOD"
        for issue in result.issues
    )


def test_field_without_source_evidence_is_cleared() -> None:
    payload: dict[str, object] = dict(_valid_payload())
    sources: dict[str, str] = {field: f"cuplikan {field}" for field in FIELDS}
    sources["location"] = ""
    payload["sources"] = sources

    result = validate_job_draft(JobDraftInput.model_validate(payload))

    assert result.can_approve is False
    assert result.normalized_draft.location == ""
    assert "location" in result.missing_required_fields
    assert any(
        issue.field == "location" and issue.code == "UNSUPPORTED_BY_SOURCE"
        for issue in result.issues
    )


def test_schema_rejects_unexpected_fields_and_wrong_types() -> None:
    extra_payload: dict[str, object] = dict(_valid_payload())
    extra_payload["kolom_liar"] = "hasil halusinasi AI"

    with pytest.raises(ValidationError):
        JobDraftInput.model_validate(extra_payload)

    bad_type_payload: dict[str, object] = dict(_valid_payload())
    bad_type_payload["position"] = 12345

    with pytest.raises(ValidationError):
        JobDraftInput.model_validate(bad_type_payload)


def test_development_dataset_missing_fields_detected_100_percent() -> None:
    expected_missing: dict[str, list[FieldName]] = {
        "dev-03": ["deadline"],
        "dev-05": ["application"],
        "dev-07": ["requirements"],
        "dev-09": ["location"],
    }

    for record in development_data():
        result = validate_job_draft(JobDraftInput.model_validate(record["gold"]))
        expected = expected_missing.get(record["id"], [])
        assert result.missing_required_fields == expected
        assert result.can_approve is (len(expected) == 0)


def test_validate_extraction_integration() -> None:
    text = "\n".join(
        [
            "Posisi: Kurir Sepeda",
            "Perusahaan: PT Saku Reka",
            "Lokasi: Depok",
            "Syarat: SIM C aktif",
            "Tenggat: 12 Desember 2026",
            "Cara melamar: Kirim CV ke kurir@sakureka.example",
        ]
    )
    extracted = extract(text, mode="rules")
    result = validate_extraction(extracted)

    assert result.can_approve is True
    assert result.normalized_draft.deadline == "2026-12-12"


def test_validation_endpoint_contract() -> None:
    with TestClient(create_app()) as client:
        ok_resp = client.post("/api/v1/validate", json=_valid_payload())
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["can_approve"] is True
        assert body["normalized_draft"]["deadline"] == "2026-12-20"

        bad_schema_payload = _valid_payload()
        bad_schema_payload["extra_field"] = "invalid"
        err_resp = client.post("/api/v1/validate", json=bad_schema_payload)
        assert err_resp.status_code == 422

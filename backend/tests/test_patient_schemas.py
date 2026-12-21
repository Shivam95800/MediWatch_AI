"""Unit tests for Patient Pydantic v2 validation schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.patient import ContactInfo, PatientCreate, PatientUpdate, SexEnum


def test_patient_create_normalizes_code_and_defaults_synthetic() -> None:
    patient = PatientCreate(
        patient_code="  demo-001  ",
        full_name="  Alex Morgan ",
        age=64,
        sex=SexEnum.FEMALE,
        contact=ContactInfo(name="Sam", phone="+1 (555) 123-4567"),
    )
    assert patient.patient_code == "DEMO-001"
    assert patient.full_name == "Alex Morgan"
    assert patient.is_synthetic is True
    assert patient.ward == "Demo-ICU-A"


@pytest.mark.parametrize("bad_age", [-1, 131, 250])
def test_patient_create_rejects_out_of_range_age(bad_age: int) -> None:
    with pytest.raises(ValidationError):
        PatientCreate(patient_code="DEMO-002", full_name="Test User", age=bad_age, sex=SexEnum.MALE)


@pytest.mark.parametrize("bad_code", ["ab", "-DEMO", "DEMO@1", "DEMO 1", "A" * 33])
def test_patient_create_rejects_invalid_patient_code(bad_code: str) -> None:
    with pytest.raises(ValidationError):
        PatientCreate(patient_code=bad_code, full_name="Test User", age=40, sex=SexEnum.OTHER)


def test_patient_create_rejects_invalid_sex_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        PatientCreate(patient_code="DEMO-003", full_name="Test User", age=40, sex="INVALID")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        PatientCreate(
            patient_code="DEMO-003",
            full_name="Test User",
            age=40,
            sex=SexEnum.UNKNOWN,
            unexpected_field="nope",  # type: ignore[call-arg]
        )


@pytest.mark.parametrize("bad_phone", ["123", "abc-def-ghij", "555-CALL-NOW"])
def test_contact_rejects_invalid_phone(bad_phone: str) -> None:
    with pytest.raises(ValidationError):
        ContactInfo(name="Helper", phone=bad_phone)


def test_patient_update_requires_at_least_one_field() -> None:
    with pytest.raises(ValidationError):
        PatientUpdate()

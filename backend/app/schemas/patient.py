"""Pydantic v2 schemas for patient registration and management (CRUD)."""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PATIENT_CODE_RE = re.compile(r"^[A-Z0-9][A-Z0-9_-]{2,31}$")
_PHONE_RE = re.compile(r"^[0-9+()\-\s]{7,20}$")


class SexEnum(StrEnum):
    """Allowed demographic sex values."""

    FEMALE = "F"
    MALE = "M"
    OTHER = "O"
    UNKNOWN = "U"


class PatientStatusEnum(StrEnum):
    """Lifecycle status for a patient record."""

    ACTIVE = "active"
    DISCHARGED = "discharged"
    ARCHIVED = "archived"


class ContactInfo(BaseModel):
    """Emergency or demo contact information."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=100)
    phone: str | None = Field(default=None, max_length=20)
    relationship: str | None = Field(default=None, max_length=50)

    @field_validator("phone")
    @classmethod
    def validate_phone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _PHONE_RE.match(value):
            raise ValueError("Phone must be 7-20 chars using digits, spaces, +, -, or parentheses.")
        return value


class PatientBase(BaseModel):
    """Shared patient fields with strict demographic validation."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    full_name: str = Field(min_length=2, max_length=120)
    age: int = Field(ge=0, le=130, description="Patient age in completed years (0-130).")
    sex: SexEnum
    ward: str = Field(default="Demo-ICU-A", min_length=1, max_length=60)
    bed: str | None = Field(default=None, min_length=1, max_length=20)
    contact: ContactInfo | None = None
    baseline_notes: str | None = Field(default=None, max_length=500)
    is_synthetic: bool = Field(
        default=True,
        description="Marks fictional demo records. Do NOT enter real patient PHI.",
    )


class PatientCreate(PatientBase):
    """Payload to register a new patient."""

    patient_code: str = Field(
        min_length=3,
        max_length=32,
        description="Unique external/demo identifier (3-32 chars: A-Z, 0-9, -, _).",
    )

    @field_validator("patient_code", mode="before")
    @classmethod
    def normalize_patient_code(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("patient_code")
    @classmethod
    def validate_patient_code(cls, value: str) -> str:
        if not _PATIENT_CODE_RE.match(value):
            raise ValueError(
                "patient_code must start with a letter/digit and contain only A-Z, 0-9, '-', '_'."
            )
        return value


class PatientUpdate(BaseModel):
    """Payload for partial patient updates (PATCH)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    age: int | None = Field(default=None, ge=0, le=130)
    sex: SexEnum | None = None
    ward: str | None = Field(default=None, min_length=1, max_length=60)
    bed: str | None = Field(default=None, min_length=1, max_length=20)
    contact: ContactInfo | None = None
    baseline_notes: str | None = Field(default=None, max_length=500)
    status: PatientStatusEnum | None = None

    @model_validator(mode="after")
    def require_at_least_one_field(self) -> PatientUpdate:
        if not self.model_dump(exclude_unset=True):
            raise ValueError("At least one field must be provided for update.")
        return self


class PatientResponse(PatientBase):
    """Serialized patient record returned by the API."""

    id: str
    patient_code: str
    status: PatientStatusEnum = PatientStatusEnum.ACTIVE
    created_at: datetime
    updated_at: datetime

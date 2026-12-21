"""Pydantic v2 schemas for physiological vitals ingestion, history, and streaming."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import DISCLAIMER


class DataSourceEnum(StrEnum):
    """Explicit provenance tag required on every vital reading."""

    SIMULATED = "simulated"
    MANUAL = "manual"


class ScenarioEnum(StrEnum):
    """Supported synthetic simulator scenarios."""

    STABLE = "stable"
    GRADUAL_DETERIORATION = "gradual_deterioration"
    SUDDEN_EVENT = "sudden_event"


VITAL_FIELDS: tuple[str, ...] = ("hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp")


class VitalReadingCreate(BaseModel):
    """Validated vital-sign reading payload with strict physiological bounds."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(min_length=1, max_length=64)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data_source: DataSourceEnum = DataSourceEnum.SIMULATED
    scenario: ScenarioEnum | None = None

    hr: float | None = Field(default=None, ge=20.0, le=250.0, description="Heart rate (bpm)")
    spo2: float | None = Field(default=None, ge=50.0, le=100.0, description="SpO2 (%)")
    temp_c: float | None = Field(
        default=None, ge=30.0, le=44.0, description="Body temperature (Celsius)"
    )
    rr: float | None = Field(
        default=None, ge=4.0, le=70.0, description="Respiratory rate (breaths/min)"
    )
    sys_bp: float | None = Field(
        default=None, ge=40.0, le=300.0, description="Systolic blood pressure (mmHg)"
    )
    dias_bp: float | None = Field(
        default=None, ge=20.0, le=200.0, description="Diastolic blood pressure (mmHg)"
    )

    @model_validator(mode="after")
    def validate_physiology(self) -> VitalReadingCreate:
        if all(getattr(self, field) is None for field in VITAL_FIELDS):
            raise ValueError("At least one vital measurement must be provided.")
        if self.sys_bp is not None and self.dias_bp is not None and self.dias_bp >= self.sys_bp:
            raise ValueError("dias_bp must be strictly less than sys_bp.")
        return self

    @property
    def map_mmhg(self) -> float | None:
        """Compute Mean Arterial Pressure when both systolic and diastolic BP are present."""
        if self.sys_bp is None or self.dias_bp is None:
            return None
        return round((self.sys_bp + 2.0 * self.dias_bp) / 3.0, 1)

    @property
    def missing_fields(self) -> list[str]:
        """List vital fields that were omitted or null in this reading."""
        return [field for field in VITAL_FIELDS if getattr(self, field) is None]


class VitalReadingResponse(BaseModel):
    """Serialized vital-sign reading returned by REST and WebSocket APIs."""

    patient_id: str
    patient_code: str
    timestamp: datetime
    data_source: DataSourceEnum
    scenario: ScenarioEnum | None = None
    hr: float | None = None
    spo2: float | None = None
    temp_c: float | None = None
    rr: float | None = None
    sys_bp: float | None = None
    dias_bp: float | None = None
    map_mmhg: float | None = None
    missing_fields: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


class VitalBatchCreate(BaseModel):
    """Batch ingestion payload (replay/backfill)."""

    model_config = ConfigDict(extra="forbid")

    readings: list[VitalReadingCreate] = Field(min_length=1, max_length=200)


class VitalBatchResponse(BaseModel):
    """Summary returned after batch vitals ingestion."""

    accepted: int = Field(ge=0)
    rejected: int = Field(ge=0)
    items: list[VitalReadingResponse] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


class WebSocketEnvelope(BaseModel):
    """Standard JSON frame format for all WebSocket broadcasts."""

    event: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    data_source: DataSourceEnum = DataSourceEnum.SIMULATED
    disclaimer: str = DISCLAIMER
    payload: dict[str, Any] = Field(default_factory=dict)

"""Pydantic v2 schemas for patient history summaries and report exports."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.core.config import DISCLAIMER


class VitalStatSummary(BaseModel):
    """Descriptive statistics computed across the selected reporting window."""

    vital: str
    count: int = Field(ge=0)
    min: float | None = None
    mean: float | None = None
    max: float | None = None
    p95: float | None = None


class PatientReportSummary(BaseModel):
    """Aggregated patient history report with explicit provenance and disclaimer."""

    generated_at: datetime
    patient_id: str
    patient_code: str
    patient_name: str
    window_start: datetime | None = None
    window_end: datetime | None = None
    data_source: str = "simulated"
    total_readings: int = Field(ge=0)
    vital_stats: list[VitalStatSummary] = Field(default_factory=list)
    prediction_count: int = Field(ge=0)
    anomaly_count: int = Field(ge=0)
    alert_counts_by_severity: dict[str, int] = Field(default_factory=dict)
    model_versions_used: list[str] = Field(default_factory=list)
    vitals: list[dict[str, Any]] = Field(default_factory=list)
    predictions: list[dict[str, Any]] = Field(default_factory=list)
    anomalies: list[dict[str, Any]] = Field(default_factory=list)
    alerts: list[dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER

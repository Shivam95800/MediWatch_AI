"""Pydantic v2 schema for Isolation Forest anomaly detection responses."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.core.config import DISCLAIMER


class AnomalyResponse(BaseModel):
    """Persisted or freshly computed multivariate anomaly flag."""

    id: str | None = None
    patient_id: str
    timestamp: datetime
    data_source: str = "simulated"
    model_name: str
    model_version: str
    anomaly_score: float
    is_anomaly: bool
    decision_threshold: float
    contributing_vitals: list[str] = Field(default_factory=list)
    deviation_method: str = "heuristic_z_deviation"
    disclaimer: str = DISCLAIMER

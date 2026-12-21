"""Pydantic v2 schemas for model registry transparency and predictions."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import DISCLAIMER


class ModelInfoResponse(BaseModel):
    """Status and evaluation metadata exposed by `GET /api/v1/models`."""

    model_name: str
    task: str
    status: Literal["loaded", "unavailable", "error"]
    version: str | None = None
    framework: str | None = None
    training_dataset: str | None = None
    alert_threshold: float | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None
    disclaimer: str = DISCLAIMER


class FeatureContributionResponse(BaseModel):
    """Single top contributor explaining a real prediction."""

    feature: str
    value: float | None = None
    impact: float


class PredictionExplanation(BaseModel):
    """Optional structured explanation accompanying a prediction."""

    method: str
    top_contributors: list[FeatureContributionResponse] = Field(default_factory=list)


class PredictionResponse(BaseModel):
    """Persisted or freshly computed model prediction."""

    id: str | None = None
    patient_id: str
    timestamp: datetime
    data_source: str = "simulated"
    model_name: str
    model_version: str
    window_start: datetime
    window_end: datetime
    window_readings: int = Field(ge=1)
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_band: Literal["low", "watch", "elevated", "high"]
    threshold_used: float
    explanation: PredictionExplanation | None = None
    disclaimer: str = DISCLAIMER

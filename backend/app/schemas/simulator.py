"""Pydantic v2 schemas for the optional in-app simulator control API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DISCLAIMER
from app.schemas.vitals import ScenarioEnum


class SimulatorControlRequest(BaseModel):
    """Start, stop, or switch scenario for a patient's simulated vitals stream."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str = Field(min_length=1, max_length=64)
    action: Literal["start", "stop", "switch"]
    scenario: ScenarioEnum = ScenarioEnum.STABLE
    interval_seconds: float = Field(default=2.0, ge=0.5, le=30.0)
    total_steps: int = Field(default=120, ge=1, le=1000)
    seed: int | None = None


class SimulatorSessionStatus(BaseModel):
    """Live state of a single patient's background simulation task."""

    patient_id: str
    running: bool
    scenario: ScenarioEnum
    interval_seconds: float
    ticks_emitted: int
    total_steps: int
    data_source: Literal["simulated"] = "simulated"
    started_at: datetime


class SimulatorStatusResponse(BaseModel):
    """Current simulator feature-flag state and active sessions."""

    enabled: bool
    sessions: list[SimulatorSessionStatus] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER

"""Pydantic v2 schemas for multi-source alerts and acknowledgement lifecycle."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import DISCLAIMER


class AlertSeverityEnum(StrEnum):
    """Alert urgency tiers."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertSourceTypeEnum(StrEnum):
    """Transparent origin of an alert trigger."""

    RULE = "rule"
    ANOMALY = "anomaly"
    MODEL_RISK = "model_risk"


class AlertStatusEnum(StrEnum):
    """Alert acknowledgement and resolution lifecycle."""

    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


class AlertAcknowledgeRequest(BaseModel):
    """Payload to acknowledge an open alert."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    acknowledged_by: str = Field(min_length=1, max_length=100)
    note: str | None = Field(default=None, max_length=300)


class AlertResolveRequest(BaseModel):
    """Payload to resolve an alert."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    resolved_by: str = Field(min_length=1, max_length=100)
    note: str | None = Field(default=None, max_length=300)


class AlertResponse(BaseModel):
    """Serialized alert record returned by REST and WebSocket APIs."""

    id: str
    patient_id: str
    patient_code: str
    data_source: str = "simulated"
    dedupe_key: str
    source_type: AlertSourceTypeEnum
    rule_or_model: str
    severity: AlertSeverityEnum
    message: str
    trigger_value: float | None = None
    threshold: float | None = None
    status: AlertStatusEnum = AlertStatusEnum.OPEN
    occurrence_count: int = Field(default=1, ge=1)
    triggered_at: datetime
    last_seen_at: datetime
    acknowledged_by: str | None = None
    acknowledged_at: datetime | None = None
    acknowledge_note: str | None = None
    resolved_by: str | None = None
    resolved_at: datetime | None = None
    resolve_note: str | None = None
    disclaimer: str = DISCLAIMER

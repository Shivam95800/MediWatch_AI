"""REST endpoints for listing, acknowledging, and resolving alerts."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.v1.dependencies import get_alert_service, require_auth_if_enabled
from app.schemas.alert import (
    AlertAcknowledgeRequest,
    AlertResolveRequest,
    AlertResponse,
    AlertSeverityEnum,
    AlertStatusEnum,
)
from app.schemas.common import ErrorEnvelope
from app.services.alert_service import AlertService

router = APIRouter(prefix="/alerts", tags=["alerts"])


@router.get("", response_model=list[AlertResponse])
async def list_alerts(
    patient_id: str | None = Query(default=None),
    severity: AlertSeverityEnum | None = Query(default=None),
    status: AlertStatusEnum | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    service: AlertService = Depends(get_alert_service),
) -> list[AlertResponse]:
    """List alerts across all patients with optional filtering."""
    return await service.list_alerts(
        patient_id=patient_id,
        severity=severity,
        status=status,
        limit=limit,
    )


@router.post(
    "/{alert_id}/acknowledge",
    response_model=AlertResponse,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid alert_id"},
        404: {"model": ErrorEnvelope, "description": "Alert not found"},
    },
)
async def acknowledge_alert(
    alert_id: str,
    payload: AlertAcknowledgeRequest,
    service: AlertService = Depends(get_alert_service),
    _user: dict | None = Depends(require_auth_if_enabled),
) -> AlertResponse:
    """Acknowledge an open alert and broadcast the update over WebSocket."""
    return await service.acknowledge_alert(alert_id, payload)


@router.post(
    "/{alert_id}/resolve",
    response_model=AlertResponse,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid alert_id"},
        404: {"model": ErrorEnvelope, "description": "Alert not found"},
    },
)
async def resolve_alert(
    alert_id: str,
    payload: AlertResolveRequest,
    service: AlertService = Depends(get_alert_service),
    _user: dict | None = Depends(require_auth_if_enabled),
) -> AlertResponse:
    """Manually resolve an alert and broadcast the update over WebSocket."""
    return await service.resolve_alert(alert_id, payload)

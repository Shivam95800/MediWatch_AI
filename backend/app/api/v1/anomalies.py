"""REST endpoints for Isolation Forest anomaly detection and history."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query

from app.api.v1.dependencies import get_inference_service
from app.schemas.anomaly import AnomalyResponse
from app.schemas.common import ErrorEnvelope
from app.services.inference_service import InferenceService

router = APIRouter(tags=["anomalies"])


@router.post(
    "/patients/{patient_id}/anomaly",
    response_model=AnomalyResponse,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id or no vitals available"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
        503: {"model": ErrorEnvelope, "description": "Isolation Forest artifact not available"},
    },
)
async def detect_patient_anomaly(
    patient_id: str,
    service: InferenceService = Depends(get_inference_service),
) -> AnomalyResponse:
    """Score the patient's latest vitals window using the loaded Isolation Forest model."""
    return await service.detect_anomaly(patient_id)


@router.get(
    "/patients/{patient_id}/anomalies",
    response_model=list[AnomalyResponse],
    responses={
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
        503: {"model": ErrorEnvelope, "description": "Isolation Forest artifact not available"},
    },
)
async def list_patient_anomalies(
    patient_id: str,
    only_flagged: bool = Query(default=False),
    start: datetime | None = Query(default=None, alias="from"),
    end: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=100, ge=1, le=500),
    service: InferenceService = Depends(get_inference_service),
) -> list[AnomalyResponse]:
    """Fetch persisted historical anomaly scores for a patient."""
    return await service.list_anomalies(
        patient_id,
        only_flagged=only_flagged,
        start=start,
        end=end,
        limit=limit,
    )

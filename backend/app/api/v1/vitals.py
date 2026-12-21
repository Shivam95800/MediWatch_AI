"""REST endpoints for vital-sign ingestion and time-series history."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query, status

from app.api.v1.dependencies import get_vitals_service
from app.schemas.common import ErrorEnvelope
from app.schemas.vitals import (
    VitalBatchCreate,
    VitalBatchResponse,
    VitalReadingCreate,
    VitalReadingResponse,
)
from app.services.vitals_service import VitalsService

router = APIRouter(tags=["vitals"])


@router.post(
    "/vitals",
    response_model=VitalReadingResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
        422: {"model": ErrorEnvelope, "description": "Physiological range or schema error"},
    },
)
async def ingest_vital(
    payload: VitalReadingCreate,
    service: VitalsService = Depends(get_vitals_service),
) -> VitalReadingResponse:
    """Ingest a single validated vital reading and stream it over WebSocket."""
    return await service.ingest_reading(payload)


@router.post(
    "/vitals/batch",
    response_model=VitalBatchResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        422: {"model": ErrorEnvelope, "description": "Validation error"},
    },
)
async def ingest_vitals_batch(
    payload: VitalBatchCreate,
    service: VitalsService = Depends(get_vitals_service),
) -> VitalBatchResponse:
    """Ingest a batch of vital readings (max 200 per call)."""
    return await service.ingest_batch(payload)


@router.get(
    "/patients/{patient_id}/vitals",
    response_model=list[VitalReadingResponse],
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
    },
)
async def get_patient_vitals(
    patient_id: str,
    start: datetime | None = Query(default=None, alias="from"),
    end: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=200, ge=1, le=2000),
    service: VitalsService = Depends(get_vitals_service),
) -> list[VitalReadingResponse]:
    """Retrieve chronological vital-sign history for a patient."""
    return await service.get_patient_vitals(patient_id, start=start, end=end, limit=limit)

"""REST endpoints for model registry status and real ML/DL predictions."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query

from app.api.v1.dependencies import get_inference_service
from app.schemas.common import ErrorEnvelope
from app.schemas.prediction import ModelInfoResponse, PredictionResponse
from app.services.inference_service import InferenceService

router = APIRouter(tags=["predictions"])


@router.get("/models", response_model=list[ModelInfoResponse])
async def list_models(
    service: InferenceService = Depends(get_inference_service),
) -> list[ModelInfoResponse]:
    """List all registered models and their real artifact status (never fake)."""
    return service.list_models()


@router.post(
    "/patients/{patient_id}/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id or no vitals available"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
        503: {"model": ErrorEnvelope, "description": "Model artifact not available"},
    },
)
async def predict_patient_outcome(
    patient_id: str,
    model_name: str = Query(default="xgboost_outcome"),
    window_limit: int = Query(default=120, ge=1, le=500),
    service: InferenceService = Depends(get_inference_service),
) -> PredictionResponse:
    """Run real inference from a loaded trained artifact on the patient's latest window."""
    return await service.predict_outcome(
        patient_id,
        model_name=model_name,
        window_limit=window_limit,
    )


@router.get(
    "/patients/{patient_id}/predictions",
    response_model=list[PredictionResponse],
    responses={
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
        503: {"model": ErrorEnvelope, "description": "Requested model unavailable"},
    },
)
async def list_patient_predictions(
    patient_id: str,
    model: str | None = Query(default=None),
    start: datetime | None = Query(default=None, alias="from"),
    end: datetime | None = Query(default=None, alias="to"),
    limit: int = Query(default=100, ge=1, le=500),
    service: InferenceService = Depends(get_inference_service),
) -> list[PredictionResponse]:
    """Fetch persisted historical predictions for a patient."""
    return await service.list_predictions(
        patient_id,
        model_name=model,
        start=start,
        end=end,
        limit=limit,
    )

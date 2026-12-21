"""Patient registration and management (CRUD) endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status

from app.api.v1.dependencies import get_patient_service, require_auth_if_enabled
from app.schemas.common import ErrorEnvelope, PaginatedResponse
from app.schemas.patient import PatientCreate, PatientResponse, PatientStatusEnum, PatientUpdate
from app.services.patient_service import PatientService

router = APIRouter(prefix="/patients", tags=["patients"])


@router.post(
    "",
    response_model=PatientResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        409: {"model": ErrorEnvelope, "description": "Duplicate patient_code"},
        422: {"model": ErrorEnvelope, "description": "Validation error"},
    },
)
async def create_patient(
    payload: PatientCreate,
    service: PatientService = Depends(get_patient_service),
    _user: dict | None = Depends(require_auth_if_enabled),
) -> PatientResponse:
    """Register a new (synthetic/demo) patient record."""
    return await service.create_patient(payload)


@router.get(
    "",
    response_model=PaginatedResponse[PatientResponse],
)
async def list_patients(
    patient_status: PatientStatusEnum | None = Query(default=None, alias="status"),
    ward: str | None = Query(default=None, max_length=60),
    q: str | None = Query(default=None, max_length=100, description="Search by code or name."),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    service: PatientService = Depends(get_patient_service),
) -> PaginatedResponse[PatientResponse]:
    """List patients with optional status/ward filtering, search, and pagination."""
    return await service.list_patients(
        status=patient_status,
        ward=ward,
        q=q,
        page=page,
        limit=limit,
    )


@router.get(
    "/{patient_id}",
    response_model=PatientResponse,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id format"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
    },
)
async def get_patient(
    patient_id: str,
    service: PatientService = Depends(get_patient_service),
) -> PatientResponse:
    """Retrieve a single patient record by ID."""
    return await service.get_patient(patient_id)


@router.patch(
    "/{patient_id}",
    response_model=PatientResponse,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id format"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
        422: {"model": ErrorEnvelope, "description": "Validation error"},
    },
)
async def update_patient(
    patient_id: str,
    payload: PatientUpdate,
    service: PatientService = Depends(get_patient_service),
    _user: dict | None = Depends(require_auth_if_enabled),
) -> PatientResponse:
    """Partially update an existing patient's metadata or status."""
    return await service.update_patient(patient_id, payload)


@router.delete(
    "/{patient_id}",
    response_model=PatientResponse,
    responses={
        400: {"model": ErrorEnvelope, "description": "Invalid patient_id format"},
        404: {"model": ErrorEnvelope, "description": "Patient not found"},
    },
)
async def archive_patient(
    patient_id: str,
    service: PatientService = Depends(get_patient_service),
    _user: dict | None = Depends(require_auth_if_enabled),
) -> PatientResponse:
    """Soft-archive a patient (preserves historical monitoring records)."""
    return await service.archive_patient(patient_id)

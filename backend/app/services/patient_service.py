"""Business logic for patient management (CRUD)."""

from __future__ import annotations

import math

from app.core.exceptions import ConflictError, NotFoundError
from app.db.repositories.patient_repository import PatientRepository
from app.schemas.common import PaginatedResponse
from app.schemas.patient import PatientCreate, PatientResponse, PatientStatusEnum, PatientUpdate


class PatientService:
    """Coordinates validation rules and repository calls for patients."""

    def __init__(self, repository: PatientRepository) -> None:
        self._repo = repository

    async def create_patient(self, payload: PatientCreate) -> PatientResponse:
        """Register a new patient, rejecting duplicate `patient_code` values."""
        existing = await self._repo.get_by_code(payload.patient_code)
        if existing is not None:
            raise ConflictError(
                f"Patient code '{payload.patient_code}' already exists.",
                details={"patient_code": payload.patient_code},
            )

        data = payload.model_dump(mode="python")
        data["status"] = PatientStatusEnum.ACTIVE.value
        data["sex"] = payload.sex.value
        created = await self._repo.create(data)
        return PatientResponse.model_validate(created)

    async def get_patient(self, patient_id: str) -> PatientResponse:
        """Fetch one patient by ID or raise 404."""
        doc = await self._repo.get_by_id(patient_id)
        if doc is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )
        return PatientResponse.model_validate(doc)

    async def list_patients(
        self,
        *,
        status: PatientStatusEnum | None = None,
        ward: str | None = None,
        q: str | None = None,
        page: int = 1,
        limit: int = 20,
    ) -> PaginatedResponse[PatientResponse]:
        """List patients with optional filtering, search, and pagination."""
        docs, total = await self._repo.list_patients(
            status=status.value if status else None,
            ward=ward,
            search=q,
            page=page,
            limit=limit,
        )
        items = [PatientResponse.model_validate(doc) for doc in docs]
        pages = math.ceil(total / limit) if total > 0 else 0
        return PaginatedResponse[PatientResponse](
            items=items,
            total=total,
            page=page,
            limit=limit,
            pages=pages,
        )

    async def update_patient(self, patient_id: str, payload: PatientUpdate) -> PatientResponse:
        """Apply partial updates to an existing patient."""
        updates = payload.model_dump(exclude_unset=True, mode="python")
        if "sex" in updates and updates["sex"] is not None:
            updates["sex"] = payload.sex.value  # type: ignore[union-attr]
        if "status" in updates and updates["status"] is not None:
            updates["status"] = payload.status.value  # type: ignore[union-attr]

        updated = await self._repo.update(patient_id, updates)
        if updated is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )
        return PatientResponse.model_validate(updated)

    async def archive_patient(self, patient_id: str) -> PatientResponse:
        """Soft-archive a patient record to preserve monitoring history."""
        archived = await self._repo.archive(patient_id)
        if archived is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )
        return PatientResponse.model_validate(archived)

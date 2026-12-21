"""Async MongoDB repository for the `patients` collection."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import DESCENDING
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.core.exceptions import BadRequestError, ConflictError, DatabaseUnavailableError


def _parse_object_id(patient_id: str) -> ObjectId:
    """Validate and convert a hex string into a MongoDB ObjectId."""
    try:
        return ObjectId(patient_id)
    except (InvalidId, TypeError) as exc:
        raise BadRequestError(
            f"Invalid patient_id format: '{patient_id}'.",
            details={"patient_id": patient_id},
        ) from exc


def _serialize_patient(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert raw MongoDB document `_id` to string `id` for API schemas."""
    out = dict(doc)
    out["id"] = str(out.pop("_id"))
    return out


class PatientRepository:
    """Encapsulates all MongoDB operations on the `patients` collection."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._collection = db["patients"]

    async def create(self, data: dict[str, Any]) -> dict[str, Any]:
        """Insert a new patient document and return the serialized record."""
        now = datetime.now(UTC)
        document = {
            **data,
            "created_at": now,
            "updated_at": now,
        }
        try:
            result = await self._collection.insert_one(document)
        except DuplicateKeyError as exc:
            raise ConflictError(
                f"Patient code '{data.get('patient_code')}' already exists.",
                details={"patient_code": data.get("patient_code")},
            ) from exc
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error creating patient: {exc}") from exc

        document["_id"] = result.inserted_id
        return _serialize_patient(document)

    async def get_by_id(self, patient_id: str) -> dict[str, Any] | None:
        """Fetch a single patient by ObjectId string, returning None if absent."""
        oid = _parse_object_id(patient_id)
        try:
            doc = await self._collection.find_one({"_id": oid})
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error fetching patient: {exc}") from exc
        return _serialize_patient(doc) if doc else None

    async def get_by_code(self, patient_code: str) -> dict[str, Any] | None:
        """Fetch a single patient by normalized `patient_code`."""
        try:
            doc = await self._collection.find_one({"patient_code": patient_code.upper()})
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error fetching patient: {exc}") from exc
        return _serialize_patient(doc) if doc else None

    async def list_patients(
        self,
        *,
        status: str | None = None,
        ward: str | None = None,
        search: str | None = None,
        page: int = 1,
        limit: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return paginated patients and total match count."""
        query: dict[str, Any] = {}
        if status:
            query["status"] = status
        if ward:
            query["ward"] = ward
        if search:
            # Escape user input so regex search cannot cause ReDoS or injection.
            safe_pattern = re.escape(search.strip())
            query["$or"] = [
                {"patient_code": {"$regex": safe_pattern, "$options": "i"}},
                {"full_name": {"$regex": safe_pattern, "$options": "i"}},
            ]

        skip = (page - 1) * limit
        try:
            total = await self._collection.count_documents(query)
            cursor = (
                self._collection.find(query)
                .sort("created_at", DESCENDING)
                .skip(skip)
                .limit(limit)
            )
            docs = await cursor.to_list(length=limit)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error listing patients: {exc}") from exc

        return [_serialize_patient(doc) for doc in docs], total

    async def update(self, patient_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        """Apply partial updates to a patient and return the updated document."""
        oid = _parse_object_id(patient_id)
        payload = {**updates, "updated_at": datetime.now(UTC)}
        try:
            doc = await self._collection.find_one_and_update(
                {"_id": oid},
                {"$set": payload},
                return_document=True,
            )
        except DuplicateKeyError as exc:
            raise ConflictError("Update conflicts with an existing patient_code.") from exc
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error updating patient: {exc}") from exc
        return _serialize_patient(doc) if doc else None

    async def archive(self, patient_id: str) -> dict[str, Any] | None:
        """Soft-archive a patient so monitoring history stays intact."""
        return await self.update(patient_id, {"status": "archived"})

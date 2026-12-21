"""Async MongoDB repository for the time-series `vitals` collection."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import DESCENDING
from pymongo.errors import PyMongoError

from app.core.exceptions import DatabaseUnavailableError


def _flatten_vital_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Flatten MongoDB time-series `metadata` subdocument for API responses."""
    meta = doc.get("metadata") or {}
    return {
        "patient_id": meta.get("patient_id", ""),
        "patient_code": meta.get("patient_code", ""),
        "data_source": meta.get("data_source", "simulated"),
        "scenario": meta.get("scenario"),
        "timestamp": doc["timestamp"],
        "hr": doc.get("hr"),
        "spo2": doc.get("spo2"),
        "temp_c": doc.get("temp_c"),
        "rr": doc.get("rr"),
        "sys_bp": doc.get("sys_bp"),
        "dias_bp": doc.get("dias_bp"),
        "map_mmhg": doc.get("map_mmhg"),
        "missing_fields": doc.get("missing_fields", []),
    }


def _to_timeseries_doc(flat_doc: dict[str, Any]) -> dict[str, Any]:
    """Structure a vital record to match the MongoDB time-series schema."""
    return {
        "timestamp": flat_doc["timestamp"],
        "metadata": {
            "patient_id": flat_doc["patient_id"],
            "patient_code": flat_doc["patient_code"],
            "data_source": flat_doc["data_source"],
            "scenario": flat_doc.get("scenario"),
        },
        "hr": flat_doc.get("hr"),
        "spo2": flat_doc.get("spo2"),
        "temp_c": flat_doc.get("temp_c"),
        "rr": flat_doc.get("rr"),
        "sys_bp": flat_doc.get("sys_bp"),
        "dias_bp": flat_doc.get("dias_bp"),
        "map_mmhg": flat_doc.get("map_mmhg"),
        "missing_fields": flat_doc.get("missing_fields", []),
    }


class VitalsRepository:
    """Encapsulates time-series reads/writes on the `vitals` collection."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._collection = db["vitals"]

    async def insert_one(self, reading: dict[str, Any]) -> dict[str, Any]:
        """Persist a single vital reading and return the flattened record."""
        ts_doc = _to_timeseries_doc(reading)
        try:
            await self._collection.insert_one(ts_doc)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error saving vital reading: {exc}") from exc
        return _flatten_vital_doc(ts_doc)

    async def insert_many(self, readings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Persist multiple vital readings in a single batch write."""
        if not readings:
            return []
        ts_docs = [_to_timeseries_doc(r) for r in readings]
        try:
            await self._collection.insert_many(ts_docs)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error saving vital batch: {exc}") from exc
        return [_flatten_vital_doc(doc) for doc in ts_docs]

    async def list_for_patient(
        self,
        patient_id: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Fetch time-ordered vital readings for a patient within an optional window."""
        query: dict[str, Any] = {"metadata.patient_id": patient_id}
        if start is not None or end is not None:
            time_filter: dict[str, datetime] = {}
            if start is not None:
                time_filter["$gte"] = start
            if end is not None:
                time_filter["$lte"] = end
            query["timestamp"] = time_filter

        try:
            cursor = self._collection.find(query).sort("timestamp", DESCENDING).limit(limit)
            docs = await cursor.to_list(length=limit)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error querying vitals: {exc}") from exc

        # Return oldest -> newest so charts plot left-to-right naturally.
        docs.reverse()
        return [_flatten_vital_doc(doc) for doc in docs]

"""Async MongoDB repository for the `anomalies` collection."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import DESCENDING
from pymongo.errors import PyMongoError

from app.core.exceptions import DatabaseUnavailableError


def _serialize(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    if "_id" in out:
        out["id"] = str(out.pop("_id"))
    return out


class AnomalyRepository:
    """Stores and queries real Isolation Forest anomaly scores."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._collection = db["anomalies"]

    async def insert_one(self, record: dict[str, Any]) -> dict[str, Any]:
        doc = dict(record)
        try:
            result = await self._collection.insert_one(doc)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error saving anomaly: {exc}") from exc
        doc["_id"] = result.inserted_id
        return _serialize(doc)

    async def list_for_patient(
        self,
        patient_id: str,
        *,
        only_flagged: bool = False,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"patient_id": patient_id}
        if only_flagged:
            query["is_anomaly"] = True
        if start is not None or end is not None:
            t_filter: dict[str, datetime] = {}
            if start is not None:
                t_filter["$gte"] = start
            if end is not None:
                t_filter["$lte"] = end
            query["timestamp"] = t_filter

        try:
            cursor = self._collection.find(query).sort("timestamp", DESCENDING).limit(limit)
            docs = await cursor.to_list(length=limit)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error querying anomalies: {exc}") from exc

        docs.reverse()
        return [_serialize(doc) for doc in docs]

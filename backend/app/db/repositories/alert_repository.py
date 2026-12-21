"""Async MongoDB repository for the `alerts` collection."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import DESCENDING
from pymongo.errors import PyMongoError

from app.core.exceptions import BadRequestError, DatabaseUnavailableError


def _parse_oid(alert_id: str) -> ObjectId:
    try:
        return ObjectId(alert_id)
    except (InvalidId, TypeError) as exc:
        raise BadRequestError(
            f"Invalid alert_id format: '{alert_id}'.",
            details={"alert_id": alert_id},
        ) from exc


def _serialize(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    if "_id" in out:
        out["id"] = str(out.pop("_id"))
    return out


class AlertRepository:
    """Encapsulates MongoDB queries for alerts, deduplication, and lifecycle updates."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._collection = db["alerts"]

    async def insert_one(self, doc: dict[str, Any]) -> dict[str, Any]:
        payload = dict(doc)
        try:
            res = await self._collection.insert_one(payload)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error creating alert: {exc}") from exc
        payload["_id"] = res.inserted_id
        return _serialize(payload)

    async def find_open_by_dedupe_key(
        self, patient_id: str, dedupe_key: str
    ) -> dict[str, Any] | None:
        try:
            doc = await self._collection.find_one(
                {"patient_id": patient_id, "dedupe_key": dedupe_key, "status": "open"},
                sort=[("triggered_at", DESCENDING)],
            )
        except PyMongoError as exc:
            raise DatabaseUnavailableError(
                f"Database error checking alert cooldown: {exc}"
            ) from exc
        return _serialize(doc) if doc else None

    async def increment_occurrence(
        self,
        alert_id: str,
        *,
        last_seen_at: datetime,
        trigger_value: float | None,
        message: str,
    ) -> dict[str, Any] | None:
        oid = _parse_oid(alert_id)
        try:
            doc = await self._collection.find_one_and_update(
                {"_id": oid},
                {
                    "$inc": {"occurrence_count": 1},
                    "$set": {
                        "last_seen_at": last_seen_at,
                        "trigger_value": trigger_value,
                        "message": message,
                    },
                },
                return_document=True,
            )
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error updating alert: {exc}") from exc
        return _serialize(doc) if doc else None

    async def get_by_id(self, alert_id: str) -> dict[str, Any] | None:
        oid = _parse_oid(alert_id)
        try:
            doc = await self._collection.find_one({"_id": oid})
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error fetching alert: {exc}") from exc
        return _serialize(doc) if doc else None

    async def list_alerts(
        self,
        *,
        patient_id: str | None = None,
        severity: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {}
        if patient_id:
            query["patient_id"] = patient_id
        if severity:
            query["severity"] = severity
        if status:
            query["status"] = status
        try:
            cursor = self._collection.find(query).sort("triggered_at", DESCENDING).limit(limit)
            docs = await cursor.to_list(length=limit)
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error listing alerts: {exc}") from exc
        return [_serialize(doc) for doc in docs]

    async def update_fields(self, alert_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        oid = _parse_oid(alert_id)
        try:
            doc = await self._collection.find_one_and_update(
                {"_id": oid},
                {"$set": updates},
                return_document=True,
            )
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error updating alert: {exc}") from exc
        return _serialize(doc) if doc else None

    async def resolve_open_rule_alerts(self, patient_id: str, note: str) -> list[dict[str, Any]]:
        now = datetime.now(UTC)
        try:
            cursor = self._collection.find(
                {
                    "patient_id": patient_id,
                    "source_type": "rule",
                    "status": {"$in": ["open", "acknowledged"]},
                }
            )
            docs = await cursor.to_list(length=100)
            resolved: list[dict[str, Any]] = []
            for doc in docs:
                updated = await self._collection.find_one_and_update(
                    {"_id": doc["_id"]},
                    {
                        "$set": {
                            "status": "resolved",
                            "resolved_by": "system_auto_resolve",
                            "resolved_at": now,
                            "resolve_note": note,
                        }
                    },
                    return_document=True,
                )
                if updated:
                    resolved.append(_serialize(updated))
            return resolved
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error resolving alerts: {exc}") from exc

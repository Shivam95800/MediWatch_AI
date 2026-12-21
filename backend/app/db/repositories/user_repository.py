"""Async MongoDB repository for the optional `users` collection."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.core.exceptions import ConflictError, DatabaseUnavailableError


def _serialize(doc: dict[str, Any]) -> dict[str, Any]:
    out = dict(doc)
    if "_id" in out:
        out["id"] = str(out.pop("_id"))
    return out


class UserRepository:
    """Stores and retrieves user accounts with bcrypt password hashes."""

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self._collection = db["users"]

    async def create(self, data: dict[str, Any]) -> dict[str, Any]:
        doc = {
            **data,
            "is_active": True,
            "created_at": datetime.now(UTC),
        }
        try:
            result = await self._collection.insert_one(doc)
        except DuplicateKeyError as exc:
            raise ConflictError(
                f"User '{data.get('email')}' already exists.",
                details={"email": data.get("email")},
            ) from exc
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error creating user: {exc}") from exc
        doc["_id"] = result.inserted_id
        return _serialize(doc)

    async def get_by_email(self, email: str) -> dict[str, Any] | None:
        try:
            doc = await self._collection.find_one({"email": email.strip().lower()})
        except PyMongoError as exc:
            raise DatabaseUnavailableError(f"Database error fetching user: {exc}") from exc
        return _serialize(doc) if doc else None

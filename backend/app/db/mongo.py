"""Async Motor MongoDB client lifecycle helpers."""

from __future__ import annotations

import logging

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import Settings
from app.core.exceptions import DatabaseUnavailableError

logger = logging.getLogger("mediwatch.db")


class MongoManager:
    """Holds the shared AsyncIOMotorClient and active database reference."""

    def __init__(self) -> None:
        self.client: AsyncIOMotorClient | None = None
        self.db: AsyncIOMotorDatabase | None = None

    async def connect(self, settings: Settings) -> bool:
        """Initialize Motor client and verify connectivity with a lightweight ping.

        Returns True when reachable, False otherwise (allows degraded startup
        so `/api/v1/health` can clearly report database status).
        """
        self.client = AsyncIOMotorClient(
            settings.mongo_uri,
            serverSelectionTimeoutMS=settings.mongo_connect_timeout_ms,
        )
        self.db = self.client[settings.mongo_db_name]
        try:
            await self.client.admin.command("ping")
            logger.info("mongo_connected", extra={"db_name": settings.mongo_db_name})
            return True
        except Exception as exc:
            logger.warning(
                "mongo_connection_failed",
                extra={"db_name": settings.mongo_db_name, "error": str(exc)},
            )
            return False

    async def ping(self) -> bool:
        """Return True if MongoDB responds to ping, False otherwise."""
        if self.client is None:
            return False
        try:
            await self.client.admin.command("ping")
            return True
        except Exception:
            return False

    def get_database(self) -> AsyncIOMotorDatabase:
        """Return active database handle or raise DatabaseUnavailableError."""
        if self.db is None:
            raise DatabaseUnavailableError("Database client has not been initialized.")
        return self.db

    async def close(self) -> None:
        """Close the Motor client gracefully during app shutdown."""
        if self.client is not None:
            self.client.close()
            self.client = None
            self.db = None
            logger.info("mongo_disconnected")


mongo_manager = MongoManager()

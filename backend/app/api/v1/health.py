"""System health and readiness endpoint."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from app.core.config import DISCLAIMER, Settings, get_settings
from app.db.mongo import mongo_manager
from app.schemas.common import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service liveness, database connectivity, and safety disclaimer."""
    db_ok = await mongo_manager.ping()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        service="mediwatch-backend",
        version=settings.app_version,
        phase="11-hardened",
        database="connected" if db_ok else "disconnected",
        timestamp=datetime.now(UTC),
        disclaimer=DISCLAIMER,
    )

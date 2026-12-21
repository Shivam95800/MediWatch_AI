"""MediWatch AI FastAPI application factory (Phase 2 – Backend Core).

Configures typed settings, structured JSON logging, request correlation IDs,
global exception handlers, MongoDB lifecycle + indexes, and v1 REST routes.
No ML/DL inference code is imported yet (added in Phases 5-7).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_v1_router
from app.core.config import DISCLAIMER, Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import RequestContextMiddleware, configure_logging
from app.core.security import RateLimitMiddleware, SecurityHeadersMiddleware
from app.db.indexes import ensure_indexes
from app.db.mongo import mongo_manager
from app.inference.registry import model_registry
from app.simulator.manager import simulator_manager
from app.websocket.routes import router as ws_router

logger = logging.getLogger("mediwatch.app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage MongoDB connection and index creation across app startup/shutdown."""
    settings: Settings = app.state.settings
    connected = await mongo_manager.connect(settings)
    if connected:
        try:
            await ensure_indexes(
                mongo_manager.get_database(),
                vitals_retention_days=settings.vitals_retention_days,
            )
        except Exception as exc:
            logger.warning("mongo_index_setup_failed", extra={"error": str(exc)})
    else:
        logger.warning("starting_in_degraded_mode_no_db")

    # Load read-only trained model artifacts if present (missing artifacts stay `unavailable`).
    statuses = model_registry.load_all(settings)
    for st in statuses:
        logger.info(
            "model_registry_status",
            extra={"model_name": st.model_name, "status": st.status, "version": st.version},
        )

    yield

    await simulator_manager.stop_all()
    await mongo_manager.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=DISCLAIMER,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=resolved_settings.request_rate_limit_per_minute,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    )

    register_exception_handlers(app)
    app.include_router(api_v1_router)
    app.include_router(ws_router)
    return app


app = create_app()

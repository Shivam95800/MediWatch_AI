"""Aggregate router for API v1."""

from fastapi import APIRouter

from app.api.v1 import (
    alerts,
    anomalies,
    auth,
    health,
    patients,
    predictions,
    reports,
    simulator,
    vitals,
)

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(health.router)
api_v1_router.include_router(auth.router)
api_v1_router.include_router(patients.router)
api_v1_router.include_router(vitals.router)
api_v1_router.include_router(predictions.router)
api_v1_router.include_router(anomalies.router)
api_v1_router.include_router(alerts.router)
api_v1_router.include_router(reports.router)
api_v1_router.include_router(simulator.router)

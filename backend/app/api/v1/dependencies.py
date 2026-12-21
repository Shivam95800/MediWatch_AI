"""FastAPI dependency injection helpers for v1 routes and WebSockets."""

from __future__ import annotations

from typing import Any

from fastapi import Depends, Header, status

from app.core.auth import decode_access_token
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.db.mongo import mongo_manager
from app.db.repositories.alert_repository import AlertRepository
from app.db.repositories.anomaly_repository import AnomalyRepository
from app.db.repositories.patient_repository import PatientRepository
from app.db.repositories.prediction_repository import PredictionRepository
from app.db.repositories.user_repository import UserRepository
from app.db.repositories.vitals_repository import VitalsRepository
from app.inference.registry import model_registry
from app.services.alert_service import AlertService
from app.services.auth_service import AuthService
from app.services.inference_service import InferenceService
from app.services.patient_service import PatientService
from app.services.report_service import ReportService
from app.services.vitals_service import VitalsService
from app.websocket.manager import ws_manager


def get_auth_service(settings: Settings = Depends(get_settings)) -> AuthService:
    """Provide an AuthService wired to the `users` collection."""
    db = mongo_manager.get_database()
    return AuthService(UserRepository(db), settings)


def require_auth_if_enabled(
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any] | None:
    """Enforce Bearer JWT only when `ENABLE_AUTH=true` (no-op for local open demo)."""
    if not settings.enable_auth:
        return None
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AppError(
            "Authentication required. Provide Authorization: Bearer <token>.",
            code="unauthorized",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )
    token = authorization.split(" ", 1)[1].strip()
    return decode_access_token(
        token,
        secret_key=settings.jwt_secret_key,
        algorithm=settings.jwt_algorithm,
    )


_alert_service_singleton: AlertService | None = None


def get_alert_service() -> AlertService:
    """Provide AlertService (keeps in-memory normal-streak tracking across requests)."""
    global _alert_service_singleton
    db = mongo_manager.get_database()
    settings = get_settings()
    if _alert_service_singleton is None:
        _alert_service_singleton = AlertService(
            AlertRepository(db),
            ws_manager,
            cooldown_info_sec=settings.alert_cooldown_info_sec,
            cooldown_warning_sec=settings.alert_cooldown_warning_sec,
            cooldown_critical_sec=settings.alert_cooldown_critical_sec,
            auto_resolve_normal_readings=settings.alert_auto_resolve_normal_readings,
        )
    return _alert_service_singleton


def get_patient_service() -> PatientService:
    """Provide a PatientService wired to the active MongoDB database."""
    db = mongo_manager.get_database()
    return PatientService(PatientRepository(db))


def get_vitals_service() -> VitalsService:
    """Provide a VitalsService wired to MongoDB repositories, alerts, and WebSocket manager."""
    db = mongo_manager.get_database()
    return VitalsService(
        PatientRepository(db),
        VitalsRepository(db),
        ws_manager,
        alert_service=get_alert_service(),
    )


def get_inference_service() -> InferenceService:
    """Provide an InferenceService wired to MongoDB repositories and runtime model registry."""
    db = mongo_manager.get_database()
    return InferenceService(
        PatientRepository(db),
        VitalsRepository(db),
        PredictionRepository(db),
        model_registry,
        anomaly_repo=AnomalyRepository(db),
    )


def get_report_service() -> ReportService:
    """Provide a ReportService wired across all patient history collections."""
    db = mongo_manager.get_database()
    return ReportService(
        PatientRepository(db),
        VitalsRepository(db),
        PredictionRepository(db),
        AnomalyRepository(db),
        AlertRepository(db),
    )

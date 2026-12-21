"""Shared pytest fixtures for Phase 2 & Phase 3 backend tests."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

import pytest
from bson import ObjectId
from bson.errors import InvalidId
from fastapi.testclient import TestClient

from app.api.v1.dependencies import get_patient_service, get_vitals_service
from app.core.config import Settings
from app.core.exceptions import BadRequestError, ConflictError
from app.main import create_app
from app.services.patient_service import PatientService
from app.services.vitals_service import VitalsService
from app.websocket.manager import ConnectionManager


class InMemoryPatientRepository:
    """Test double mirroring PatientRepository semantics without requiring live MongoDB."""

    def __init__(self) -> None:
        self._docs: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _validate_id(patient_id: str) -> None:
        try:
            ObjectId(patient_id)
        except (InvalidId, TypeError) as exc:
            raise BadRequestError(
                f"Invalid patient_id format: '{patient_id}'.",
                details={"patient_id": patient_id},
            ) from exc

    async def create(self, data: dict[str, Any]) -> dict[str, Any]:
        code = data["patient_code"]
        if any(doc["patient_code"] == code for doc in self._docs.values()):
            raise ConflictError(
                f"Patient code '{code}' already exists.",
                details={"patient_code": code},
            )
        now = datetime.now(UTC)
        oid = str(ObjectId())
        doc = {**data, "id": oid, "created_at": now, "updated_at": now}
        self._docs[oid] = doc
        return dict(doc)

    async def get_by_id(self, patient_id: str) -> dict[str, Any] | None:
        self._validate_id(patient_id)
        doc = self._docs.get(patient_id)
        return dict(doc) if doc else None

    async def get_by_code(self, patient_code: str) -> dict[str, Any] | None:
        normalized = patient_code.upper()
        for doc in self._docs.values():
            if doc["patient_code"] == normalized:
                return dict(doc)
        return None

    async def list_patients(
        self,
        *,
        status: str | None = None,
        ward: str | None = None,
        search: str | None = None,
        page: int = 1,
        limit: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        results = list(self._docs.values())
        if status:
            results = [d for d in results if d["status"] == status]
        if ward:
            results = [d for d in results if d["ward"] == ward]
        if search:
            pat = re.compile(re.escape(search.strip()), re.IGNORECASE)
            results = [
                d for d in results if pat.search(d["patient_code"]) or pat.search(d["full_name"])
            ]
        results.sort(key=lambda d: d["created_at"], reverse=True)
        total = len(results)
        start = (page - 1) * limit
        return [dict(d) for d in results[start : start + limit]], total

    async def update(self, patient_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        self._validate_id(patient_id)
        doc = self._docs.get(patient_id)
        if doc is None:
            return None
        doc.update(updates)
        doc["updated_at"] = datetime.now(UTC)
        return dict(doc)

    async def archive(self, patient_id: str) -> dict[str, Any] | None:
        return await self.update(patient_id, {"status": "archived"})


class InMemoryVitalsRepository:
    """Test double mirroring VitalsRepository time-series queries."""

    def __init__(self) -> None:
        self._docs: list[dict[str, Any]] = []

    async def insert_one(self, reading: dict[str, Any]) -> dict[str, Any]:
        stored = dict(reading)
        self._docs.append(stored)
        return stored

    async def insert_many(self, readings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        stored = [dict(r) for r in readings]
        self._docs.extend(stored)
        return stored

    async def list_for_patient(
        self,
        patient_id: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        rows = [d for d in self._docs if d["patient_id"] == patient_id]
        if start is not None:
            rows = [d for d in rows if d["timestamp"] >= start]
        if end is not None:
            rows = [d for d in rows if d["timestamp"] <= end]
        rows.sort(key=lambda d: d["timestamp"])
        return rows[-limit:]


@pytest.fixture
def fake_repo() -> InMemoryPatientRepository:
    return InMemoryPatientRepository()


@pytest.fixture
def fake_vitals_repo() -> InMemoryVitalsRepository:
    return InMemoryVitalsRepository()


@pytest.fixture
def ws_manager_fixture() -> ConnectionManager:
    return ConnectionManager()


@pytest.fixture
def client(
    fake_repo: InMemoryPatientRepository,
    fake_vitals_repo: InMemoryVitalsRepository,
    ws_manager_fixture: ConnectionManager,
    monkeypatch: pytest.MonkeyPatch,
) -> TestClient:
    from app.websocket import routes as ws_routes

    monkeypatch.setattr(ws_routes, "ws_manager", ws_manager_fixture)
    test_settings = Settings(app_env="test", log_level="WARNING", cors_origins="http://testserver")
    app = create_app(test_settings)
    app.dependency_overrides[get_patient_service] = lambda: PatientService(fake_repo)  # type: ignore[arg-type]
    app.dependency_overrides[get_vitals_service] = lambda: VitalsService(  # type: ignore[arg-type]
        fake_repo,  # type: ignore[arg-type]
        fake_vitals_repo,  # type: ignore[arg-type]
        ws_manager_fixture,
    )
    return TestClient(app, raise_server_exceptions=False)

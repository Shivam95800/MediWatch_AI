"""Tests for `/api/v1/health`."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.core.config import DISCLAIMER
from app.db.mongo import mongo_manager


def test_health_degraded_when_db_disconnected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mongo_manager, "ping", AsyncMock(return_value=False))
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["database"] == "disconnected"
    assert payload["phase"] == "11-hardened"
    assert payload["disclaimer"] == DISCLAIMER


def test_health_ok_when_db_connected(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mongo_manager, "ping", AsyncMock(return_value=True))
    response = client.get("/api/v1/health", headers={"X-Request-ID": "req-abc-123"})
    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-abc-123"
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "connected"

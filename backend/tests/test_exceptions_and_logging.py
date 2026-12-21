"""Tests for global exception handlers and structured JSON logging."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.exceptions import ModelNotAvailableError
from app.core.logging import JsonFormatter, request_id_ctx
from app.main import create_app


def test_json_formatter_includes_request_id_and_extras() -> None:
    token = request_id_ctx.set("req-log-test")
    try:
        record = logging.LogRecord(
            name="mediwatch.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="sample_event",
            args=(),
            exc_info=None,
        )
        record.patient_code = "DEMO-001"
        rendered = JsonFormatter().format(record)
        data = json.loads(rendered)
        assert data["level"] == "INFO"
        assert data["message"] == "sample_event"
        assert data["request_id"] == "req-log-test"
        assert data["patient_code"] == "DEMO-001"
        assert "timestamp" in data
    finally:
        request_id_ctx.reset(token)


def test_model_not_available_and_unhandled_500_envelopes() -> None:
    app = create_app(Settings(app_env="test", log_level="CRITICAL"))
    test_router = APIRouter()

    @test_router.get("/__test/model-missing")
    async def raise_model_missing() -> None:
        raise ModelNotAvailableError("xgboost_outcome")

    @test_router.get("/__test/boom")
    async def raise_boom() -> None:
        raise RuntimeError("sensitive internal detail")

    app.include_router(test_router)
    client = TestClient(app, raise_server_exceptions=False)

    missing = client.get("/__test/model-missing")
    assert missing.status_code == 503
    assert missing.json()["error"]["code"] == "model_not_available"
    assert missing.json()["error"]["details"]["model_name"] == "xgboost_outcome"

    boom = client.get("/__test/boom")
    assert boom.status_code == 500
    body = boom.json()
    assert body["error"]["code"] == "internal_error"
    assert "sensitive internal detail" not in boom.text
    assert body["error"]["request_id"]


def test_unknown_route_404_uses_consistent_envelope(client: TestClient) -> None:
    resp = client.get("/api/v1/does-not-exist")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"
    assert resp.json()["error"]["request_id"]

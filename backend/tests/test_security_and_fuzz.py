"""Phase 11 tests: security headers, rate limiting, CSV injection, fuzzing, and E2E flow."""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import DISCLAIMER  # noqa: E402
from app.core.exceptions import register_exception_handlers  # noqa: E402
from app.core.security import RateLimitMiddleware, SecurityHeadersMiddleware  # noqa: E402
from app.schemas.patient import PatientCreate  # noqa: E402
from app.schemas.report import PatientReportSummary  # noqa: E402
from app.schemas.vitals import ScenarioEnum, VitalReadingCreate  # noqa: E402
from app.services.alert_service import AlertService  # noqa: E402
from app.services.report_service import _sanitize_csv_cell, render_vitals_csv  # noqa: E402
from app.simulator.generator import VitalsSimulator  # noqa: E402


def _make_mini_app(rate_limit: int = 3) -> FastAPI:
    app = FastAPI()
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RateLimitMiddleware, requests_per_minute=rate_limit)
    register_exception_handlers(app)

    @app.get("/api/v1/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/ping")
    async def ping() -> dict[str, str]:
        return {"ok": "true"}

    return app


def test_security_headers_and_rate_limiter() -> None:
    client = TestClient(_make_mini_app(rate_limit=2))

    first = client.get("/api/v1/ping")
    assert first.status_code == 200
    assert first.headers["X-Content-Type-Options"] == "nosniff"
    assert first.headers["X-Frame-Options"] == "DENY"
    assert first.headers["Referrer-Policy"] == "no-referrer"
    assert first.headers["Cache-Control"] == "no-store"

    assert client.get("/api/v1/ping").status_code == 200
    blocked = client.get("/api/v1/ping")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["code"] == "rate_limited"

    # Health endpoint remains exempt so orchestrator probes never fail.
    assert client.get("/api/v1/health").status_code == 200


def test_csv_formula_injection_is_neutralized() -> None:
    assert _sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert _sanitize_csv_cell("+1+1") == "'+1+1"
    assert _sanitize_csv_cell("-2+3") == "'-2+3"
    assert _sanitize_csv_cell("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert _sanitize_csv_cell("Normal Name") == "Normal Name"

    summary = PatientReportSummary(
        generated_at=datetime.now(UTC),
        patient_id="p1",
        patient_code="=EVIL",
        patient_name="Alex Demo",
        total_readings=1,
        prediction_count=0,
        anomaly_count=0,
        vitals=[{"timestamp": datetime.now(UTC), "patient_code": "=EVIL", "hr": 75}],
        disclaimer=DISCLAIMER,
    )
    csv_text = render_vitals_csv(summary)
    assert "'=EVIL" in csv_text
    assert "\n=EVIL" not in csv_text


def test_input_fuzz_never_crashes_patient_or_vitals_validation() -> None:
    rng = random.Random(2026)
    bad_strings = [
        "",
        " ",
        "<script>alert(1)</script>",
        '{"$ne": null}',
        "A" * 1000,
        "DROP TABLE patients;--",
        "../../etc/passwd",
        None,
    ]
    bad_numbers = [-1e9, -1, 0, 10.5, 9999, math.nan, math.inf, -math.inf, "NaN", None]

    for _ in range(100):
        candidate_patient = {
            "patient_code": rng.choice(bad_strings),
            "full_name": rng.choice(bad_strings),
            "age": rng.choice(bad_numbers),
            "sex": rng.choice(["F", "M", "INVALID", "", None]),
        }
        with contextlib.suppress(ValidationError):
            PatientCreate.model_validate(candidate_patient)

        candidate_vital = {
            "patient_id": rng.choice(["p1", ""]),
            "hr": rng.choice(bad_numbers),
            "spo2": rng.choice(bad_numbers),
            "temp_c": rng.choice(bad_numbers),
            "rr": rng.choice(bad_numbers),
            "sys_bp": rng.choice(bad_numbers),
            "dias_bp": rng.choice(bad_numbers),
        }
        try:
            parsed = VitalReadingCreate.model_validate(candidate_vital)
            if parsed.sys_bp is not None and parsed.dias_bp is not None:
                assert parsed.dias_bp < parsed.sys_bp
        except ValidationError:
            pass


def test_end_to_end_simulator_validation_alerts_and_report() -> None:
    class _MemAlertRepo:
        def __init__(self) -> None:
            self.rows: dict[str, dict[str, Any]] = {}
            self.n = 1

        async def insert_one(self, doc: dict[str, Any]) -> dict[str, Any]:
            aid = f"a-{self.n}"
            self.n += 1
            row = {**doc, "id": aid}
            self.rows[aid] = row
            return dict(row)

        async def find_open_by_dedupe_key(self, pid: str, key: str) -> dict[str, Any] | None:
            for r in self.rows.values():
                if r["patient_id"] == pid and r["dedupe_key"] == key and r["status"] == "open":
                    return dict(r)
            return None

        async def increment_occurrence(self, aid: str, **kwargs: Any) -> dict[str, Any]:
            self.rows[aid]["occurrence_count"] += 1
            self.rows[aid].update(kwargs)
            return dict(self.rows[aid])

        async def resolve_open_rule_alerts(
            self, _pid: str, note: str
        ) -> list[dict[str, Any]]:  # noqa: ARG002
            return []

    class _MemWS:
        def __init__(self) -> None:
            self.events: list[dict[str, Any]] = []

        async def broadcast_to_patient(self, _pid: str, msg: dict[str, Any]) -> None:
            self.events.append(msg)

        async def broadcast_alerts(self, msg: dict[str, Any]) -> None:
            self.events.append(msg)

    async def _run() -> None:
        sim = VitalsSimulator(
            "p-int-1",
            ScenarioEnum.GRADUAL_DETERIORATION,
            total_steps=30,
            seed=42,
        )
        repo = _MemAlertRepo()
        ws = _MemWS()
        alerts = AlertService(repo, ws, cooldown_warning_sec=120, cooldown_critical_sec=60)  # type: ignore[arg-type]

        validated_readings = []
        for tick in sim.generate():
            parsed = VitalReadingCreate.model_validate(tick)
            assert parsed.data_source.value == "simulated"
            validated_readings.append(parsed)
            await alerts.evaluate_and_emit_vital_alerts(
                patient_id="p-int-1",
                patient_code="DEMO-INT",
                data_source="simulated",
                reading=tick,
                now=parsed.timestamp,
            )

        assert len(validated_readings) == 30
        assert any(r["severity"] == "critical" for r in repo.rows.values())
        assert len(ws.events) > 0

    asyncio.run(_run())

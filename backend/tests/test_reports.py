"""Unit tests for Phase 10 report aggregation and CSV/JSON export headers."""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import DISCLAIMER  # noqa: E402
from app.services.report_service import (  # noqa: E402
    ReportService,
    compute_vital_stats,
    render_vitals_csv,
)


class _StubRepo:
    def __init__(self, data: Any) -> None:
        self._data = data

    async def get_by_id(self, _pid: str) -> Any:
        return self._data

    async def list_for_patient(self, _pid: str, **_kwargs: Any) -> list[dict[str, Any]]:
        return list(self._data)

    async def list_alerts(self, **_kwargs: Any) -> list[dict[str, Any]]:
        return list(self._data)


def test_compute_vital_stats_and_empty_handling() -> None:
    stats = compute_vital_stats(
        [
            {"hr": 70.0, "spo2": 98.0},
            {"hr": 80.0, "spo2": 96.0},
            {"hr": 100.0, "spo2": None},
        ]
    )
    by_name = {s.vital: s for s in stats}
    assert by_name["hr"].count == 3
    assert by_name["hr"].min == 70.0
    assert by_name["hr"].max == 100.0
    assert by_name["hr"].p95 == 98.0
    assert by_name["spo2"].count == 2
    assert by_name["temp_c"].count == 0
    assert by_name["temp_c"].mean is None


def test_report_service_summary_and_csv_disclaimer() -> None:
    async def _run() -> None:
        t0 = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
        patient = {"id": "p1", "patient_code": "DEMO-01", "full_name": "Alex Demo"}
        vitals = [
            {
                "timestamp": t0 + timedelta(seconds=i * 2),
                "patient_code": "DEMO-01",
                "data_source": "simulated",
                "scenario": "gradual_deterioration",
                "hr": 80.0 + i * 10.0,
                "spo2": 98.0 - i,
                "temp_c": 37.0,
                "rr": 16.0,
                "sys_bp": 118.0,
                "dias_bp": 76.0,
                "map_mmhg": 90.0,
            }
            for i in range(4)
        ]
        preds = [{"model_name": "xgboost_outcome", "model_version": "v1.0.0", "risk_score": 0.42}]
        anoms = [
            {"model_name": "isolation_forest_vitals", "model_version": "v1.0.0", "is_anomaly": True}
        ]
        alerts = [
            {"severity": "warning", "message": "warn"},
            {"severity": "critical", "message": "crit"},
        ]

        svc = ReportService(
            _StubRepo(patient),  # type: ignore[arg-type]
            _StubRepo(vitals),  # type: ignore[arg-type]
            _StubRepo(preds),  # type: ignore[arg-type]
            _StubRepo(anoms),  # type: ignore[arg-type]
            _StubRepo(alerts),  # type: ignore[arg-type]
        )
        summary = await svc.build_summary("p1")
        assert summary.total_readings == 4
        assert summary.anomaly_count == 1
        assert summary.prediction_count == 1
        assert summary.alert_counts_by_severity == {"info": 0, "warning": 1, "critical": 1}
        assert "xgboost_outcome@v1.0.0" in summary.model_versions_used
        assert summary.disclaimer == DISCLAIMER

        csv_out = render_vitals_csv(summary)
        assert "# Data Source: SIMULATED" in csv_out
        assert f"# Disclaimer: {DISCLAIMER}" in csv_out
        assert "DEMO-01" in csv_out
        assert "gradual_deterioration" in csv_out

    asyncio.run(_run())

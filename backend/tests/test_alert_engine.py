"""Unit tests for Phase 8 alert rules, cooldown/deduplication, escalation, and ack/resolve."""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from app.schemas.alert import (
    AlertAcknowledgeRequest,
    AlertResolveRequest,
    AlertSeverityEnum,
    AlertSourceTypeEnum,
    AlertStatusEnum,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.alert_rules import (  # noqa: E402
    evaluate_anomaly_trigger,
    evaluate_model_risk_trigger,
    evaluate_vital_rules,
)
from app.services.alert_service import AlertService  # noqa: E402


class _FakeAlertRepo:
    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}
        self._seq = 1

    async def insert_one(self, doc: dict[str, Any]) -> dict[str, Any]:
        oid = f"alert-{self._seq}"
        self._seq += 1
        row = {**doc, "id": oid}
        self._rows[oid] = row
        return dict(row)

    async def find_open_by_dedupe_key(
        self, patient_id: str, dedupe_key: str
    ) -> dict[str, Any] | None:
        matches = [
            r
            for r in self._rows.values()
            if r["patient_id"] == patient_id
            and r["dedupe_key"] == dedupe_key
            and r["status"] == "open"
        ]
        if not matches:
            return None
        matches.sort(key=lambda r: r["triggered_at"], reverse=True)
        return dict(matches[0])

    async def increment_occurrence(
        self, alert_id: str, *, last_seen_at: datetime, trigger_value: float | None, message: str
    ) -> dict[str, Any] | None:
        row = self._rows.get(alert_id)
        if not row:
            return None
        row["occurrence_count"] += 1
        row["last_seen_at"] = last_seen_at
        row["trigger_value"] = trigger_value
        row["message"] = message
        return dict(row)

    async def get_by_id(self, alert_id: str) -> dict[str, Any] | None:
        row = self._rows.get(alert_id)
        return dict(row) if row else None

    async def list_alerts(self, **filters: Any) -> list[dict[str, Any]]:
        rows = list(self._rows.values())
        if filters.get("patient_id"):
            rows = [r for r in rows if r["patient_id"] == filters["patient_id"]]
        if filters.get("severity"):
            rows = [r for r in rows if r["severity"] == filters["severity"]]
        if filters.get("status"):
            rows = [r for r in rows if r["status"] == filters["status"]]
        return [dict(r) for r in rows]

    async def update_fields(self, alert_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        row = self._rows.get(alert_id)
        if not row:
            return None
        row.update(updates)
        return dict(row)

    async def resolve_open_rule_alerts(self, patient_id: str, note: str) -> list[dict[str, Any]]:
        out = []
        for row in self._rows.values():
            if (
                row["patient_id"] == patient_id
                and row["source_type"] == "rule"
                and row["status"] in ("open", "acknowledged")
            ):
                row["status"] = "resolved"
                row["resolve_note"] = note
                row["resolved_by"] = "system_auto_resolve"
                row["resolved_at"] = datetime.now(UTC)
                out.append(dict(row))
        return out


class _FakeWS:
    def __init__(self) -> None:
        self.patient_events: list[dict[str, Any]] = []
        self.alert_events: list[dict[str, Any]] = []

    async def broadcast_to_patient(self, _pid: str, msg: dict[str, Any]) -> None:
        self.patient_events.append(msg)

    async def broadcast_alerts(self, msg: dict[str, Any]) -> None:
        self.alert_events.append(msg)


def test_vital_rule_thresholds_normal_warning_critical() -> None:
    normal = evaluate_vital_rules(
        patient_id="p1",
        patient_code="DEMO-1",
        data_source="simulated",
        reading={"hr": 75, "spo2": 98, "temp_c": 36.8, "rr": 15, "sys_bp": 118, "dias_bp": 76},
    )
    assert normal == []

    warn = evaluate_vital_rules(
        patient_id="p1",
        patient_code="DEMO-1",
        data_source="simulated",
        reading={"hr": 112, "spo2": 93.0, "temp_c": 38.4, "rr": 22, "sys_bp": 95, "dias_bp": 45},
    )
    assert len(warn) == 6
    assert all(a.severity == AlertSeverityEnum.WARNING for a in warn)
    assert all(a.message.startswith("Simulated ") for a in warn)

    crit = evaluate_vital_rules(
        patient_id="p1",
        patient_code="DEMO-1",
        data_source="simulated",
        reading={"hr": 145, "spo2": 87.0, "temp_c": 39.8, "rr": 30, "sys_bp": 80, "dias_bp": 35},
    )
    assert len(crit) == 6
    assert all(a.severity == AlertSeverityEnum.CRITICAL for a in crit)


def test_anomaly_and_model_risk_triggers() -> None:
    assert (
        evaluate_anomaly_trigger(
            patient_id="p1",
            patient_code="DEMO-1",
            data_source="simulated",
            model_name="isolation_forest_vitals",
            anomaly_score=0.08,
            is_anomaly=False,
            decision_threshold=0.0,
        )
        is None
    )

    single = evaluate_anomaly_trigger(
        patient_id="p1",
        patient_code="DEMO-1",
        data_source="simulated",
        model_name="isolation_forest_vitals",
        anomaly_score=-0.04,
        is_anomaly=True,
        decision_threshold=0.0,
        consecutive_anomalies=1,
        contributing_vitals=["spo2", "hr"],
    )
    assert single is not None and single.severity == AlertSeverityEnum.WARNING
    assert single.source_type == AlertSourceTypeEnum.ANOMALY

    sustained = evaluate_anomaly_trigger(
        patient_id="p1",
        patient_code="DEMO-1",
        data_source="simulated",
        model_name="isolation_forest_vitals",
        anomaly_score=-0.04,
        is_anomaly=True,
        decision_threshold=0.0,
        consecutive_anomalies=2,
    )
    assert sustained is not None and sustained.severity == AlertSeverityEnum.CRITICAL

    jump = evaluate_model_risk_trigger(
        patient_id="p1",
        patient_code="DEMO-1",
        data_source="simulated",
        model_name="xgboost_outcome",
        risk_score=0.52,
        threshold_used=0.50,
        previous_risk_score=0.30,
    )
    assert jump is not None and jump.severity == AlertSeverityEnum.CRITICAL
    assert jump.source_type == AlertSourceTypeEnum.MODEL_RISK


def test_cooldown_dedupe_escalation_bypass_ack_and_auto_resolve() -> None:
    async def _run() -> None:
        repo = _FakeAlertRepo()
        ws = _FakeWS()
        svc = AlertService(
            repo,  # type: ignore[arg-type]
            ws,  # type: ignore[arg-type]
            cooldown_warning_sec=120,
            cooldown_critical_sec=60,
            auto_resolve_normal_readings=3,
        )
        t0 = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)

        # 1st warning -> alert_created
        a1 = await svc.evaluate_and_emit_vital_alerts(
            patient_id="p1",
            patient_code="D1",
            data_source="simulated",
            reading={"spo2": 93.0},
            now=t0,
        )
        assert len(a1) == 1 and a1[0].occurrence_count == 1
        assert ws.alert_events[-1]["event"] == "alert_created"

        # Repeated warning 10s later -> deduplicated inside cooldown
        a2 = await svc.evaluate_and_emit_vital_alerts(
            patient_id="p1",
            patient_code="D1",
            data_source="simulated",
            reading={"spo2": 92.8},
            now=t0 + timedelta(seconds=10),
        )
        assert a2[0].id == a1[0].id
        assert a2[0].occurrence_count == 2
        assert ws.alert_events[-1]["event"] == "alert_updated"

        # Escalation warning -> critical 15s later -> bypasses warning cooldown!
        a3 = await svc.evaluate_and_emit_vital_alerts(
            patient_id="p1",
            patient_code="D1",
            data_source="simulated",
            reading={"spo2": 88.0},
            now=t0 + timedelta(seconds=15),
        )
        assert a3[0].id != a1[0].id
        assert a3[0].severity == AlertSeverityEnum.CRITICAL
        assert ws.alert_events[-1]["event"] == "alert_created"

        # Acknowledge critical alert
        acked = await svc.acknowledge_alert(
            a3[0].id,
            AlertAcknowledgeRequest(acknowledged_by="demo-nurse", note="Checking simulated feed"),
        )
        assert acked.status == AlertStatusEnum.ACKNOWLEDGED
        assert acked.acknowledged_by == "demo-nurse"

        # 3 consecutive normal readings -> auto-resolve open/acked rule alerts
        normal = {"hr": 75, "spo2": 98}
        assert (
            await svc.evaluate_and_emit_vital_alerts(
                patient_id="p1",
                patient_code="D1",
                data_source="simulated",
                reading=normal,
                now=t0 + timedelta(seconds=30),
            )
            == []
        )
        assert (
            await svc.evaluate_and_emit_vital_alerts(
                patient_id="p1",
                patient_code="D1",
                data_source="simulated",
                reading=normal,
                now=t0 + timedelta(seconds=32),
            )
            == []
        )
        resolved = await svc.evaluate_and_emit_vital_alerts(
            patient_id="p1",
            patient_code="D1",
            data_source="simulated",
            reading=normal,
            now=t0 + timedelta(seconds=34),
        )
        assert len(resolved) == 2
        assert all(r.status == AlertStatusEnum.RESOLVED for r in resolved)

        # Manual resolve check on a new alert
        fresh = await svc.evaluate_and_emit_vital_alerts(
            patient_id="p1",
            patient_code="D1",
            data_source="simulated",
            reading={"hr": 140},
            now=t0 + timedelta(seconds=60),
        )
        manual = await svc.resolve_alert(fresh[0].id, AlertResolveRequest(resolved_by="demo-user"))
        assert manual.status == AlertStatusEnum.RESOLVED

    asyncio.run(_run())

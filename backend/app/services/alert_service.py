"""Alert engine service: cooldown/deduplication, escalation bypass, ack/resolve, WS push."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from app.core.config import DISCLAIMER
from app.core.exceptions import NotFoundError
from app.schemas.alert import (
    AlertAcknowledgeRequest,
    AlertResolveRequest,
    AlertResponse,
    AlertSeverityEnum,
    AlertStatusEnum,
)
from app.schemas.vitals import DataSourceEnum, WebSocketEnvelope
from app.services.alert_rules import CandidateAlert, evaluate_vital_rules

if TYPE_CHECKING:
    from app.db.repositories.alert_repository import AlertRepository
    from app.websocket.manager import ConnectionManager


class AlertService:
    """Evaluates multi-source alerts with cooldown, escalation, and WebSocket push."""

    def __init__(
        self,
        repository: AlertRepository,
        ws_manager: ConnectionManager,
        *,
        cooldown_info_sec: int = 300,
        cooldown_warning_sec: int = 120,
        cooldown_critical_sec: int = 60,
        auto_resolve_normal_readings: int = 5,
    ) -> None:
        self._repo = repository
        self._ws = ws_manager
        self._cooldowns = {
            AlertSeverityEnum.INFO: cooldown_info_sec,
            AlertSeverityEnum.WARNING: cooldown_warning_sec,
            AlertSeverityEnum.CRITICAL: cooldown_critical_sec,
        }
        self._auto_resolve_n = auto_resolve_normal_readings
        self._normal_streak: dict[str, int] = {}

    async def _broadcast_alert(self, event: str, alert: AlertResponse) -> None:
        ds = (
            DataSourceEnum.SIMULATED
            if alert.data_source == "simulated"
            else DataSourceEnum.MANUAL
        )
        frame = WebSocketEnvelope(
            event=event,
            timestamp=datetime.now(UTC),
            data_source=ds,
            disclaimer=DISCLAIMER,
            payload=alert.model_dump(mode="json"),
        ).model_dump(mode="json")
        await self._ws.broadcast_to_patient(alert.patient_id, frame)
        await self._ws.broadcast_alerts(frame)

    async def process_candidate(
        self,
        candidate: CandidateAlert,
        *,
        now: datetime | None = None,
    ) -> AlertResponse:
        """Persist candidate alert respecting cooldown deduplication & escalation bypass."""
        ts = now or datetime.now(UTC)
        existing = await self._repo.find_open_by_dedupe_key(
            candidate.patient_id, candidate.dedupe_key
        )
        cooldown_sec = self._cooldowns.get(candidate.severity, 120)

        # Escalation bypass: `warning -> critical` uses a distinct dedupe_key so it never
        # gets suppressed by an existing warning cooldown.
        if existing is not None:
            last_triggered = existing["triggered_at"]
            if last_triggered.tzinfo is None:
                last_triggered = last_triggered.replace(tzinfo=UTC)
            elapsed = (ts - last_triggered).total_seconds()
            if elapsed < cooldown_sec:
                updated = await self._repo.increment_occurrence(
                    existing["id"],
                    last_seen_at=ts,
                    trigger_value=candidate.trigger_value,
                    message=candidate.message,
                )
                alert = AlertResponse.model_validate(updated)
                await self._broadcast_alert("alert_updated", alert)
                return alert

        doc = {
            "patient_id": candidate.patient_id,
            "patient_code": candidate.patient_code,
            "data_source": candidate.data_source,
            "dedupe_key": candidate.dedupe_key,
            "source_type": candidate.source_type.value,
            "rule_or_model": candidate.rule_or_model,
            "severity": candidate.severity.value,
            "message": candidate.message,
            "trigger_value": candidate.trigger_value,
            "threshold": candidate.threshold,
            "status": AlertStatusEnum.OPEN.value,
            "occurrence_count": 1,
            "triggered_at": ts,
            "last_seen_at": ts,
            "acknowledged_by": None,
            "acknowledged_at": None,
            "acknowledge_note": None,
            "resolved_by": None,
            "resolved_at": None,
            "resolve_note": None,
            "disclaimer": DISCLAIMER,
        }
        created = await self._repo.insert_one(doc)
        alert = AlertResponse.model_validate(created)
        await self._broadcast_alert("alert_created", alert)
        return alert

    async def evaluate_and_emit_vital_alerts(
        self,
        *,
        patient_id: str,
        patient_code: str,
        data_source: str,
        reading: dict[str, Any],
        now: datetime | None = None,
    ) -> list[AlertResponse]:
        """Evaluate rule thresholds on an incoming vital reading and manage auto-resolve."""
        candidates = evaluate_vital_rules(
            patient_id=patient_id,
            patient_code=patient_code,
            data_source=data_source,
            reading=reading,
        )
        if candidates:
            self._normal_streak[patient_id] = 0
            return [await self.process_candidate(c, now=now) for c in candidates]

        # Track consecutive normal readings to auto-resolve open rule alerts cleanly.
        streak = self._normal_streak.get(patient_id, 0) + 1
        self._normal_streak[patient_id] = streak
        if streak >= self._auto_resolve_n:
            resolved_docs = await self._repo.resolve_open_rule_alerts(
                patient_id,
                note=f"Auto-resolved after {streak} consecutive normal readings.",
            )
            self._normal_streak[patient_id] = 0
            resolved_alerts = [AlertResponse.model_validate(d) for d in resolved_docs]
            for alert in resolved_alerts:
                await self._broadcast_alert("alert_updated", alert)
            return resolved_alerts
        return []

    async def list_alerts(
        self,
        *,
        patient_id: str | None = None,
        severity: AlertSeverityEnum | None = None,
        status: AlertStatusEnum | None = None,
        limit: int = 100,
    ) -> list[AlertResponse]:
        docs = await self._repo.list_alerts(
            patient_id=patient_id,
            severity=severity.value if severity else None,
            status=status.value if status else None,
            limit=limit,
        )
        return [AlertResponse.model_validate(d) for d in docs]

    async def acknowledge_alert(
        self, alert_id: str, payload: AlertAcknowledgeRequest
    ) -> AlertResponse:
        existing = await self._repo.get_by_id(alert_id)
        if existing is None:
            raise NotFoundError(f"Alert '{alert_id}' not found.", details={"alert_id": alert_id})
        updated = await self._repo.update_fields(
            alert_id,
            {
                "status": AlertStatusEnum.ACKNOWLEDGED.value,
                "acknowledged_by": payload.acknowledged_by,
                "acknowledged_at": datetime.now(UTC),
                "acknowledge_note": payload.note,
            },
        )
        alert = AlertResponse.model_validate(updated)
        await self._broadcast_alert("alert_updated", alert)
        return alert

    async def resolve_alert(self, alert_id: str, payload: AlertResolveRequest) -> AlertResponse:
        existing = await self._repo.get_by_id(alert_id)
        if existing is None:
            raise NotFoundError(f"Alert '{alert_id}' not found.", details={"alert_id": alert_id})
        updated = await self._repo.update_fields(
            alert_id,
            {
                "status": AlertStatusEnum.RESOLVED.value,
                "resolved_by": payload.resolved_by,
                "resolved_at": datetime.now(UTC),
                "resolve_note": payload.note,
            },
        )
        alert = AlertResponse.model_validate(updated)
        await self._broadcast_alert("alert_updated", alert)
        return alert

"""Patient history aggregation and CSV/JSON export service (Phase 10)."""

from __future__ import annotations

import csv
import io
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from app.core.config import DISCLAIMER
from app.core.exceptions import NotFoundError
from app.schemas.report import PatientReportSummary, VitalStatSummary

if TYPE_CHECKING:
    from app.db.repositories.alert_repository import AlertRepository
    from app.db.repositories.anomaly_repository import AnomalyRepository
    from app.db.repositories.patient_repository import PatientRepository
    from app.db.repositories.prediction_repository import PredictionRepository
    from app.db.repositories.vitals_repository import VitalsRepository

VITAL_KEYS: tuple[str, ...] = ("hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp", "map_mmhg")


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * (pct / 100.0)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_vals[low]
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * (rank - low)


def compute_vital_stats(vitals: list[dict[str, Any]]) -> list[VitalStatSummary]:
    """Compute min, mean, max, and p95 per vital parameter across a window."""
    summaries: list[VitalStatSummary] = []
    for key in VITAL_KEYS:
        vals = sorted(
            float(row[key])
            for row in vitals
            if row.get(key) is not None
        )
        if not vals:
            summaries.append(VitalStatSummary(vital=key, count=0))
            continue
        summaries.append(
            VitalStatSummary(
                vital=key,
                count=len(vals),
                min=round(vals[0], 2),
                mean=round(sum(vals) / len(vals), 2),
                max=round(vals[-1], 2),
                p95=round(_percentile(vals, 95.0), 2),
            )
        )
    return summaries


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (`=`, `+`, `-`, `@`, tab, CR)."""
    if isinstance(value, str) and value and value[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def render_vitals_csv(summary: PatientReportSummary) -> str:
    """Render vitals window as CSV with explicit disclaimer and provenance headers."""
    buffer = io.StringIO()
    buffer.write(
        f"# MediWatch AI Report – Patient {_sanitize_csv_cell(summary.patient_code)} "
        f"({_sanitize_csv_cell(summary.patient_name)})\n"
    )
    buffer.write(f"# Data Source: {summary.data_source.upper()}\n")
    buffer.write(f"# Generated At (UTC): {summary.generated_at.isoformat()}\n")
    buffer.write(f"# Disclaimer: {DISCLAIMER}\n")
    if summary.model_versions_used:
        buffer.write(f"# Models Used: {', '.join(summary.model_versions_used)}\n")

    fieldnames = [
        "timestamp",
        "patient_code",
        "data_source",
        "scenario",
        "hr",
        "spo2",
        "temp_c",
        "rr",
        "sys_bp",
        "dias_bp",
        "map_mmhg",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in summary.vitals:
        out = {k: _sanitize_csv_cell(v) for k, v in row.items()}
        ts = out.get("timestamp")
        if isinstance(ts, datetime):
            out["timestamp"] = ts.isoformat()
        writer.writerow(out)
    return buffer.getvalue()


class ReportService:
    """Aggregates vitals, predictions, anomalies, and alerts into auditable reports."""

    def __init__(
        self,
        patient_repo: PatientRepository,
        vitals_repo: VitalsRepository,
        prediction_repo: PredictionRepository,
        anomaly_repo: AnomalyRepository,
        alert_repo: AlertRepository,
    ) -> None:
        self._patients = patient_repo
        self._vitals = vitals_repo
        self._predictions = prediction_repo
        self._anomalies = anomaly_repo
        self._alerts = alert_repo

    async def build_summary(
        self,
        patient_id: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 1000,
    ) -> PatientReportSummary:
        patient = await self._patients.get_by_id(patient_id)
        if patient is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )

        vitals = await self._vitals.list_for_patient(patient_id, start=start, end=end, limit=limit)
        predictions = await self._predictions.list_for_patient(
            patient_id, start=start, end=end, limit=limit
        )
        anomalies = await self._anomalies.list_for_patient(
            patient_id, start=start, end=end, limit=limit
        )
        alerts = await self._alerts.list_alerts(patient_id=patient_id, limit=limit)

        alert_counts = {"info": 0, "warning": 0, "critical": 0}
        for alert in alerts:
            sev = str(alert.get("severity", "info"))
            if sev in alert_counts:
                alert_counts[sev] += 1

        versions = sorted(
            {
                f"{row.get('model_name')}@{row.get('model_version')}"
                for row in (*predictions, *anomalies)
                if row.get("model_name") and row.get("model_version")
            }
        )
        data_source = vitals[-1].get("data_source", "simulated") if vitals else "simulated"

        return PatientReportSummary(
            generated_at=datetime.now(UTC),
            patient_id=patient_id,
            patient_code=patient["patient_code"],
            patient_name=patient["full_name"],
            window_start=start or (vitals[0]["timestamp"] if vitals else None),
            window_end=end or (vitals[-1]["timestamp"] if vitals else None),
            data_source=data_source,
            total_readings=len(vitals),
            vital_stats=compute_vital_stats(vitals),
            prediction_count=len(predictions),
            anomaly_count=sum(1 for a in anomalies if a.get("is_anomaly")),
            alert_counts_by_severity=alert_counts,
            model_versions_used=versions,
            vitals=vitals,
            predictions=predictions,
            anomalies=anomalies,
            alerts=alerts,
            disclaimer=DISCLAIMER,
        )

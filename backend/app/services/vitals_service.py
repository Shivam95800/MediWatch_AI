"""Business logic for vitals validation, persistence, history, and live streaming."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from app.core.config import DISCLAIMER
from app.core.exceptions import NotFoundError
from app.db.repositories.patient_repository import PatientRepository
from app.db.repositories.vitals_repository import VitalsRepository
from app.schemas.vitals import (
    VitalBatchCreate,
    VitalBatchResponse,
    VitalReadingCreate,
    VitalReadingResponse,
    WebSocketEnvelope,
)
from app.websocket.manager import ConnectionManager


class VitalsService:
    """Coordinates patient verification, time-series storage, and WebSocket pushes."""

    def __init__(
        self,
        patient_repo: PatientRepository,
        vitals_repo: VitalsRepository,
        manager: ConnectionManager,
        alert_service: Any | None = None,
    ) -> None:
        self._patient_repo = patient_repo
        self._vitals_repo = vitals_repo
        self._ws = manager
        self._alert_service = alert_service

    async def _require_patient(self, patient_id: str) -> dict[str, Any]:
        patient = await self._patient_repo.get_by_id(patient_id)
        if patient is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )
        return patient

    def _build_record(self, payload: VitalReadingCreate, patient_code: str) -> dict[str, Any]:
        return {
            "patient_id": payload.patient_id,
            "patient_code": patient_code,
            "timestamp": payload.timestamp,
            "data_source": payload.data_source.value,
            "scenario": payload.scenario.value if payload.scenario else None,
            "hr": payload.hr,
            "spo2": payload.spo2,
            "temp_c": payload.temp_c,
            "rr": payload.rr,
            "sys_bp": payload.sys_bp,
            "dias_bp": payload.dias_bp,
            "map_mmhg": payload.map_mmhg,
            "missing_fields": payload.missing_fields,
        }

    async def _publish_reading(self, reading: VitalReadingResponse) -> None:
        patient_frame = WebSocketEnvelope(
            event="vital_reading",
            timestamp=reading.timestamp,
            data_source=reading.data_source,
            disclaimer=DISCLAIMER,
            payload=reading.model_dump(mode="json"),
        ).model_dump(mode="json")
        await self._ws.broadcast_to_patient(reading.patient_id, patient_frame)

        dashboard_frame = WebSocketEnvelope(
            event="patient_heartbeat",
            timestamp=reading.timestamp,
            data_source=reading.data_source,
            disclaimer=DISCLAIMER,
            payload={
                "patient_id": reading.patient_id,
                "patient_code": reading.patient_code,
                "scenario": reading.scenario.value if reading.scenario else None,
                "hr": reading.hr,
                "spo2": reading.spo2,
                "temp_c": reading.temp_c,
                "rr": reading.rr,
                "sys_bp": reading.sys_bp,
                "dias_bp": reading.dias_bp,
            },
        ).model_dump(mode="json")
        await self._ws.broadcast_dashboard(dashboard_frame)

    async def ingest_reading(self, payload: VitalReadingCreate) -> VitalReadingResponse:
        """Validate patient ownership, persist vital reading, and broadcast live."""
        patient = await self._require_patient(payload.patient_id)
        record = self._build_record(payload, patient["patient_code"])
        saved = await self._vitals_repo.insert_one(record)
        response = VitalReadingResponse.model_validate(saved)
        await self._publish_reading(response)
        if self._alert_service is not None:
            await self._alert_service.evaluate_and_emit_vital_alerts(
                patient_id=response.patient_id,
                patient_code=response.patient_code,
                data_source=response.data_source.value,
                reading=record,
                now=response.timestamp,
            )
        return response

    async def ingest_batch(self, batch: VitalBatchCreate) -> VitalBatchResponse:
        """Persist a batch of validated vital readings and broadcast the latest per patient."""
        patient_cache: dict[str, dict[str, Any]] = {}
        records: list[dict[str, Any]] = []
        rejected = 0

        for item in batch.readings:
            if item.patient_id not in patient_cache:
                try:
                    patient_cache[item.patient_id] = await self._require_patient(item.patient_id)
                except NotFoundError:
                    rejected += 1
                    continue
            records.append(self._build_record(item, patient_cache[item.patient_id]["patient_code"]))

        saved_docs = await self._vitals_repo.insert_many(records)
        responses = [VitalReadingResponse.model_validate(doc) for doc in saved_docs]

        # Broadcast only the most recent reading per patient to avoid flooding clients.
        latest_by_patient: dict[str, VitalReadingResponse] = {}
        for resp in responses:
            prev = latest_by_patient.get(resp.patient_id)
            if prev is None or resp.timestamp >= prev.timestamp:
                latest_by_patient[resp.patient_id] = resp
        for resp in latest_by_patient.values():
            await self._publish_reading(resp)

        return VitalBatchResponse(
            accepted=len(responses),
            rejected=rejected,
            items=responses,
        )

    async def get_patient_vitals(
        self,
        patient_id: str,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 200,
    ) -> list[VitalReadingResponse]:
        """Return chronological vital readings for a patient."""
        await self._require_patient(patient_id)
        docs = await self._vitals_repo.list_for_patient(
            patient_id,
            start=start,
            end=end,
            limit=limit,
        )
        return [VitalReadingResponse.model_validate(doc) for doc in docs]

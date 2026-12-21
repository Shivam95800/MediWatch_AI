"""Async background manager running per-patient labelled vitals simulations."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from app.schemas.simulator import SimulatorSessionStatus
from app.schemas.vitals import DataSourceEnum, ScenarioEnum, VitalReadingCreate
from app.simulator.generator import VitalsSimulator

if TYPE_CHECKING:
    from app.services.vitals_service import VitalsService

logger = logging.getLogger("mediwatch.simulator.manager")


@dataclass
class _ActiveSession:
    patient_id: str
    scenario: ScenarioEnum
    interval_seconds: float
    total_steps: int
    started_at: datetime
    task: asyncio.Task[None]
    ticks_emitted: int = 0


class SimulatorManager:
    """Tracks background `asyncio.Task` streams strictly tagged `data_source="simulated"`."""

    def __init__(self) -> None:
        self._sessions: dict[str, _ActiveSession] = {}

    async def _run_loop(
        self,
        session: _ActiveSession,
        vitals_service: VitalsService,
        seed: int | None,
    ) -> None:
        gen = VitalsSimulator(
            patient_id=session.patient_id,
            scenario=session.scenario,
            total_steps=session.total_steps,
            seed=seed,
            step_seconds=session.interval_seconds,
        )
        try:
            for _ in range(session.total_steps):
                raw = gen.next_reading()
                reading = VitalReadingCreate(
                    patient_id=raw["patient_id"],
                    timestamp=datetime.now(UTC),
                    data_source=DataSourceEnum.SIMULATED,
                    scenario=ScenarioEnum(raw["scenario"]),
                    hr=raw["hr"],
                    spo2=raw["spo2"],
                    temp_c=raw["temp_c"],
                    rr=raw["rr"],
                    sys_bp=raw["sys_bp"],
                    dias_bp=raw["dias_bp"],
                )
                await vitals_service.ingest_reading(reading)
                session.ticks_emitted += 1
                await asyncio.sleep(session.interval_seconds)
        except asyncio.CancelledError:
            logger.info("simulator_session_cancelled", extra={"patient_id": session.patient_id})
            raise
        except Exception:
            logger.exception("simulator_session_failed", extra={"patient_id": session.patient_id})
        finally:
            current = self._sessions.get(session.patient_id)
            if current is session:
                self._sessions.pop(session.patient_id, None)

    async def start(
        self,
        *,
        patient_id: str,
        scenario: ScenarioEnum,
        interval_seconds: float,
        total_steps: int,
        vitals_service: VitalsService,
        seed: int | None = None,
    ) -> SimulatorSessionStatus:
        """Start (or replace/switch) a patient's simulated vitals stream."""
        await self.stop(patient_id)
        now = datetime.now(UTC)
        placeholder = asyncio.create_task(asyncio.sleep(0))
        session = _ActiveSession(
            patient_id=patient_id,
            scenario=scenario,
            interval_seconds=interval_seconds,
            total_steps=total_steps,
            started_at=now,
            task=placeholder,
        )
        await placeholder
        session.task = asyncio.create_task(self._run_loop(session, vitals_service, seed))
        self._sessions[patient_id] = session
        logger.info(
            "simulator_session_started",
            extra={
                "patient_id": patient_id,
                "scenario": scenario.value,
                "data_source": "simulated",
            },
        )
        return self._to_status(session)

    async def stop(self, patient_id: str) -> bool:
        """Stop an active stream for `patient_id`. Returns True if a task was cancelled."""
        session = self._sessions.pop(patient_id, None)
        if session is None:
            return False
        session.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await session.task
        return True

    async def stop_all(self) -> None:
        """Cancel all running simulator streams cleanly during shutdown."""
        for pid in list(self._sessions.keys()):
            await self.stop(pid)

    @staticmethod
    def _to_status(session: _ActiveSession) -> SimulatorSessionStatus:
        return SimulatorSessionStatus(
            patient_id=session.patient_id,
            running=not session.task.done(),
            scenario=session.scenario,
            interval_seconds=session.interval_seconds,
            ticks_emitted=session.ticks_emitted,
            total_steps=session.total_steps,
            data_source="simulated",
            started_at=session.started_at,
        )

    def list_statuses(self) -> list[SimulatorSessionStatus]:
        return [self._to_status(s) for s in self._sessions.values()]


simulator_manager = SimulatorManager()

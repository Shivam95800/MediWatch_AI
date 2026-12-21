"""Unit tests for the in-app SimulatorManager (start/switch/stop/simulated tagging)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas.simulator import SimulatorControlRequest  # noqa: E402
from app.schemas.vitals import DataSourceEnum, ScenarioEnum  # noqa: E402
from app.simulator.manager import SimulatorManager  # noqa: E402


class _FakeVitalsService:
    def __init__(self) -> None:
        self.received: list[Any] = []

    async def ingest_reading(self, reading: Any) -> Any:
        self.received.append(reading)
        return reading


def test_simulator_manager_start_switch_and_stop() -> None:
    async def _run() -> None:
        mgr = SimulatorManager()
        svc = _FakeVitalsService()

        st = await mgr.start(
            patient_id="p1",
            scenario=ScenarioEnum.STABLE,
            interval_seconds=0.05,
            total_steps=20,
            vitals_service=svc,  # type: ignore[arg-type]
            seed=42,
        )
        assert st.running is True
        assert st.data_source == "simulated"
        await asyncio.sleep(0.14)
        assert len(svc.received) >= 2
        assert all(r.data_source == DataSourceEnum.SIMULATED for r in svc.received)

        # Switch scenario on the fly
        st2 = await mgr.start(
            patient_id="p1",
            scenario=ScenarioEnum.SUDDEN_EVENT,
            interval_seconds=0.05,
            total_steps=20,
            vitals_service=svc,  # type: ignore[arg-type]
            seed=7,
        )
        assert st2.scenario == ScenarioEnum.SUDDEN_EVENT
        await asyncio.sleep(0.12)
        assert any(r.scenario == ScenarioEnum.SUDDEN_EVENT for r in svc.received)

        stopped = await mgr.stop("p1")
        assert stopped is True
        assert mgr.list_statuses() == []

    asyncio.run(_run())


def test_simulator_control_request_bounds() -> None:
    req = SimulatorControlRequest(
        patient_id="p1",
        action="switch",
        scenario=ScenarioEnum.GRADUAL_DETERIORATION,
        interval_seconds=1.5,
        total_steps=60,
    )
    assert req.action == "switch"
    assert req.interval_seconds == 1.5

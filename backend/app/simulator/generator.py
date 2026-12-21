"""Deterministic synthetic vital-sign generator for demo and testing.

Educational/research prototype. Not a medical device. Not for clinical use.
Every generated reading is strictly tagged `data_source="simulated"`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from app.schemas.vitals import DataSourceEnum, ScenarioEnum


@dataclass(frozen=True)
class VitalBaseline:
    """Healthy resting baseline around which simulated trajectories evolve."""

    hr: float = 76.0
    spo2: float = 98.0
    temp_c: float = 36.8
    rr: float = 15.0
    sys_bp: float = 118.0
    dias_bp: float = 76.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class VitalsSimulator:
    """Generates physiologically bounded simulated vitals across three scenarios.

    Scenarios:
    - `stable`: gentle noise around a healthy baseline.
    - `gradual_deterioration`: progressive rise in HR, RR, Temp and drop in SpO2/BP.
    - `sudden_event`: stable baseline followed by an abrupt event at `event_step`.
    """

    def __init__(
        self,
        patient_id: str,
        scenario: ScenarioEnum = ScenarioEnum.STABLE,
        *,
        baseline: VitalBaseline | None = None,
        total_steps: int = 60,
        event_step: int = 20,
        seed: int | None = None,
        start_time: datetime | None = None,
        step_seconds: float = 2.0,
    ) -> None:
        if total_steps < 1:
            raise ValueError("total_steps must be >= 1.")
        if event_step < 1:
            raise ValueError("event_step must be >= 1.")

        self.patient_id = patient_id
        self.scenario = scenario
        self.baseline = baseline or VitalBaseline()
        self.total_steps = total_steps
        self.event_step = event_step
        self.step_seconds = step_seconds
        self._start_time = start_time or datetime.now(UTC)
        self._rng = random.Random(seed)
        self._step = 0

    def _noise(self, scale: float) -> float:
        return self._rng.gauss(0.0, scale)

    def next_reading(self) -> dict[str, Any]:
        """Advance one simulation tick and return a validated reading dict."""
        step = self._step
        timestamp = self._start_time + timedelta(seconds=step * self.step_seconds)
        b = self.baseline

        if self.scenario == ScenarioEnum.STABLE:
            hr = b.hr + self._noise(2.2)
            spo2 = b.spo2 + self._noise(0.4)
            temp_c = b.temp_c + self._noise(0.08)
            rr = b.rr + self._noise(0.7)
            sys_bp = b.sys_bp + self._noise(2.8)
            dias_bp = b.dias_bp + self._noise(2.0)

        elif self.scenario == ScenarioEnum.GRADUAL_DETERIORATION:
            # Progress ramps smoothly from 0.0 -> 1.0 over total_steps.
            progress = min(1.0, step / max(1, self.total_steps - 1))
            hr = b.hr + 52.0 * progress + self._noise(2.5)
            spo2 = b.spo2 - 9.5 * progress + self._noise(0.45)
            temp_c = b.temp_c + 2.5 * progress + self._noise(0.08)
            rr = b.rr + 14.0 * progress + self._noise(0.9)
            sys_bp = b.sys_bp - 34.0 * progress + self._noise(3.0)
            dias_bp = b.dias_bp - 22.0 * progress + self._noise(2.2)

        else:  # ScenarioEnum.SUDDEN_EVENT
            if step < self.event_step:
                hr = b.hr + self._noise(2.0)
                spo2 = b.spo2 + self._noise(0.35)
                temp_c = b.temp_c + self._noise(0.06)
                rr = b.rr + self._noise(0.6)
                sys_bp = b.sys_bp + self._noise(2.5)
                dias_bp = b.dias_bp + self._noise(1.8)
            else:
                # Acute hemodynamic/respiratory drop with slight oscillation.
                after = step - self.event_step
                recovery = min(0.25, after * 0.008)
                severity = 1.0 - recovery
                hr = b.hr + 64.0 * severity + self._noise(3.5)
                spo2 = b.spo2 - 11.5 * severity + self._noise(0.6)
                temp_c = b.temp_c + 0.6 * severity + self._noise(0.1)
                rr = b.rr + 16.0 * severity + self._noise(1.1)
                sys_bp = b.sys_bp - 40.0 * severity + self._noise(3.5)
                dias_bp = b.dias_bp - 26.0 * severity + self._noise(2.5)

        hr = round(_clamp(hr, 25.0, 220.0), 1)
        spo2 = round(_clamp(spo2, 60.0, 100.0), 1)
        temp_c = round(_clamp(temp_c, 32.0, 42.5), 2)
        rr = round(_clamp(rr, 6.0, 55.0), 1)
        sys_bp = round(_clamp(sys_bp, 55.0, 250.0), 1)
        dias_bp = round(_clamp(dias_bp, 30.0, min(160.0, sys_bp - 10.0)), 1)

        self._step += 1
        return {
            "patient_id": self.patient_id,
            "timestamp": timestamp.isoformat(),
            "data_source": DataSourceEnum.SIMULATED.value,
            "scenario": self.scenario.value,
            "hr": hr,
            "spo2": spo2,
            "temp_c": temp_c,
            "rr": rr,
            "sys_bp": sys_bp,
            "dias_bp": dias_bp,
        }

    def generate(self, count: int | None = None) -> list[dict[str, Any]]:
        """Generate a batch of simulated readings."""
        n = count if count is not None else self.total_steps
        return [self.next_reading() for _ in range(n)]

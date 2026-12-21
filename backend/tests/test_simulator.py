"""Unit tests for the labelled synthetic vitals simulator."""

from __future__ import annotations

import pytest

from app.schemas.vitals import DataSourceEnum, ScenarioEnum, VitalReadingCreate
from app.simulator.generator import VitalsSimulator


@pytest.mark.parametrize("scenario", list(ScenarioEnum))
def test_every_simulated_record_is_labelled_and_valid(scenario: ScenarioEnum) -> None:
    sim = VitalsSimulator("507f1f77bcf86cd799439011", scenario=scenario, total_steps=40, seed=42)
    rows = sim.generate()
    assert len(rows) == 40
    for row in rows:
        assert row["data_source"] == DataSourceEnum.SIMULATED.value
        assert row["scenario"] == scenario.value
        # Must pass strict physiological Pydantic validation without error.
        validated = VitalReadingCreate.model_validate(row)
        assert validated.data_source == DataSourceEnum.SIMULATED


def test_simulator_seed_reproducibility() -> None:
    s1 = VitalsSimulator("p1", ScenarioEnum.GRADUAL_DETERIORATION, total_steps=10, seed=123)
    s2 = VitalsSimulator("p1", ScenarioEnum.GRADUAL_DETERIORATION, total_steps=10, seed=123)
    start = s1._start_time
    s2._start_time = start
    assert s1.generate() == s2.generate()


def test_gradual_deterioration_trends_worsen() -> None:
    sim = VitalsSimulator("p1", ScenarioEnum.GRADUAL_DETERIORATION, total_steps=50, seed=7)
    rows = sim.generate()
    early_hr = sum(r["hr"] for r in rows[:5]) / 5
    late_hr = sum(r["hr"] for r in rows[-5:]) / 5
    early_spo2 = sum(r["spo2"] for r in rows[:5]) / 5
    late_spo2 = sum(r["spo2"] for r in rows[-5:]) / 5
    early_sys = sum(r["sys_bp"] for r in rows[:5]) / 5
    late_sys = sum(r["sys_bp"] for r in rows[-5:]) / 5

    assert late_hr > early_hr + 30.0
    assert late_spo2 < early_spo2 - 5.0
    assert late_sys < early_sys - 20.0


def test_sudden_event_jumps_at_event_step() -> None:
    sim = VitalsSimulator("p1", ScenarioEnum.SUDDEN_EVENT, total_steps=30, event_step=15, seed=9)
    rows = sim.generate()
    before_hr = rows[14]["hr"]
    at_event_hr = rows[15]["hr"]
    before_spo2 = rows[14]["spo2"]
    at_event_spo2 = rows[15]["spo2"]

    assert at_event_hr > before_hr + 35.0
    assert at_event_spo2 < before_spo2 - 6.0

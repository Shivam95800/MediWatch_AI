"""Unit tests for vitals Pydantic v2 physiological validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.vitals import DataSourceEnum, VitalBatchCreate, VitalReadingCreate


def test_valid_reading_computes_map_and_missing_fields() -> None:
    reading = VitalReadingCreate(
        patient_id="507f1f77bcf86cd799439011",
        hr=82.0,
        spo2=97.5,
        temp_c=36.9,
        rr=16.0,
        sys_bp=120.0,
        dias_bp=80.0,
    )
    assert reading.data_source == DataSourceEnum.SIMULATED
    assert reading.map_mmhg == 93.3
    assert reading.missing_fields == []


def test_partial_reading_tracks_missing_fields() -> None:
    reading = VitalReadingCreate(patient_id="p1", hr=75.0, spo2=98.0)
    assert reading.map_mmhg is None
    assert reading.missing_fields == ["temp_c", "rr", "sys_bp", "dias_bp"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hr": 10.0},
        {"hr": 300.0},
        {"spo2": 40.0},
        {"spo2": 101.0},
        {"temp_c": 25.0},
        {"temp_c": 46.0},
        {"rr": 2.0},
        {"rr": 80.0},
        {"sys_bp": 30.0},
        {"sys_bp": 320.0},
        {"dias_bp": 10.0},
        {"dias_bp": 210.0},
    ],
)
def test_rejects_out_of_physiological_range(kwargs: dict) -> None:
    with pytest.raises(ValidationError):
        VitalReadingCreate(patient_id="p1", **kwargs)


def test_rejects_diastolic_gte_systolic_and_empty_reading() -> None:
    with pytest.raises(ValidationError):
        VitalReadingCreate(patient_id="p1", sys_bp=100.0, dias_bp=100.0)
    with pytest.raises(ValidationError):
        VitalReadingCreate(patient_id="p1", sys_bp=90.0, dias_bp=110.0)
    with pytest.raises(ValidationError):
        VitalReadingCreate(patient_id="p1")


def test_rejects_oversized_batch() -> None:
    items = [VitalReadingCreate(patient_id="p1", hr=72.0) for _ in range(201)]
    with pytest.raises(ValidationError):
        VitalBatchCreate(readings=items)

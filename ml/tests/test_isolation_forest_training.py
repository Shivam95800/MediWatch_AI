"""Unit tests for Phase 6 Isolation Forest training & contamination sweep (tmp_path only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.src.anomaly.train_isolation_forest import train_isolation_forest_from_frames


def _build_fixture_frames(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_patients = 60
    patients = pd.DataFrame(
        {
            "patientunitstayid": np.arange(1, n_patients + 1),
            "uniquepid": [f"P{i:03d}" for i in range(1, n_patients + 1)],
            "survived": [i % 6 != 0 for i in range(1, n_patients + 1)],
        }
    )
    rows = []
    for pid in patients["patientunitstayid"]:
        for step in range(8):
            is_extreme = step == 7 and pid % 4 == 0
            rows.append(
                {
                    "patientunitstayid": int(pid),
                    "observationoffset": step * 5,
                    "hr": 148.0 if is_extreme else float(rng.normal(76, 5)),
                    "spo2": (
                        82.0 if is_extreme else float(np.clip(rng.normal(97.5, 0.8), 94.5, 100.0))
                    ),
                    "temp_c": 39.6 if is_extreme else float(rng.normal(36.8, 0.2)),
                    "rr": 32.0 if is_extreme else float(rng.normal(15, 1.5)),
                    "sys_bp": 78.0 if is_extreme else float(rng.normal(118, 6)),
                    "dias_bp": 45.0 if is_extreme else float(rng.normal(76, 4)),
                }
            )
    return patients, pd.DataFrame(rows)


def test_isolation_forest_trains_sweeps_contamination_and_exports_bundle(tmp_path: Path) -> None:
    patients, vitals = _build_fixture_frames()
    cfg = {
        "model_name": "isolation_forest_vitals",
        "model_version": "v1.0.0-test",
        "random_seed": 42,
        "paths": {
            "artifacts_dir": str(tmp_path / "artifacts"),
            "model_cards_dir": str(tmp_path / "cards"),
        },
        "normal_reference_bounds": {
            "hr": [55.0, 100.0],
            "spo2": [94.0, 100.0],
            "temp_c": [36.0, 37.8],
            "rr": [10.0, 20.0],
            "sys_bp": [95.0, 140.0],
            "dias_bp": [60.0, 90.0],
        },
        "features": [
            "hr",
            "spo2",
            "temp_c",
            "rr",
            "sys_bp",
            "dias_bp",
            "shock_index",
            "pulse_pressure",
            "delta_hr",
            "delta_spo2",
            "delta_sys_bp",
        ],
        "isolation_forest": {
            "n_estimators": 60,
            "max_samples": "auto",
            "contamination_grid": [0.01, 0.02, 0.05],
            "default_contamination": 0.02,
            "max_train_rows": 5000,
        },
    }

    meta = train_isolation_forest_from_frames(
        patients,
        vitals,
        config=cfg,
        dataset_label="unit-test-fixture",
        config_path="fixture.yaml",
    )
    assert meta["contamination"] == 0.02
    assert len(meta["contamination_sweep"]) == 3
    assert meta["is_active"] is True

    out_dir = tmp_path / "artifacts" / "isolation_forest_vitals" / "v1.0.0-test"
    for fname in ("model.joblib", "preprocessor.joblib", "feature_schema.json", "metadata.json"):
        assert (out_dir / fname).exists()

    saved_meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert saved_meta["metrics"]["normal_false_alarm_rate"] is not None

    card_path = tmp_path / "cards" / "isolation_forest_vitals_v1.0.0-test.md"
    assert card_path.exists()
    assert "heuristic z-deviation" in card_path.read_text(encoding="utf-8")

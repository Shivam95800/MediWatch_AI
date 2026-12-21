"""Tests for backend IsolationForestPredictor: missing artifact 503, schema check, scoring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.exceptions import ModelNotAvailableError  # noqa: E402
from app.inference.base import compute_schema_sha256  # noqa: E402
from app.inference.isolation_forest_predictor import IsolationForestPredictor  # noqa: E402

FEATURES = [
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
]


def _export_temp_iforest_bundle(root: Path, version: str = "v1.0.0-test") -> Path:
    rng = np.random.default_rng(7)
    # Normal resting cluster centered on healthy vitals
    x = np.column_stack(
        [
            rng.normal(76, 4, 150),
            rng.normal(98, 0.5, 150),
            rng.normal(36.8, 0.2, 150),
            rng.normal(15, 1.0, 150),
            rng.normal(118, 5, 150),
            rng.normal(76, 3, 150),
            rng.normal(0.64, 0.05, 150),
            rng.normal(42, 4, 150),
            rng.normal(0, 1.5, 150),
            rng.normal(0, 0.3, 150),
            rng.normal(0, 2.0, 150),
        ]
    )
    imputer = SimpleImputer(strategy="median").fit(x)
    scaler = StandardScaler().fit(imputer.transform(x))
    model = IsolationForest(n_estimators=60, contamination=0.02, random_state=7, n_jobs=1)
    model.fit(scaler.transform(imputer.transform(x)))

    ref_stats = {
        name: {
            "median": float(np.median(x[:, i])),
            "iqr": float(max(1e-3, np.subtract(*np.percentile(x[:, i], [75, 25])))),
        }
        for i, name in enumerate(FEATURES)
    }

    out_dir = root / "isolation_forest_vitals" / version
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    joblib.dump(
        {"imputer": imputer, "scaler": scaler, "reference_stats": ref_stats},
        out_dir / "preprocessor.joblib",
    )
    schema = {
        "feature_names": FEATURES,
        "n_features": len(FEATURES),
        "sha256": compute_schema_sha256(FEATURES),
    }
    (out_dir / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    meta = {
        "model_name": "isolation_forest_vitals",
        "version": version,
        "framework": "scikit-learn",
        "training_dataset": "unit-test-fixture",
        "decision_threshold": 0.0,
        "metrics": {},
        "is_active": True,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return out_dir


def test_missing_iforest_artifact_returns_503(tmp_path: Path) -> None:
    predictor = IsolationForestPredictor(artifacts_root=tmp_path)
    status = predictor.load()
    assert status.status == "unavailable"
    with pytest.raises(ModelNotAvailableError) as exc_info:
        predictor.score([{"hr": 76, "spo2": 98}])
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "model_not_available"


def test_iforest_corrupted_schema_fails_closed(tmp_path: Path) -> None:
    out_dir = _export_temp_iforest_bundle(tmp_path)
    schema_path = out_dir / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["sha256"] = "f" * 64
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    predictor = IsolationForestPredictor(artifacts_root=tmp_path)
    status = predictor.load()
    assert status.status == "error"
    assert not predictor.is_ready()


def test_iforest_flags_extreme_window_below_normal(tmp_path: Path) -> None:
    _export_temp_iforest_bundle(tmp_path)
    predictor = IsolationForestPredictor(artifacts_root=tmp_path)
    assert predictor.load().status == "loaded"

    normal = predictor.score(
        [
            {"hr": 75, "spo2": 98, "temp_c": 36.8, "rr": 15, "sys_bp": 118, "dias_bp": 76},
            {"hr": 76, "spo2": 98, "temp_c": 36.8, "rr": 15, "sys_bp": 119, "dias_bp": 77},
        ]
    )
    extreme = predictor.score(
        [
            {"hr": 78, "spo2": 97, "temp_c": 36.9, "rr": 16, "sys_bp": 116, "dias_bp": 74},
            {"hr": 152, "spo2": 81, "temp_c": 39.8, "rr": 34, "sys_bp": 72, "dias_bp": 42},
        ]
    )
    assert normal.is_anomaly is False
    assert extreme.is_anomaly is True
    assert extreme.anomaly_score < normal.anomaly_score
    assert extreme.deviation_method == "heuristic_z_deviation"
    assert len(extreme.contributing_vitals) > 0

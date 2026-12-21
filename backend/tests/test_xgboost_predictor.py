"""Tests for backend XGBoostPredictor: missing artifact 503, schema check, real load."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pytest
import xgboost as xgb
from sklearn.impute import SimpleImputer

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.exceptions import ModelNotAvailableError  # noqa: E402
from app.inference.base import compute_schema_sha256  # noqa: E402
from app.inference.feature_builder import build_runtime_feature_vector  # noqa: E402
from app.inference.xgboost_predictor import XGBoostPredictor  # noqa: E402


def _export_temp_xgb_bundle(root: Path, version: str = "v1.0.0-test") -> Path:
    features = [
        "age",
        "sex",
        "hr_last",
        "hr_mean",
        "spo2_last",
        "sys_bp_last",
        "shock_index_last",
    ]
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, size=(60, len(features)))
    y = (x[:, 2] - x[:, 4] > 0).astype(int)

    imputer = SimpleImputer(strategy="median").fit(x)
    model = xgb.XGBClassifier(n_estimators=10, max_depth=2, random_state=7, n_jobs=1)
    model.fit(imputer.transform(x), y)

    out_dir = root / "xgboost_outcome" / version
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    joblib.dump(imputer, out_dir / "preprocessor.joblib")
    schema = {
        "feature_names": features,
        "sha256": compute_schema_sha256(features),
        "n_features": len(features),
    }
    (out_dir / "feature_schema.json").write_text(json.dumps(schema), encoding="utf-8")
    meta = {
        "model_name": "xgboost_outcome",
        "version": version,
        "framework": "xgboost",
        "training_dataset": "unit-test-fixture",
        "alert_threshold": 0.45,
        "metrics": {"auroc": 0.0},
        "is_active": True,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return out_dir


def test_missing_artifact_returns_unavailable_and_raises_503(tmp_path: Path) -> None:
    predictor = XGBoostPredictor(artifacts_root=tmp_path)
    status = predictor.load()
    assert status.status == "unavailable"
    assert not predictor.is_ready()

    with pytest.raises(ModelNotAvailableError) as exc_info:
        predictor.predict({"age": 60, "sex": "F"}, [{"hr": 90, "spo2": 96}])
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "model_not_available"


def test_corrupted_schema_hash_refuses_to_load(tmp_path: Path) -> None:
    bundle_dir = _export_temp_xgb_bundle(tmp_path)
    schema_path = bundle_dir / "feature_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    schema["sha256"] = "0" * 64
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    predictor = XGBoostPredictor(artifacts_root=tmp_path)
    status = predictor.load()
    assert status.status == "error"
    assert not predictor.is_ready()
    with pytest.raises(ModelNotAvailableError):
        predictor.predict({"age": 60, "sex": "M"}, [{"hr": 80}])


def test_valid_bundle_loads_and_predicts_real_model_output(tmp_path: Path) -> None:
    _export_temp_xgb_bundle(tmp_path)
    predictor = XGBoostPredictor(artifacts_root=tmp_path)
    status = predictor.load()
    assert status.status == "loaded"
    assert status.version == "v1.0.0-test"

    base = datetime.now(UTC)
    window = [
        {
            "timestamp": base + timedelta(seconds=i * 2),
            "hr": 92.0 + i,
            "spo2": 95.0 - i * 0.2,
            "temp_c": 37.5,
            "rr": 20.0,
            "sys_bp": 108.0,
            "dias_bp": 68.0,
            "map_mmhg": 81.3,
        }
        for i in range(5)
    ]
    result = predictor.predict({"age": 65, "sex": "F"}, window)
    assert result.model_name == "xgboost_outcome"
    assert result.model_version == "v1.0.0-test"
    assert 0.0 <= result.risk_score <= 1.0
    assert result.risk_band in {"low", "watch", "elevated", "high"}
    assert result.threshold_used == 0.45


def test_runtime_feature_builder_computes_clinical_ratios() -> None:
    arr, values = build_runtime_feature_vector(
        {"age": 50, "sex": "M"},
        [
            {
                "timestamp": datetime.now(UTC),
                "hr": 100.0,
                "spo2": 91.0,
                "sys_bp": 100.0,
                "dias_bp": 60.0,
            }
        ],
        ["age", "sex", "shock_index_last", "pulse_pressure_last", "spo2_deficit_last"],
    )
    assert arr.shape == (1, 5)
    assert values["age"] == 50.0
    assert values["sex"] == 1.0
    assert values["shock_index_last"] == 1.0
    assert values["pulse_pressure_last"] == 40.0
    assert values["spo2_deficit_last"] == 4.0

"""Unit tests for Phase 5 offline outcome training & evaluation (ephemeral tmp_path fixture).

Does NOT write to `ml/artifacts/` or `docs/model_cards/`. Synthetic arrays here
are strictly unit-test fixtures verifying pipeline math and contract export.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from ml.src.classical.train_outcome import train_outcome_models
from ml.src.evaluation.metrics import compute_classification_metrics, find_best_threshold
from ml.src.features.vitals_features import compute_feature_schema, save_feature_schema


def _build_fixture_split(
    rng: np.random.Generator, n_rows: int, features: list[str]
) -> pd.DataFrame:
    data: dict[str, np.ndarray] = {}
    signal = rng.normal(0, 1, size=n_rows)
    for idx, col in enumerate(features):
        noise = rng.normal(0, 1, size=n_rows)
        data[col] = signal * (0.8 if idx < 2 else 0.1) + noise
    # Inject a few NaNs to verify train-only imputer path.
    data[features[0]][:3] = np.nan
    probs = 1.0 / (1.0 + np.exp(-(signal * 1.4 - 1.2)))
    labels = (rng.random(n_rows) < probs).astype(int)
    if labels.sum() == 0:
        labels[0] = 1
    if labels.sum() == n_rows:
        labels[-1] = 0
    df = pd.DataFrame(data)
    df.insert(0, "record_id", np.arange(n_rows))
    df.insert(1, "label", labels)
    return df


def test_metrics_and_threshold_tuning() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 0.95])
    thresh = find_best_threshold(y_true, y_prob, metric="f2")
    assert 0.4 <= thresh <= 0.55
    metrics = compute_classification_metrics(y_true, y_prob, threshold=thresh)
    assert metrics["auroc"] == 1.0
    assert metrics["auprc"] == 1.0
    assert metrics["confusion_matrix"]["tp"] == 4
    assert metrics["confusion_matrix"]["fp"] == 0


def test_train_outcome_models_refuses_when_real_data_missing(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_version": "v0.0.1-test",
                "random_seed": 42,
                "dataset_name": "fixture",
                "paths": {
                    "processed_dir": str(tmp_path / "empty_processed"),
                    "artifacts_dir": str(tmp_path / "artifacts"),
                    "model_cards_dir": str(tmp_path / "cards"),
                },
                "threshold_tuning": {
                    "metric": "f2",
                    "grid_min": 0.1,
                    "grid_max": 0.9,
                    "grid_steps": 17,
                },
                "logistic_regression": {
                    "model_name": "logreg_outcome",
                    "C": 1.0,
                    "max_iter": 500,
                    "class_weight": "balanced",
                },
                "xgboost": {
                    "model_name": "xgboost_outcome",
                    "n_estimators": 20,
                    "max_depth": 2,
                    "learning_rate": 0.1,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                    "min_child_weight": 1,
                    "reg_alpha": 0.0,
                    "reg_lambda": 1.0,
                    "early_stopping_rounds": 5,
                    "eval_metric": "aucpr",
                },
                "shap": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        train_outcome_models(cfg_path)


def test_train_outcome_models_exports_valid_bundles_and_model_card(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    features = ["hr_last", "spo2_last", "age", "sex"]
    processed = tmp_path / "processed"
    processed.mkdir()
    for split, n in (("train", 120), ("val", 50), ("test", 50)):
        _build_fixture_split(rng, n, features).to_csv(
            processed / f"{split}_vitals.csv", index=False
        )

    schema = compute_feature_schema(
        features, dataset_name="fixture", window_hours=48, include_missingness=False
    )
    save_feature_schema(schema, processed / "feature_schema.json")

    artifacts = tmp_path / "artifacts"
    cards = tmp_path / "cards"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model_version": "v1.0.0-test",
                "random_seed": 42,
                "dataset_name": "fixture",
                "paths": {
                    "processed_dir": str(processed),
                    "artifacts_dir": str(artifacts),
                    "model_cards_dir": str(cards),
                },
                "threshold_tuning": {
                    "metric": "f2",
                    "grid_min": 0.1,
                    "grid_max": 0.9,
                    "grid_steps": 17,
                },
                "logistic_regression": {
                    "model_name": "logreg_outcome",
                    "C": 1.0,
                    "max_iter": 500,
                    "class_weight": "balanced",
                },
                "xgboost": {
                    "model_name": "xgboost_outcome",
                    "n_estimators": 25,
                    "max_depth": 2,
                    "learning_rate": 0.1,
                    "subsample": 0.9,
                    "colsample_bytree": 0.9,
                    "min_child_weight": 1,
                    "reg_alpha": 0.0,
                    "reg_lambda": 1.0,
                    "early_stopping_rounds": 10,
                    "eval_metric": "aucpr",
                },
                "shap": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )

    meta = train_outcome_models(cfg_path)
    assert meta["is_active"] is True
    assert meta["metrics"]["auroc"] is not None

    xgb_dir = artifacts / "xgboost_outcome" / "v1.0.0-test"
    for fname in ("model.joblib", "preprocessor.joblib", "feature_schema.json", "metadata.json"):
        assert (xgb_dir / fname).exists()

    saved_schema = json.loads((xgb_dir / "feature_schema.json").read_text(encoding="utf-8"))
    assert saved_schema["sha256"] == schema["sha256"]

    card_path = cards / "xgboost_outcome_v1.0.0-test.md"
    assert card_path.exists()
    assert "Not a medical device" in card_path.read_text(encoding="utf-8")

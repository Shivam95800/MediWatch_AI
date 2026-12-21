"""Read-only XGBoost outcome-risk predictor with optional SHAP explanations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import ModelNotAvailableError
from app.inference.artifact_loader import load_artifact_bundle
from app.inference.base import BasePredictor, FeatureContribution, ModelStatus, PredictionResult
from app.inference.feature_builder import build_runtime_feature_vector

logger = logging.getLogger("mediwatch.inference.xgboost")


def _classify_risk_band(score: float, threshold: float) -> str:
    if score >= min(0.95, threshold + 0.25):
        return "high"
    if score >= threshold:
        return "elevated"
    if score >= max(0.05, threshold * 0.6):
        return "watch"
    return "low"


class XGBoostPredictor(BasePredictor):
    """Loads a real versioned XGBoost artifact and fails loudly when unavailable."""

    model_name = "xgboost_outcome"
    task = "mortality_risk_proxy"

    def __init__(self, artifacts_root: Path, active_version: str | None = None) -> None:
        self._artifacts_root = artifacts_root
        self._active_version = active_version
        self._model: Any = None
        self._preprocessor: Any = None
        self._feature_names: list[str] = []
        self._metadata: dict[str, Any] = {}
        self._shap_explainer: Any = None
        self._status = ModelStatus(
            model_name=self.model_name,
            task=self.task,
            status="unavailable",
            reason="Not yet loaded.",
        )

    def load(self) -> ModelStatus:
        """Attempt read-only artifact load; records explicit unavailable/error status."""
        try:
            import joblib

            bundle = load_artifact_bundle(
                self._artifacts_root,
                self.model_name,
                model_filename="model.joblib",
                preprocessor_filename="preprocessor.joblib",
                active_version=self._active_version,
            )
            self._model = joblib.load(bundle.model_path)
            self._preprocessor = joblib.load(bundle.preprocessor_path)
            self._feature_names = list(bundle.feature_schema["feature_names"])
            self._metadata = bundle.metadata

            # Optional SHAP TreeExplainer for local top-5 contributors.
            try:
                import shap

                self._shap_explainer = shap.TreeExplainer(self._model)
            except Exception:
                self._shap_explainer = None

            self._status = ModelStatus(
                model_name=self.model_name,
                task=self.task,
                status="loaded",
                version=str(bundle.metadata.get("version", "unknown")),
                framework=str(bundle.metadata.get("framework", "xgboost")),
                training_dataset=bundle.metadata.get("training_dataset"),
                alert_threshold=bundle.metadata.get("alert_threshold"),
                metrics=bundle.metadata.get("metrics", {}),
            )
        except FileNotFoundError as exc:
            self._clear_state()
            self._status = ModelStatus(
                model_name=self.model_name,
                task=self.task,
                status="unavailable",
                reason=str(exc),
            )
        except Exception as exc:
            self._clear_state()
            logger.exception("xgboost_artifact_load_error")
            self._status = ModelStatus(
                model_name=self.model_name,
                task=self.task,
                status="error",
                reason=f"Failed to load artifact: {exc}",
            )
        return self._status

    def _clear_state(self) -> None:
        self._model = None
        self._preprocessor = None
        self._feature_names = []
        self._metadata = {}
        self._shap_explainer = None

    def is_ready(self) -> bool:
        return self._status.status == "loaded" and self._model is not None

    def status(self) -> ModelStatus:
        return self._status

    def predict(
        self,
        patient: dict[str, Any],
        vitals_window: list[dict[str, Any]],
    ) -> PredictionResult:
        if not self.is_ready():
            raise ModelNotAvailableError(
                self.model_name,
                reason=self._status.reason or "No trained artifact loaded.",
            )

        raw_vec, value_map = build_runtime_feature_vector(
            patient, vitals_window, self._feature_names
        )
        processed = self._preprocessor.transform(raw_vec)
        prob = float(self._model.predict_proba(processed)[0, 1])
        prob = max(0.0, min(1.0, prob))
        threshold = float(self._metadata.get("alert_threshold", 0.5))

        explanation_method: str | None = None
        top_contributors: list[FeatureContribution] = []
        if self._shap_explainer is not None:
            try:
                shap_vals = self._shap_explainer.shap_values(processed)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                row = np.asarray(shap_vals[0], dtype=float)
                top_idx = np.argsort(np.abs(row))[::-1][:5]
                explanation_method = "shap_tree"
                for idx in top_idx:
                    fname = self._feature_names[idx]
                    raw_val = value_map.get(fname)
                    clean_val = (
                        None if (raw_val is None or np.isnan(raw_val)) else round(raw_val, 3)
                    )
                    top_contributors.append(
                        FeatureContribution(
                            feature=fname,
                            value=clean_val,
                            impact=round(float(row[idx]), 4),
                        )
                    )
            except Exception:
                explanation_method = None

        return PredictionResult(
            model_name=self.model_name,
            model_version=str(self._status.version),
            risk_score=round(prob, 4),
            risk_band=_classify_risk_band(prob, threshold),
            threshold_used=round(threshold, 4),
            explanation_method=explanation_method,
            top_contributors=top_contributors,
        )

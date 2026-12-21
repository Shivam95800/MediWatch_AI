"""Read-only Isolation Forest anomaly predictor with heuristic vital deviations."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import ModelNotAvailableError
from app.inference.artifact_loader import load_artifact_bundle
from app.inference.base import ModelStatus

logger = logging.getLogger("mediwatch.inference.iforest")


@dataclass(frozen=True)
class AnomalyResult:
    """Standardized output produced by a real loaded Isolation Forest artifact."""

    model_name: str
    model_version: str
    anomaly_score: float
    is_anomaly: bool
    decision_threshold: float
    contributing_vitals: list[str] = field(default_factory=list)
    deviation_method: str = "heuristic_z_deviation"


def _build_anomaly_vector(
    vitals_window: list[dict[str, Any]],
    feature_names: list[str],
) -> tuple[np.ndarray, dict[str, float]]:
    latest = vitals_window[-1]
    prev = vitals_window[-2] if len(vitals_window) >= 2 else latest

    def _f(row: dict[str, Any], key: str) -> float:
        val = row.get(key)
        return float(val) if val is not None else float("nan")

    hr, spo2, temp_c = _f(latest, "hr"), _f(latest, "spo2"), _f(latest, "temp_c")
    rr, sys_bp, dias_bp = _f(latest, "rr"), _f(latest, "sys_bp"), _f(latest, "dias_bp")
    prev_hr, prev_spo2, prev_sys = _f(prev, "hr"), _f(prev, "spo2"), _f(prev, "sys_bp")

    values: dict[str, float] = {
        "hr": hr,
        "spo2": spo2,
        "temp_c": temp_c,
        "rr": rr,
        "sys_bp": sys_bp,
        "dias_bp": dias_bp,
        "shock_index": (
            hr / sys_bp
            if (not np.isnan(hr) and not np.isnan(sys_bp) and sys_bp > 0)
            else float("nan")
        ),
        "pulse_pressure": (
            sys_bp - dias_bp if (not np.isnan(sys_bp) and not np.isnan(dias_bp)) else float("nan")
        ),
        "delta_hr": hr - prev_hr if (not np.isnan(hr) and not np.isnan(prev_hr)) else 0.0,
        "delta_spo2": spo2 - prev_spo2 if (not np.isnan(spo2) and not np.isnan(prev_spo2)) else 0.0,
        "delta_sys_bp": (
            sys_bp - prev_sys if (not np.isnan(sys_bp) and not np.isnan(prev_sys)) else 0.0
        ),
    }
    ordered = np.array([[values.get(name, float("nan")) for name in feature_names]], dtype=float)
    return ordered, values


class IsolationForestPredictor:
    """Loads a versioned Isolation Forest bundle and fails loudly when unavailable."""

    model_name = "isolation_forest_vitals"
    task = "anomaly_detection"

    def __init__(self, artifacts_root: Path, active_version: str | None = None) -> None:
        self._artifacts_root = artifacts_root
        self._active_version = active_version
        self._model: Any = None
        self._imputer: Any = None
        self._scaler: Any = None
        self._ref_stats: dict[str, dict[str, float]] = {}
        self._feature_names: list[str] = []
        self._metadata: dict[str, Any] = {}
        self._status = ModelStatus(
            model_name=self.model_name,
            task=self.task,
            status="unavailable",
            reason="Not yet loaded.",
        )

    def load(self) -> ModelStatus:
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
            preproc = joblib.load(bundle.preprocessor_path)
            self._imputer = preproc["imputer"]
            self._scaler = preproc["scaler"]
            self._ref_stats = preproc.get("reference_stats", {})
            self._feature_names = list(bundle.feature_schema["feature_names"])
            self._metadata = bundle.metadata

            self._status = ModelStatus(
                model_name=self.model_name,
                task=self.task,
                status="loaded",
                version=str(bundle.metadata.get("version", "unknown")),
                framework=str(bundle.metadata.get("framework", "scikit-learn")),
                training_dataset=bundle.metadata.get("training_dataset"),
                alert_threshold=float(bundle.metadata.get("decision_threshold", 0.0)),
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
            logger.exception("iforest_artifact_load_error")
            self._status = ModelStatus(
                model_name=self.model_name,
                task=self.task,
                status="error",
                reason=f"Failed to load artifact: {exc}",
            )
        return self._status

    def _clear_state(self) -> None:
        self._model = None
        self._imputer = None
        self._scaler = None
        self._ref_stats = {}
        self._feature_names = []
        self._metadata = {}

    def is_ready(self) -> bool:
        return self._status.status == "loaded" and self._model is not None

    def status(self) -> ModelStatus:
        return self._status

    def score(self, vitals_window: list[dict[str, Any]]) -> AnomalyResult:
        """Score latest reading window; raises 503 ModelNotAvailableError if unloaded."""
        if not self.is_ready():
            raise ModelNotAvailableError(
                self.model_name,
                reason=self._status.reason or "No trained artifact loaded.",
            )

        raw_vec, values = _build_anomaly_vector(vitals_window, self._feature_names)
        scaled = self._scaler.transform(self._imputer.transform(raw_vec))
        dec_score = float(self._model.decision_function(scaled)[0])
        threshold = float(self._metadata.get("decision_threshold", 0.0))
        is_anomaly = dec_score < threshold

        # Rank top deviating vitals relative to train normal median/IQR (heuristic, NOT SHAP).
        deviations: list[tuple[str, float]] = []
        for fname in self._feature_names:
            val = values.get(fname)
            stat = self._ref_stats.get(fname)
            if val is None or np.isnan(val) or not stat:
                continue
            z = abs(val - stat["median"]) / max(1e-6, stat["iqr"])
            deviations.append((fname, z))
        deviations.sort(key=lambda item: item[1], reverse=True)
        top_vitals = [name for name, score in deviations[:3] if score >= 1.0]

        return AnomalyResult(
            model_name=self.model_name,
            model_version=str(self._status.version),
            anomaly_score=round(dec_score, 4),
            is_anomaly=bool(is_anomaly),
            decision_threshold=round(threshold, 4),
            contributing_vitals=top_vitals,
        )

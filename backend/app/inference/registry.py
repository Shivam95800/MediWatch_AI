"""Runtime registry holding read-only predictors (XGBoost, future IsoForest & LSTM)."""

from __future__ import annotations

from pathlib import Path

from app.core.config import Settings
from app.inference.base import BasePredictor, ModelStatus
from app.inference.isolation_forest_predictor import IsolationForestPredictor
from app.inference.lstm_predictor import LSTMPredictor
from app.inference.xgboost_predictor import XGBoostPredictor


class RuntimeModelRegistry:
    """Central read-only registry consulted by API endpoints and inference service."""

    def __init__(self) -> None:
        self._predictors: dict[str, BasePredictor] = {}
        self._anomaly_predictor: IsolationForestPredictor | None = None

    def load_all(self, settings: Settings) -> list[ModelStatus]:
        """Load configured artifacts strictly read-only; never crash app if absent."""
        ml_root = Path(settings.ml_artifacts_dir)
        dl_root = Path(settings.dl_artifacts_dir)

        xgb_predictor = XGBoostPredictor(
            artifacts_root=ml_root,
            active_version=settings.xgboost_active_version or None,
        )
        xgb_predictor.load()
        self._predictors[xgb_predictor.model_name] = xgb_predictor

        lstm_predictor = LSTMPredictor(
            artifacts_root=dl_root,
            active_version=settings.lstm_active_version or None,
        )
        lstm_predictor.load()
        self._predictors[lstm_predictor.model_name] = lstm_predictor

        iforest_predictor = IsolationForestPredictor(
            artifacts_root=ml_root,
            active_version=settings.isoforest_active_version or None,
        )
        iforest_predictor.load()
        self._anomaly_predictor = iforest_predictor
        return self.list_statuses()

    def register(self, predictor: BasePredictor) -> None:
        self._predictors[predictor.model_name] = predictor

    def get(self, model_name: str) -> BasePredictor | None:
        return self._predictors.get(model_name)

    def get_anomaly_predictor(self) -> IsolationForestPredictor | None:
        return self._anomaly_predictor

    def set_anomaly_predictor(self, predictor: IsolationForestPredictor) -> None:
        self._anomaly_predictor = predictor

    def list_statuses(self) -> list[ModelStatus]:
        statuses = [pred.status() for pred in self._predictors.values()]
        if self._anomaly_predictor is not None:
            statuses.append(self._anomaly_predictor.status())
        return statuses


model_registry = RuntimeModelRegistry()

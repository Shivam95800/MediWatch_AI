"""Inference service running read-only predictors safely off the event loop."""

from __future__ import annotations

from datetime import UTC, datetime

import anyio

from app.core.config import DISCLAIMER
from app.core.exceptions import BadRequestError, ModelNotAvailableError, NotFoundError
from app.db.repositories.anomaly_repository import AnomalyRepository
from app.db.repositories.patient_repository import PatientRepository
from app.db.repositories.prediction_repository import PredictionRepository
from app.db.repositories.vitals_repository import VitalsRepository
from app.inference.registry import RuntimeModelRegistry
from app.schemas.anomaly import AnomalyResponse
from app.schemas.prediction import (
    FeatureContributionResponse,
    ModelInfoResponse,
    PredictionExplanation,
    PredictionResponse,
)


class InferenceService:
    """Coordinates patient window retrieval, real model execution, and persistence."""

    def __init__(
        self,
        patient_repo: PatientRepository,
        vitals_repo: VitalsRepository,
        prediction_repo: PredictionRepository,
        registry: RuntimeModelRegistry,
        anomaly_repo: AnomalyRepository | None = None,
    ) -> None:
        self._patient_repo = patient_repo
        self._vitals_repo = vitals_repo
        self._prediction_repo = prediction_repo
        self._registry = registry
        self._anomaly_repo = anomaly_repo

    def list_models(self) -> list[ModelInfoResponse]:
        """Expose honest load status and metadata for every registered model."""
        return [
            ModelInfoResponse(
                model_name=s.model_name,
                task=s.task,
                status=s.status,
                version=s.version,
                framework=s.framework,
                training_dataset=s.training_dataset,
                alert_threshold=s.alert_threshold,
                metrics=s.metrics,
                reason=s.reason,
                disclaimer=DISCLAIMER,
            )
            for s in self._registry.list_statuses()
        ]

    async def predict_outcome(
        self,
        patient_id: str,
        *,
        model_name: str = "xgboost_outcome",
        window_limit: int = 120,
    ) -> PredictionResponse:
        """Compute and persist a real outcome-risk prediction, or fail loudly with 503."""
        predictor = self._registry.get(model_name)
        if predictor is None or not predictor.is_ready():
            reason = (
                predictor.status().reason
                if predictor is not None
                else "Model is not registered in runtime registry."
            )
            raise ModelNotAvailableError(
                model_name,
                reason=reason or "No trained artifact loaded.",
            )

        patient = await self._patient_repo.get_by_id(patient_id)
        if patient is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )

        window = await self._vitals_repo.list_for_patient(patient_id, limit=window_limit)
        if not window:
            raise BadRequestError(
                "Patient has no recorded vitals to run inference on.",
                details={"patient_id": patient_id},
            )

        # Run CPU-bound XGBoost/SHAP inference outside the async event loop.
        result = await anyio.to_thread.run_sync(predictor.predict, patient, window)

        explanation = None
        if result.explanation_method:
            explanation = PredictionExplanation(
                method=result.explanation_method,
                top_contributors=[
                    FeatureContributionResponse(
                        feature=c.feature, value=c.value, impact=c.impact
                    )
                    for c in result.top_contributors
                ],
            )

        now = datetime.now(UTC)
        record = {
            "patient_id": patient_id,
            "timestamp": now,
            "data_source": window[-1].get("data_source", "simulated"),
            "model_name": result.model_name,
            "model_version": result.model_version,
            "window_start": window[0]["timestamp"],
            "window_end": window[-1]["timestamp"],
            "window_readings": len(window),
            "risk_score": result.risk_score,
            "risk_band": result.risk_band,
            "threshold_used": result.threshold_used,
            "explanation": explanation.model_dump() if explanation else None,
            "disclaimer": DISCLAIMER,
        }
        saved = await self._prediction_repo.insert_one(record)
        return PredictionResponse.model_validate(saved)

    async def list_predictions(
        self,
        patient_id: str,
        *,
        model_name: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
    ) -> list[PredictionResponse]:
        """Return historical predictions, or 503 if requested model is unloaded and empty."""
        patient = await self._patient_repo.get_by_id(patient_id)
        if patient is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )

        rows = await self._prediction_repo.list_for_patient(
            patient_id,
            model_name=model_name,
            start=start,
            end=end,
            limit=limit,
        )
        if not rows and model_name:
            predictor = self._registry.get(model_name)
            if predictor is None or not predictor.is_ready():
                raise ModelNotAvailableError(
                    model_name,
                    reason=(
                        predictor.status().reason
                        if predictor is not None
                        else "Model is not registered."
                    ),
                )
        return [PredictionResponse.model_validate(row) for row in rows]

    async def detect_anomaly(self, patient_id: str) -> AnomalyResponse:
        """Score latest patient readings with Isolation Forest or fail loudly with 503."""
        predictor = self._registry.get_anomaly_predictor()
        if predictor is None or not predictor.is_ready():
            reason = (
                predictor.status().reason
                if predictor is not None
                else "Isolation Forest model is not registered."
            )
            raise ModelNotAvailableError(
                "isolation_forest_vitals",
                reason=reason or "No trained artifact loaded.",
            )

        patient = await self._patient_repo.get_by_id(patient_id)
        if patient is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )

        window = await self._vitals_repo.list_for_patient(patient_id, limit=5)
        if not window:
            raise BadRequestError(
                "Patient has no recorded vitals for anomaly detection.",
                details={"patient_id": patient_id},
            )

        result = await anyio.to_thread.run_sync(predictor.score, window)
        record = {
            "patient_id": patient_id,
            "timestamp": datetime.now(UTC),
            "data_source": window[-1].get("data_source", "simulated"),
            "model_name": result.model_name,
            "model_version": result.model_version,
            "anomaly_score": result.anomaly_score,
            "is_anomaly": result.is_anomaly,
            "decision_threshold": result.decision_threshold,
            "contributing_vitals": result.contributing_vitals,
            "deviation_method": result.deviation_method,
            "disclaimer": DISCLAIMER,
        }
        if self._anomaly_repo is not None:
            record = await self._anomaly_repo.insert_one(record)
        return AnomalyResponse.model_validate(record)

    async def list_anomalies(
        self,
        patient_id: str,
        *,
        only_flagged: bool = False,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 100,
    ) -> list[AnomalyResponse]:
        """Return historical anomaly flags or 503 if Isolation Forest is unloaded and empty."""
        patient = await self._patient_repo.get_by_id(patient_id)
        if patient is None:
            raise NotFoundError(
                f"Patient '{patient_id}' not found.",
                details={"patient_id": patient_id},
            )
        if self._anomaly_repo is None:
            return []

        rows = await self._anomaly_repo.list_for_patient(
            patient_id,
            only_flagged=only_flagged,
            start=start,
            end=end,
            limit=limit,
        )
        if not rows:
            predictor = self._registry.get_anomaly_predictor()
            if predictor is None or not predictor.is_ready():
                raise ModelNotAvailableError(
                    "isolation_forest_vitals",
                    reason=(
                        predictor.status().reason
                        if predictor is not None
                        else "Model is not registered."
                    ),
                )
        return [AnomalyResponse.model_validate(row) for row in rows]

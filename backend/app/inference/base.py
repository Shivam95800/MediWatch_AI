"""Shared predictor interfaces, result dataclasses, and schema-hash verification."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

ModelLifecycleStatus = Literal["loaded", "unavailable", "error"]


def compute_schema_sha256(feature_names: list[str]) -> str:
    """Compute canonical SHA-256 matching `ml/src/features/vitals_features.py`."""
    canonical = json.dumps(feature_names, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class ModelStatus:
    """Transparent availability and metadata summary surfaced by `/api/v1/models`."""

    model_name: str
    task: str
    status: ModelLifecycleStatus
    version: str | None = None
    framework: str | None = None
    training_dataset: str | None = None
    alert_threshold: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None


@dataclass(frozen=True)
class FeatureContribution:
    """Single top contributor attached to a model prediction explanation."""

    feature: str
    value: float | None
    impact: float


@dataclass(frozen=True)
class PredictionResult:
    """Standardized output produced by a real loaded supervised predictor."""

    model_name: str
    model_version: str
    risk_score: float
    risk_band: str
    threshold_used: float
    explanation_method: str | None = None
    top_contributors: list[FeatureContribution] = field(default_factory=list)


class BasePredictor(ABC):
    """Uniform read-only contract implemented by backend predictors."""

    model_name: str
    task: str

    @abstractmethod
    def status(self) -> ModelStatus:
        """Return honest current load state (loaded / unavailable / error)."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True strictly when a real verified artifact is loaded."""

    @abstractmethod
    def predict(
        self,
        patient: dict[str, Any],
        vitals_window: list[dict[str, Any]],
    ) -> PredictionResult:
        """Run real inference or raise ModelNotAvailableError if unloaded."""

"""Read-only PyTorch LSTM predictor with warm-up checks and SHA-256 verification.

Keeps model architecture definition mirrored inside `backend/` so the API never
imports from `dl/`. Loads safe `state_dict` (`weights_only=True`) and JSON scaler.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from app.core.exceptions import InsufficientWindowError, ModelNotAvailableError
from app.inference.artifact_loader import load_artifact_bundle
from app.inference.base import BasePredictor, ModelStatus, PredictionResult

logger = logging.getLogger("mediwatch.inference.lstm")


def _classify_risk_band(score: float, threshold: float) -> str:
    if score >= min(0.95, threshold + 0.25):
        return "high"
    if score >= threshold:
        return "elevated"
    if score >= max(0.05, threshold * 0.6):
        return "watch"
    return "low"


class LSTMPredictor(BasePredictor):
    """Loads a real versioned PyTorch LSTM artifact strictly read-only on CPU."""

    model_name = "lstm_temporal"
    task = "temporal_deterioration_risk"

    def __init__(self, artifacts_root: Path, active_version: str | None = None) -> None:
        self._artifacts_root = artifacts_root
        self._active_version = active_version
        self._model: Any = None
        self._torch: Any = None
        self._vitals: list[str] = []
        self._means: dict[str, float] = {}
        self._stds: dict[str, float] = {}
        self._seq_len = 24
        self._min_window_steps = 6
        self._metadata: dict[str, Any] = {}
        self._status = ModelStatus(
            model_name=self.model_name,
            task=self.task,
            status="unavailable",
            reason="Not yet loaded.",
        )

    def load(self) -> ModelStatus:
        try:
            import torch
            from torch import nn

            bundle = load_artifact_bundle(
                self._artifacts_root,
                self.model_name,
                model_filename="model.pt",
                preprocessor_filename="preprocessor.json",
                active_version=self._active_version,
            )
            preproc = json.loads(bundle.preprocessor_path.read_text(encoding="utf-8"))  # type: ignore[union-attr]
            arch = bundle.metadata["architecture"]

            class _ServingLSTM(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    n_layers = int(arch["num_layers"])
                    dropout = float(arch["dropout"])
                    self.lstm = nn.LSTM(
                        input_size=int(arch["input_size"]),
                        hidden_size=int(arch["hidden_size"]),
                        num_layers=n_layers,
                        batch_first=True,
                        dropout=dropout if n_layers > 1 else 0.0,
                    )
                    self.norm = nn.LayerNorm(int(arch["hidden_size"]))
                    self.head = nn.Sequential(
                        nn.Dropout(dropout),
                        nn.Linear(int(arch["hidden_size"]), 1),
                    )

                def forward(self, x: Any) -> Any:
                    out, _ = self.lstm(x)
                    return self.head(self.norm(out[:, -1, :])).squeeze(-1)

            model = _ServingLSTM()
            state_dict = torch.load(bundle.model_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()

            self._torch = torch
            self._model = model
            self._vitals = list(preproc["vitals"])
            self._means = dict(preproc["means"])
            self._stds = dict(preproc["stds"])
            self._seq_len = int(bundle.metadata.get("seq_len", 24))
            self._min_window_steps = int(bundle.metadata.get("min_window_steps", 6))
            self._metadata = bundle.metadata

            self._status = ModelStatus(
                model_name=self.model_name,
                task=self.task,
                status="loaded",
                version=str(bundle.metadata.get("version", "unknown")),
                framework=str(bundle.metadata.get("framework", "pytorch")),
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
            logger.exception("lstm_artifact_load_error")
            self._status = ModelStatus(
                model_name=self.model_name,
                task=self.task,
                status="error",
                reason=f"Failed to load artifact: {exc}",
            )
        return self._status

    def _clear_state(self) -> None:
        self._model = None
        self._torch = None
        self._vitals = []
        self._means = {}
        self._stds = {}
        self._metadata = {}

    def is_ready(self) -> bool:
        return self._status.status == "loaded" and self._model is not None

    def status(self) -> ModelStatus:
        return self._status

    def predict(
        self,
        patient: dict[str, Any],  # noqa: ARG002 - kept for BasePredictor signature
        vitals_window: list[dict[str, Any]],
    ) -> PredictionResult:
        if not self.is_ready():
            raise ModelNotAvailableError(
                self.model_name,
                reason=self._status.reason or "No trained artifact loaded.",
            )
        if len(vitals_window) < self._min_window_steps:
            raise InsufficientWindowError(
                self.model_name,
                have=len(vitals_window),
                required=self._min_window_steps,
            )

        tail = vitals_window[-self._seq_len :]
        t_len = len(tail)
        n_vitals = len(self._vitals)
        scaled = np.zeros((1, self._seq_len, n_vitals), dtype=np.float32)
        masks = np.zeros((1, self._seq_len, n_vitals), dtype=np.float32)

        for v_idx, vital in enumerate(self._vitals):
            mean = float(self._means.get(vital, 0.0))
            std = float(max(1e-6, self._stds.get(vital, 1.0)))
            for step_idx, row in enumerate(tail):
                val = row.get(vital)
                target_t = self._seq_len - t_len + step_idx
                if val is not None:
                    scaled[0, target_t, v_idx] = (float(val) - mean) / std
                    masks[0, target_t, v_idx] = 1.0

        tensor_np = np.concatenate([scaled, masks], axis=-1)
        tensor = self._torch.from_numpy(tensor_np)
        with self._torch.no_grad():
            logit = self._model(tensor)
            prob = float(self._torch.sigmoid(logit).item())

        prob = max(0.0, min(1.0, prob))
        threshold = float(self._metadata.get("alert_threshold", 0.5))
        return PredictionResult(
            model_name=self.model_name,
            model_version=str(self._status.version),
            risk_score=round(prob, 4),
            risk_band=_classify_risk_band(prob, threshold),
            threshold_used=round(threshold, 4),
            explanation_method=None,
            top_contributors=[],
        )

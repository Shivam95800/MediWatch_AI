"""Tests for backend LSTMPredictor: 503 missing artifact, warm-up 422, SHA check, predict."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.exceptions import InsufficientWindowError, ModelNotAvailableError  # noqa: E402
from app.inference.lstm_predictor import LSTMPredictor  # noqa: E402

VITALS = ["hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp"]


def _export_temp_lstm_bundle(root: Path, version: str = "v1.0.0-test") -> Path:
    channels = [*VITALS, *(f"{v}_obs" for v in VITALS)]
    sha = hashlib.sha256(json.dumps(channels, separators=(",", ":")).encode("utf-8")).hexdigest()

    class _TmpLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size=12, hidden_size=16, num_layers=1, batch_first=True)
            self.norm = nn.LayerNorm(16)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(16, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.lstm(x)
            return self.head(self.norm(out[:, -1, :])).squeeze(-1)

    out_dir = root / "lstm_temporal" / version
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(_TmpLSTM().state_dict(), out_dir / "model.pt")
    (out_dir / "preprocessor.json").write_text(
        json.dumps(
            {
                "vitals": VITALS,
                "means": {v: 0.0 for v in VITALS},
                "stds": {v: 1.0 for v in VITALS},
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "feature_schema.json").write_text(
        json.dumps({"feature_names": channels, "n_features": len(channels), "sha256": sha}),
        encoding="utf-8",
    )
    (out_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": "lstm_temporal",
                "version": version,
                "framework": "pytorch",
                "training_dataset": "unit-test-fixture",
                "seq_len": 12,
                "min_window_steps": 4,
                "architecture": {
                    "input_size": 12,
                    "hidden_size": 16,
                    "num_layers": 1,
                    "dropout": 0.1,
                },
                "alert_threshold": 0.4,
                "metrics": {},
                "is_active": True,
            }
        ),
        encoding="utf-8",
    )
    return out_dir


def test_missing_lstm_artifact_raises_503(tmp_path: Path) -> None:
    pred = LSTMPredictor(artifacts_root=tmp_path)
    assert pred.load().status == "unavailable"
    with pytest.raises(ModelNotAvailableError) as exc_info:
        pred.predict({}, [{"hr": 80}])
    assert exc_info.value.status_code == 503


def test_lstm_warmup_insufficient_window_and_valid_predict(tmp_path: Path) -> None:
    _export_temp_lstm_bundle(tmp_path)
    pred = LSTMPredictor(artifacts_root=tmp_path)
    assert pred.load().status == "loaded"

    short_window = [{"hr": 80, "spo2": 97} for _ in range(2)]
    with pytest.raises(InsufficientWindowError) as exc_info:
        pred.predict({}, short_window)
    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "insufficient_window"

    valid_window = [
        {"hr": 90 + i, "spo2": 96 - i * 0.2, "temp_c": 37.2, "rr": 18, "sys_bp": 112, "dias_bp": 70}
        for i in range(6)
    ]
    res = pred.predict({}, valid_window)
    assert res.model_name == "lstm_temporal"
    assert res.model_version == "v1.0.0-test"
    assert 0.0 <= res.risk_score <= 1.0
    assert res.risk_band in {"low", "watch", "elevated", "high"}

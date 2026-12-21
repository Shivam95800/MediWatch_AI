"""Unit tests for Phase 7 PyTorch LSTM sequence pipeline & trainer (tmp_path only)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dl.src.data.sequences import (
    SequenceScaler,
    build_patient_sequence_arrays,
)
from dl.src.models.lstm_net import VitalsLSTM
from dl.src.training.train_lstm import train_lstm_from_frames

VITALS = ["hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp"]


def _make_synthetic_hourly_dataset(
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, list[int]], dict[int, int]]:
    rng = np.random.default_rng(seed)
    rows = []
    label_map: dict[int, int] = {}
    ids = list(range(1, 61))
    for rid in ids:
        label = 1 if rid % 4 == 0 else 0
        label_map[rid] = label
        stay_len = 8 if rid % 5 == 0 else 16
        for hr_idx in range(stay_len):
            row = {
                "record_id": rid,
                "hour": hr_idx,
                "hr": float(rng.normal(115 if label else 76, 6)),
                "spo2": float(np.clip(rng.normal(90 if label else 98, 1.5), 75, 100)),
                "temp_c": float(rng.normal(38.5 if label else 36.8, 0.3)),
                "rr": float(rng.normal(26 if label else 15, 2)),
                "sys_bp": float(rng.normal(90 if label else 120, 8)),
                "dias_bp": float(rng.normal(55 if label else 76, 5)),
            }
            for v in VITALS:
                row[f"{v}_obs"] = 1.0
            rows.append(row)
    splits = {"train": ids[:36], "val": ids[36:48], "test": ids[48:]}
    return pd.DataFrame(rows), splits, label_map


def test_sequence_builder_left_pads_and_scaler_fits_on_train_only() -> None:
    hourly_df, splits, label_map = _make_synthetic_hourly_dataset()
    vals, masks, labels, kept = build_patient_sequence_arrays(
        hourly_df, splits["train"], VITALS, seq_len=12, label_map=label_map
    )
    assert vals.shape == (36, 12, 6)
    assert masks.shape == (36, 12, 6)
    assert labels is not None and len(labels) == 36
    assert len(kept) == 36

    # Patient 5 has stay_len=8 -> first 4 steps must be left-padded with mask=0.
    idx_5 = kept.index(5)
    assert np.all(masks[idx_5, :4, :] == 0.0)
    assert np.all(masks[idx_5, 4:, :] == 1.0)

    scaler = SequenceScaler(VITALS)
    with pytest.raises(RuntimeError):
        scaler.transform(vals, masks)

    scaled = scaler.fit(vals, masks).transform(vals, masks)
    assert scaled.shape == (36, 12, 12)
    # Padded positions stay zeroed in value & mask channels.
    assert np.all(scaled[idx_5, :4, :] == 0.0)


def test_lstm_forward_shape_and_full_training_export(tmp_path: Path) -> None:
    net = VitalsLSTM(input_size=12, hidden_size=16, num_layers=1, dropout=0.1)
    logits = net(torch.randn(4, 12, 12))
    assert logits.shape == (4,)

    hourly_df, splits, label_map = _make_synthetic_hourly_dataset()
    cfg = {
        "model_name": "lstm_temporal",
        "model_version": "v1.0.0-test",
        "random_seed": 42,
        "dataset_name": "unit-test-fixture",
        "paths": {
            "artifacts_dir": str(tmp_path / "artifacts"),
            "model_cards_dir": str(tmp_path / "cards"),
        },
        "sequence": {"seq_len": 12, "min_window_steps": 4, "vitals": VITALS},
        "model": {"hidden_size": 16, "num_layers": 1, "dropout": 0.1},
        "training": {
            "batch_size": 12,
            "learning_rate": 0.005,
            "weight_decay": 0.0,
            "max_epochs": 4,
            "early_stopping_patience": 3,
            "grad_clip_norm": 1.0,
            "threshold_metric": "f2",
        },
    }
    meta = train_lstm_from_frames(
        hourly_df,
        splits,
        label_map,
        config=cfg,
        config_path="fixture.yaml",
        xgb_metrics={"auroc": 0.80, "auprc": 0.60, "brier": 0.15, "f2": 0.65},
    )
    assert meta["is_active"] is True
    out_dir = tmp_path / "artifacts" / "lstm_temporal" / "v1.0.0-test"
    for fname in ("model.pt", "preprocessor.json", "feature_schema.json", "metadata.json"):
        assert (out_dir / fname).exists()

    card_path = tmp_path / "cards" / "lstm_temporal_v1.0.0-test.md"
    assert card_path.exists()
    card_text = card_path.read_text(encoding="utf-8")
    assert "XGBoost baseline" in card_text
    assert "Not a medical device" in card_text
    saved_preproc = json.loads((out_dir / "preprocessor.json").read_text(encoding="utf-8"))
    assert set(saved_preproc["means"].keys()) == set(VITALS)

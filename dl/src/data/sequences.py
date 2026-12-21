"""LSTM causal sequence windowing, fit-on-train normalization, and PyTorch Dataset."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def sequence_channel_names(vitals: list[str]) -> list[str]:
    """Ordered input channel list: standardized vitals followed by observation masks."""
    return [*vitals, *(f"{v}_obs" for v in vitals)]


def compute_channel_schema_sha256(channel_names: list[str]) -> str:
    canonical = json.dumps(channel_names, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class SequenceScaler:
    """Computes mean/std strictly on observed (`obs == 1`) cells of TRAIN split only."""

    def __init__(self, vitals: list[str]) -> None:
        self.vitals = list(vitals)
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self._is_fitted = False

    def fit(self, train_values: np.ndarray, train_masks: np.ndarray) -> SequenceScaler:
        """Fit per-vital stats strictly on finite observed cells of shape `(N, T, V)`."""
        for idx, name in enumerate(self.vitals):
            obs = (train_masks[:, :, idx] > 0.5) & ~np.isnan(train_values[:, :, idx])
            vals = train_values[:, :, idx][obs]
            if len(vals) == 0:
                self.means[name] = 0.0
                self.stds[name] = 1.0
            else:
                mean = float(np.mean(vals))
                std = float(np.std(vals))
                self.means[name] = round(mean, 6)
                self.stds[name] = round(std if std > 1e-6 else 1.0, 6)
        self._is_fitted = True
        return self

    def transform(self, values: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Normalize `(N, T, V)` and concatenate mask `(N, T, V)` -> `(N, T, 2*V)`."""
        if not self._is_fitted:
            raise RuntimeError("SequenceScaler must be fitted on TRAIN split before transform().")

        scaled = np.zeros_like(values, dtype=np.float32)
        clean_masks = np.where(np.isnan(masks), 0.0, masks).astype(np.float32)
        for idx, name in enumerate(self.vitals):
            v = values[:, :, idx]
            valid = ~np.isnan(v)
            norm = (np.where(valid, v, self.means[name]) - self.means[name]) / self.stds[name]
            # Unobserved/padded positions stay 0.0 with mask 0.0 so LSTM learns absence cleanly.
            scaled[:, :, idx] = np.where(valid, norm, 0.0).astype(np.float32)
        return np.concatenate([scaled, clean_masks], axis=-1)

    def to_dict(self) -> dict[str, Any]:
        return {"vitals": self.vitals, "means": self.means, "stds": self.stds}


def build_patient_sequence_arrays(
    hourly_df: pd.DataFrame,
    patient_ids: list[int | str],
    vitals: list[str],
    *,
    seq_len: int = 24,
    label_map: dict[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[int]]:
    """Construct left-padded causal arrays `(N, seq_len, V)` for values and obs masks."""
    n_vitals = len(vitals)
    grouped = {int(rid): grp.sort_values("hour") for rid, grp in hourly_df.groupby("record_id")}

    values_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    labels_list: list[int] = []
    kept_ids: list[int] = []

    for rid in patient_ids:
        rid_int = int(rid)
        grp = grouped.get(rid_int)
        if grp is None or grp.empty:
            continue

        # Take the most recent `seq_len` steps, left-padding shorter stays with NaN / mask=0.
        tail = grp.tail(seq_len)
        t_len = len(tail)
        val_mat = np.full((seq_len, n_vitals), np.nan, dtype=np.float32)
        mask_mat = np.zeros((seq_len, n_vitals), dtype=np.float32)

        for idx, vital in enumerate(vitals):
            if vital in tail.columns:
                val_mat[seq_len - t_len :, idx] = tail[vital].to_numpy(dtype=np.float32)
            obs_col = f"{vital}_obs"
            if obs_col in tail.columns:
                mask_mat[seq_len - t_len :, idx] = tail[obs_col].to_numpy(dtype=np.float32)
            else:
                mask_mat[seq_len - t_len :, idx] = (
                    ~np.isnan(val_mat[seq_len - t_len :, idx])
                ).astype(np.float32)

        values_list.append(val_mat)
        masks_list.append(mask_mat)
        kept_ids.append(rid_int)
        if label_map is not None:
            labels_list.append(int(label_map[rid_int]))

    values_arr = (
        np.stack(values_list, axis=0)
        if values_list
        else np.empty((0, seq_len, n_vitals), dtype=np.float32)
    )
    masks_arr = (
        np.stack(masks_list, axis=0)
        if masks_list
        else np.empty((0, seq_len, n_vitals), dtype=np.float32)
    )
    labels_arr = np.asarray(labels_list, dtype=np.float32) if label_map is not None else None
    return values_arr, masks_arr, labels_arr, kept_ids


class VitalsSequenceDataset(Dataset):
    """Simple PyTorch Dataset wrapping preprocessed sequence tensors."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.from_numpy(x.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]

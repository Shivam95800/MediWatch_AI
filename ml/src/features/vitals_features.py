"""Deterministic serving-aligned tabular features and leak-proof scaling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

CORE_VITALS: tuple[str, ...] = ("hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp")
SUMMARY_VITALS: tuple[str, ...] = (*CORE_VITALS, "map_mmhg")


def _safe_slope(hours: np.ndarray, values: np.ndarray) -> float:
    mask = ~np.isnan(values)
    if mask.sum() < 2:
        return np.nan
    x = hours[mask]
    y = values[mask]
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(x_centered, y - y.mean()) / denom)


def build_serving_aligned_features(
    static_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    *,
    include_missingness: bool = False,
    include_static: bool = True,
) -> pd.DataFrame:
    """Aggregate per-patient vitals windows into serving-aligned tabular features.

    Contains ONLY features producible from live runtime vitals (+ age/sex),
    avoiding lab-only features absent from the streaming backend.
    """
    rows: list[dict[str, Any]] = []
    grouped = {rid: grp.sort_values("hour") for rid, grp in hourly_df.groupby("record_id")}

    for _, srow in static_df.iterrows():
        rid = int(srow["record_id"])
        feat: dict[str, Any] = {"record_id": rid}
        if "label" in static_df.columns:
            feat["label"] = int(srow["label"])

        if include_static:
            feat["age"] = float(srow["age"]) if pd.notna(srow.get("age")) else np.nan
            feat["sex"] = float(srow["sex"]) if pd.notna(srow.get("sex")) else np.nan

        grp = grouped.get(rid)
        if grp is None or grp.empty:
            rows.append(feat)
            continue

        hours = grp["hour"].to_numpy(dtype=float)
        last_vals: dict[str, float] = {}

        for vital in SUMMARY_VITALS:
            vals = grp[vital].to_numpy(dtype=float) if vital in grp.columns else np.array([])
            finite = vals[~np.isnan(vals)]
            if len(finite) == 0:
                feat[f"{vital}_last"] = np.nan
                feat[f"{vital}_mean"] = np.nan
                feat[f"{vital}_median"] = np.nan
                feat[f"{vital}_min"] = np.nan
                feat[f"{vital}_max"] = np.nan
                feat[f"{vital}_std"] = np.nan
                feat[f"{vital}_delta"] = np.nan
                feat[f"{vital}_slope"] = np.nan
                last_vals[vital] = np.nan
            else:
                feat[f"{vital}_last"] = float(finite[-1])
                feat[f"{vital}_mean"] = float(np.mean(finite))
                feat[f"{vital}_median"] = float(np.median(finite))
                feat[f"{vital}_min"] = float(np.min(finite))
                feat[f"{vital}_max"] = float(np.max(finite))
                feat[f"{vital}_std"] = float(np.std(finite)) if len(finite) > 1 else 0.0
                feat[f"{vital}_delta"] = float(finite[-1] - finite[0])
                feat[f"{vital}_slope"] = _safe_slope(hours, vals)
                last_vals[vital] = float(finite[-1])

            if include_missingness and f"{vital}_obs" in grp.columns:
                feat[f"{vital}_obs_frac"] = float(grp[f"{vital}_obs"].mean())

        # Transparent clinical ratios from latest window values.
        hr_last = last_vals.get("hr", np.nan)
        sys_last = last_vals.get("sys_bp", np.nan)
        dias_last = last_vals.get("dias_bp", np.nan)
        spo2_last = last_vals.get("spo2", np.nan)

        feat["shock_index_last"] = (
            hr_last / sys_last
            if (pd.notna(hr_last) and pd.notna(sys_last) and sys_last > 0)
            else np.nan
        )
        feat["pulse_pressure_last"] = (
            sys_last - dias_last if (pd.notna(sys_last) and pd.notna(dias_last)) else np.nan
        )
        feat["spo2_deficit_last"] = max(0.0, 95.0 - spo2_last) if pd.notna(spo2_last) else np.nan
        rows.append(feat)

    return pd.DataFrame(rows)


def compute_feature_schema(
    feature_columns: list[str],
    *,
    dataset_name: str,
    window_hours: int,
    include_missingness: bool,
) -> dict[str, Any]:
    """Generate a deterministic feature_schema manifest with SHA-256 contract hash."""
    canonical = json.dumps(feature_columns, separators=(",", ":")).encode("utf-8")
    schema_hash = hashlib.sha256(canonical).hexdigest()
    return {
        "dataset": dataset_name,
        "window_hours": window_hours,
        "include_missingness": include_missingness,
        "n_features": len(feature_columns),
        "feature_names": feature_columns,
        "sha256": schema_hash,
    }


def save_feature_schema(schema: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=2), encoding="utf-8")


class TrainOnlyImputerScaler:
    """Median imputer + StandardScaler enforcing strict fit-on-train invariant."""

    def __init__(self) -> None:
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self._is_fitted = False

    def fit(self, x_train: pd.DataFrame | np.ndarray) -> TrainOnlyImputerScaler:
        imputed = self.imputer.fit_transform(x_train)
        self.scaler.fit(imputed)
        self._is_fitted = True
        return self

    def transform(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError(
                "TrainOnlyImputerScaler must be fitted on TRAIN split before transform()."
            )
        imputed = self.imputer.transform(x)
        return self.scaler.transform(imputed)

    def fit_transform(self, x_train: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.fit(x_train).transform(x_train)

"""Runtime serving feature builder mirroring `ml/src/features/vitals_features.py`.

Kept strictly independent inside `backend/` (no runtime imports from `ml/`).
Contract alignment is enforced by `feature_schema.json` SHA-256 verification.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

SUMMARY_VITALS: tuple[str, ...] = ("hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp", "map_mmhg")

_SEX_TO_NUMERIC = {"F": 0.0, "M": 1.0}


def _safe_slope(hours: np.ndarray, values: np.ndarray) -> float:
    mask = ~np.isnan(values)
    if mask.sum() < 2:
        return float("nan")
    x = hours[mask]
    y = values[mask]
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(x_centered, y - y.mean()) / denom)


def _extract_hours_offset(vitals_window: list[dict[str, Any]]) -> np.ndarray:
    if not vitals_window:
        return np.array([], dtype=float)
    timestamps = []
    for row in vitals_window:
        ts = row.get("timestamp")
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        timestamps.append(ts)
    t0 = timestamps[0]
    if t0 is None:
        return np.arange(len(vitals_window), dtype=float)
    return np.array([(ts - t0).total_seconds() / 3600.0 for ts in timestamps], dtype=float)


def build_runtime_feature_vector(
    patient: dict[str, Any],
    vitals_window: list[dict[str, Any]],
    feature_names: list[str],
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute ordered feature array matching `feature_schema.json` exactly."""
    values: dict[str, float] = {}

    age = patient.get("age")
    values["age"] = float(age) if age is not None else float("nan")
    sex_raw = str(patient.get("sex", "")).upper()
    values["sex"] = _SEX_TO_NUMERIC.get(sex_raw, float("nan"))

    hours = _extract_hours_offset(vitals_window)
    last_vals: dict[str, float] = {}

    for vital in SUMMARY_VITALS:
        raw_vals = []
        obs_flags = []
        for row in vitals_window:
            val = row.get(vital)
            if val is None:
                raw_vals.append(float("nan"))
                obs_flags.append(0.0)
            else:
                raw_vals.append(float(val))
                obs_flags.append(1.0)

        arr = np.asarray(raw_vals, dtype=float)
        finite = arr[~np.isnan(arr)]
        if len(finite) == 0:
            for suffix in ("last", "mean", "median", "min", "max", "std", "delta", "slope"):
                values[f"{vital}_{suffix}"] = float("nan")
            last_vals[vital] = float("nan")
        else:
            values[f"{vital}_last"] = float(finite[-1])
            values[f"{vital}_mean"] = float(np.mean(finite))
            values[f"{vital}_median"] = float(np.median(finite))
            values[f"{vital}_min"] = float(np.min(finite))
            values[f"{vital}_max"] = float(np.max(finite))
            values[f"{vital}_std"] = float(np.std(finite)) if len(finite) > 1 else 0.0
            values[f"{vital}_delta"] = float(finite[-1] - finite[0])
            values[f"{vital}_slope"] = _safe_slope(hours, arr)
            last_vals[vital] = float(finite[-1])

        values[f"{vital}_obs_frac"] = float(np.mean(obs_flags)) if obs_flags else 0.0

    hr_last = last_vals.get("hr", float("nan"))
    sys_last = last_vals.get("sys_bp", float("nan"))
    dias_last = last_vals.get("dias_bp", float("nan"))
    spo2_last = last_vals.get("spo2", float("nan"))

    values["shock_index_last"] = (
        hr_last / sys_last
        if (not np.isnan(hr_last) and not np.isnan(sys_last) and sys_last > 0)
        else float("nan")
    )
    values["pulse_pressure_last"] = (
        sys_last - dias_last
        if (not np.isnan(sys_last) and not np.isnan(dias_last))
        else float("nan")
    )
    values["spo2_deficit_last"] = (
        max(0.0, 95.0 - spo2_last) if not np.isnan(spo2_last) else float("nan")
    )

    ordered = np.array([[values.get(name, float("nan")) for name in feature_names]], dtype=float)
    return ordered, values

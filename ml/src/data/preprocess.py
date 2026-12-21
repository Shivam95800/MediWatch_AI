"""Dataset preprocessing for Challenge 2012 Set A and eICU-CRD Demo.

Key guarantees:
- Sentinel `-1` missing codes converted cleanly to NaN.
- Impossible physiological artifacts clipped to NaN.
- Causal forward-fill ONLY within a patient's own past (never backfills future!).
- Zero scaling or global imputation performed here (fit strictly on Train split later).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CORE_VITALS: tuple[str, ...] = ("hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp")

DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "hr": (20.0, 250.0),
    "spo2": (50.0, 100.0),
    "temp_c": (30.0, 44.0),
    "rr": (4.0, 70.0),
    "sys_bp": (40.0, 300.0),
    "dias_bp": (20.0, 200.0),
}

# Challenge 2012 raw parameter names -> canonical MediWatch names.
_C12_DIRECT_MAP = {
    "HR": "hr",
    "SaO2": "spo2",  # Documented caveat: arterial SaO2 lab != continuous pulse-ox SpO2
    "Temp": "temp_c",
    "RespRate": "rr",
    "NISysABP": "ni_sys_bp",
    "SysABP": "inv_sys_bp",
    "NIDiasABP": "ni_dias_bp",
    "DiasABP": "inv_dias_bp",
    "NIMAP": "ni_map",
    "MAP": "inv_map",
}

_C12_STATIC_PARAMS = frozenset({"RecordID", "Age", "Gender", "Height", "Weight", "ICUType"})


def apply_physiological_bounds(
    df: pd.DataFrame,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Replace physiologically impossible values with NaN without mutating caller DataFrame."""
    active_bounds = bounds or DEFAULT_BOUNDS
    cleaned = df.copy()
    for col, (low, high) in active_bounds.items():
        if col in cleaned.columns:
            series = pd.to_numeric(cleaned[col], errors="coerce")
            cleaned[col] = series.where((series >= low) & (series <= high), other=np.nan)
    return cleaned


def _parse_hhmm_to_hour_bin(time_str: str) -> int:
    hours_str, mins_str = str(time_str).strip().split(":")
    total_minutes = int(hours_str) * 60 + int(mins_str)
    return total_minutes // 60


def parse_challenge2012_patient_file(
    file_path: Path,
    *,
    window_hours: int = 48,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Parse one Challenge 2012 `.txt` file into (static_dict, hourly_vitals_df).

    Hourly dataframe has exactly `window_hours` rows (`hour = 0..window_hours-1`),
    with causal forward-fill inside the patient only and NO backfilling.
    """
    raw = pd.read_csv(file_path)
    raw["Parameter"] = raw["Parameter"].astype(str).str.strip()
    raw["Value"] = pd.to_numeric(raw["Value"], errors="coerce")
    # Challenge 2012 encodes missing descriptors/values as -1.
    raw.loc[raw["Value"] == -1, "Value"] = np.nan

    static_rows = raw[raw["Parameter"].isin(_C12_STATIC_PARAMS)]
    static_map: dict[str, Any] = {
        "record_id": int(file_path.stem),
        "age": np.nan,
        "sex": np.nan,
        "icu_type": np.nan,
        "height_cm": np.nan,
        "weight_kg": np.nan,
    }
    for _, row in static_rows.iterrows():
        param = row["Parameter"]
        val = row["Value"]
        if param == "RecordID" and pd.notna(val):
            static_map["record_id"] = int(val)
        elif param == "Age":
            static_map["age"] = float(val) if pd.notna(val) else np.nan
        elif param == "Gender":
            static_map["sex"] = float(val) if pd.notna(val) else np.nan
        elif param == "ICUType":
            static_map["icu_type"] = float(val) if pd.notna(val) else np.nan
        elif param == "Height":
            static_map["height_cm"] = float(val) if pd.notna(val) else np.nan
        elif param == "Weight":
            static_map["weight_kg"] = float(val) if pd.notna(val) else np.nan

    # Dynamic vitals subset
    ts = raw[raw["Parameter"].isin(_C12_DIRECT_MAP)].copy()
    hourly_index = pd.RangeIndex(start=0, stop=window_hours, name="hour")
    grid = pd.DataFrame(index=hourly_index, columns=list(CORE_VITALS) + ["map_mmhg"], dtype=float)

    if not ts.empty:
        active_bounds = bounds or DEFAULT_BOUNDS
        ts["hour"] = ts["Time"].map(_parse_hhmm_to_hour_bin)
        ts = ts[(ts["hour"] >= 0) & (ts["hour"] < window_hours)].copy()
        ts["col"] = ts["Parameter"].map(_C12_DIRECT_MAP)

        # Clip impossible raw sensor artifacts BEFORE hourly aggregation so one
        # bogus spike (e.g., HR=999) cannot corrupt the median of valid readings.
        col_bound_key = {
            "hr": "hr",
            "spo2": "spo2",
            "temp_c": "temp_c",
            "rr": "rr",
            "ni_sys_bp": "sys_bp",
            "inv_sys_bp": "sys_bp",
            "ni_dias_bp": "dias_bp",
            "inv_dias_bp": "dias_bp",
        }
        for raw_col, bound_key in col_bound_key.items():
            if bound_key in active_bounds:
                low, high = active_bounds[bound_key]
                mask = ts["col"] == raw_col
                invalid = mask & ((ts["Value"] < low) | (ts["Value"] > high))
                ts.loc[invalid, "Value"] = np.nan

        pivoted = ts.pivot_table(index="hour", columns="col", values="Value", aggfunc="median")
        pivoted = pivoted.reindex(hourly_index)

        for vital in ("hr", "spo2", "temp_c", "rr"):
            if vital in pivoted.columns:
                grid[vital] = pivoted[vital]

        # Prefer non-invasive BP, falling back to invasive arterial line where missing.
        ni_sys = pivoted.get("ni_sys_bp", pd.Series(np.nan, index=hourly_index))
        inv_sys = pivoted.get("inv_sys_bp", pd.Series(np.nan, index=hourly_index))
        ni_dias = pivoted.get("ni_dias_bp", pd.Series(np.nan, index=hourly_index))
        inv_dias = pivoted.get("inv_dias_bp", pd.Series(np.nan, index=hourly_index))
        ni_map = pivoted.get("ni_map", pd.Series(np.nan, index=hourly_index))
        inv_map = pivoted.get("inv_map", pd.Series(np.nan, index=hourly_index))

        grid["sys_bp"] = ni_sys.combine_first(inv_sys)
        grid["dias_bp"] = ni_dias.combine_first(inv_dias)
        derived_map = (grid["sys_bp"] + 2.0 * grid["dias_bp"]) / 3.0
        grid["map_mmhg"] = ni_map.combine_first(inv_map).combine_first(derived_map)

    grid = apply_physiological_bounds(grid, bounds=bounds)
    # Invalidate impossible paired BP where diastolic >= systolic.
    bad_bp = grid["dias_bp"].notna() & grid["sys_bp"].notna() & (grid["dias_bp"] >= grid["sys_bp"])
    grid.loc[bad_bp, ["sys_bp", "dias_bp", "map_mmhg"]] = np.nan

    # Preserve raw observation mask BEFORE causal forward fill (useful for LSTM in Phase 7).
    for col in CORE_VITALS:
        grid[f"{col}_obs"] = grid[col].notna().astype(float)

    # Strict causal forward fill ONLY (no bfill so future readings never leak backward!).
    for col in (*CORE_VITALS, "map_mmhg"):
        grid[col] = grid[col].ffill()

    grid = grid.reset_index()
    grid.insert(0, "record_id", static_map["record_id"])
    return static_map, grid


def build_challenge2012_tables(
    challenge_dir: Path,
    *,
    window_hours: int = 48,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all matched Challenge 2012 Set A patients into (static_df, hourly_df)."""
    outcomes = pd.read_csv(challenge_dir / "Outcomes-a.txt")
    outcomes["RecordID"] = outcomes["RecordID"].astype(int)
    label_map = dict(zip(outcomes["RecordID"], outcomes["In-hospital_death"], strict=True))

    static_rows: list[dict[str, Any]] = []
    hourly_frames: list[pd.DataFrame] = []

    for txt_path in sorted((challenge_dir / "set-a").glob("*.txt")):
        if not txt_path.stem.isdigit():
            continue
        record_id = int(txt_path.stem)
        if record_id not in label_map:
            continue
        static_row, hourly_df = parse_challenge2012_patient_file(
            txt_path,
            window_hours=window_hours,
            bounds=bounds,
        )
        static_row["label"] = int(label_map[record_id])
        static_rows.append(static_row)
        hourly_frames.append(hourly_df)

    static_df = pd.DataFrame(static_rows)
    hourly_df = pd.concat(hourly_frames, ignore_index=True) if hourly_frames else pd.DataFrame()
    return static_df, hourly_df


def load_eicu_demo_vitals(
    eicu_dir: Path,
    *,
    bounds: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load eICU-CRD Demo patient metadata and aligned 5-min vitals for anomaly modeling."""
    patients = pd.read_csv(
        eicu_dir / "patient.csv.gz",
        usecols=[
            "patientunitstayid",
            "uniquepid",
            "gender",
            "age",
            "hospitaldischargestatus",
        ],
    )
    patients["survived"] = (
        patients["hospitaldischargestatus"].astype(str).str.strip().str.lower() == "alive"
    )

    periodic = pd.read_csv(
        eicu_dir / "vitalPeriodic.csv.gz",
        usecols=[
            "patientunitstayid",
            "observationoffset",
            "heartrate",
            "respiration",
            "sao2",
            "temperature",
            "systemicsystolic",
            "systemicdiastolic",
            "systemicmean",
        ],
    ).rename(
        columns={
            "heartrate": "hr",
            "respiration": "rr",
            "sao2": "spo2",
            "temperature": "temp_c",
            "systemicsystolic": "sys_bp",
            "systemicdiastolic": "dias_bp",
            "systemicmean": "map_mmhg",
        }
    )

    periodic = periodic.sort_values(["patientunitstayid", "observationoffset"])
    periodic = apply_physiological_bounds(periodic, bounds=bounds)
    derived_map = (periodic["sys_bp"] + 2.0 * periodic["dias_bp"]) / 3.0
    periodic["map_mmhg"] = periodic["map_mmhg"].combine_first(derived_map)
    return patients, periodic

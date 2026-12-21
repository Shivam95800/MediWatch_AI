"""Raw dataset integrity validation for Challenge 2012 Set A and eICU-CRD Demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

CHALLENGE_OUTCOME_COLS = frozenset({"RecordID", "In-hospital_death"})
EICU_PATIENT_COLS = frozenset({"patientunitstayid", "uniquepid", "hospitaldischargestatus"})
EICU_PERIODIC_COLS = frozenset(
    {"patientunitstayid", "observationoffset", "heartrate", "respiration", "sao2", "temperature"}
)


def validate_challenge2012_raw(challenge_dir: Path) -> dict[str, Any]:
    """Validate Challenge 2012 Set A directory layout and `Outcomes-a.txt` integrity."""
    outcomes_path = challenge_dir / "Outcomes-a.txt"
    records_dir = challenge_dir / "set-a"

    if not outcomes_path.exists():
        raise FileNotFoundError(f"Missing Outcomes-a.txt at {outcomes_path}")
    if not records_dir.is_dir():
        raise FileNotFoundError(f"Missing set-a directory at {records_dir}")

    outcomes = pd.read_csv(outcomes_path)
    missing_cols = sorted(CHALLENGE_OUTCOME_COLS - set(outcomes.columns))
    if missing_cols:
        raise ValueError(f"Outcomes-a.txt missing required columns: {missing_cols}")

    if outcomes["RecordID"].duplicated().any():
        raise ValueError("Outcomes-a.txt contains duplicate RecordID entries.")

    labels = set(outcomes["In-hospital_death"].dropna().unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Unexpected outcome labels in Outcomes-a.txt: {labels}")

    txt_files = sorted(records_dir.glob("*.txt"))
    available_ids = {int(p.stem) for p in txt_files if p.stem.isdigit()}
    outcome_ids = set(outcomes["RecordID"].astype(int).tolist())
    matched = len(available_ids & outcome_ids)
    if matched == 0:
        raise ValueError("No matching patient .txt records found for Outcomes-a.txt RecordIDs.")

    positives = int((outcomes["In-hospital_death"] == 1).sum())
    total = int(len(outcomes))
    return {
        "dataset": "challenge2012_set_a",
        "outcome_rows": total,
        "record_files": len(txt_files),
        "matched_records": matched,
        "positive_deaths": positives,
        "mortality_rate": round(positives / total, 4) if total else 0.0,
        "missing_outcome_labels": int(outcomes["In-hospital_death"].isna().sum()),
    }


def validate_eicu_demo_raw(eicu_dir: Path) -> dict[str, Any]:
    """Validate required CSV files and headers for eICU-CRD Demo v2.0.1."""
    patient_path = eicu_dir / "patient.csv.gz"
    periodic_path = eicu_dir / "vitalPeriodic.csv.gz"
    aperiodic_path = eicu_dir / "vitalAperiodic.csv.gz"

    for path in (patient_path, periodic_path, aperiodic_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing eICU Demo file: {path}")

    patient_cols = set(pd.read_csv(patient_path, nrows=0).columns)
    periodic_cols = set(pd.read_csv(periodic_path, nrows=0).columns)

    missing_p = sorted(EICU_PATIENT_COLS - patient_cols)
    missing_v = sorted(EICU_PERIODIC_COLS - periodic_cols)
    if missing_p:
        raise ValueError(f"patient.csv.gz missing columns: {missing_p}")
    if missing_v:
        raise ValueError(f"vitalPeriodic.csv.gz missing columns: {missing_v}")

    patients = pd.read_csv(patient_path, usecols=["patientunitstayid", "uniquepid"])
    return {
        "dataset": "eicu_crd_demo",
        "unit_stays": int(patients["patientunitstayid"].nunique()),
        "unique_patients": int(patients["uniquepid"].nunique()),
        "files_present": [patient_path.name, periodic_path.name, aperiodic_path.name],
    }

"""Unit tests for the Phase 4 ml/ data validation, splitting, and feature pipeline.

Uses tiny deterministic synthetic test fixtures in `tmp_path` (NOT real patient data)
so tests run completely offline with zero network dependency.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.src.data.preprocess import (
    apply_physiological_bounds,
    build_challenge2012_tables,
    parse_challenge2012_patient_file,
)
from ml.src.data.splits import assert_disjoint_splits, create_patient_splits
from ml.src.data.validate import validate_challenge2012_raw
from ml.src.features.vitals_features import (
    TrainOnlyImputerScaler,
    build_serving_aligned_features,
    compute_feature_schema,
)


def _write_synthetic_c12_record(path: Path, record_id: int, lines: list[str]) -> None:
    content = "Time,Parameter,Value\n" + f"00:00,RecordID,{record_id}\n" + "\n".join(lines) + "\n"
    path.write_text(content, encoding="utf-8")


def test_patient_splits_are_disjoint_and_reproducible() -> None:
    ids = list(range(1000, 1200))
    labels = [1 if i % 7 == 0 else 0 for i in range(200)]

    s1 = create_patient_splits(ids, labels, seed=42)
    s2 = create_patient_splits(ids, labels, seed=42)
    assert s1 == s2
    assert_disjoint_splits(s1)
    assert len(s1["train"]) + len(s1["val"]) + len(s1["test"]) == 200

    with pytest.raises(ValueError):
        assert_disjoint_splits({"train": [1, 2], "val": [2, 3], "test": [4]})


def test_group_splits_prevent_repeat_patient_leakage() -> None:
    # 50 unique patients each with 3 ICU stays -> no patient may cross splits.
    stay_ids = list(range(150))
    patient_groups = [f"P{i // 3:03d}" for i in range(150)]
    labels = [1 if (i // 3) % 5 == 0 else 0 for i in range(150)]

    splits = create_patient_splits(stay_ids, labels, group_ids=patient_groups, seed=42)
    id_to_group = dict(zip(stay_ids, patient_groups, strict=True))
    train_g = {id_to_group[sid] for sid in splits["train"]}
    val_g = {id_to_group[sid] for sid in splits["val"]}
    test_g = {id_to_group[sid] for sid in splits["test"]}
    assert not (train_g & val_g)
    assert not (train_g & test_g)
    assert not (val_g & test_g)


def test_challenge2012_parser_is_causal_and_handles_sentinels(tmp_path: Path) -> None:
    rec_path = tmp_path / "132539.txt"
    _write_synthetic_c12_record(
        rec_path,
        132539,
        [
            "00:00,Age,65",
            "00:00,Gender,1",
            "00:00,Height,-1",  # sentinel missing
            "02:15,HR,88",
            "02:15,HR,999",  # impossible artifact -> NaN
            "02:15,NISysABP,120",
            "02:15,SysABP,140",  # should lose to non-invasive
            "02:15,NIDiasABP,80",
            "02:15,SaO2,96",
            "04:00,HR,102",
        ],
    )
    static_row, hourly = parse_challenge2012_patient_file(rec_path, window_hours=6)

    assert static_row["age"] == 65.0
    assert np.isnan(static_row["height_cm"])  # -1 mapped to NaN
    assert len(hourly) == 6
    # Hours 0 and 1 MUST stay NaN (no backward fill from hour 2!)
    assert pd.isna(hourly.loc[0, "hr"])
    assert pd.isna(hourly.loc[1, "hr"])
    # Hour 2 keeps non-invasive BP & ignores HR=999
    assert hourly.loc[2, "hr"] == 88.0
    assert hourly.loc[2, "sys_bp"] == 120.0
    assert hourly.loc[2, "dias_bp"] == 80.0
    assert round(hourly.loc[2, "map_mmhg"], 1) == 93.3
    # Hour 3 forward-fills from hour 2, observation mask stays 0
    assert hourly.loc[3, "hr"] == 88.0
    assert hourly.loc[3, "hr_obs"] == 0.0
    assert hourly.loc[2, "hr_obs"] == 1.0


def test_physiological_bounds_clip_impossible_values() -> None:
    df = pd.DataFrame({"hr": [70.0, 5.0, 310.0], "spo2": [98.0, 120.0, 30.0]})
    cleaned = apply_physiological_bounds(df)
    assert cleaned["hr"].iloc[0] == 70.0
    assert pd.isna(cleaned["hr"].iloc[1])
    assert pd.isna(cleaned["hr"].iloc[2])
    assert pd.isna(cleaned["spo2"].iloc[1])
    assert pd.isna(cleaned["spo2"].iloc[2])


def test_validate_and_features_end_to_end_on_fixture(tmp_path: Path) -> None:
    c12_dir = tmp_path / "challenge2012"
    set_a = c12_dir / "set-a"
    set_a.mkdir(parents=True)
    outcomes = ["RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death"]
    for idx in range(2):
        rid = 2000 + idx
        outcomes.append(f"{rid},10,4,5,-1,{idx}")
        _write_synthetic_c12_record(
            set_a / f"{rid}.txt",
            rid,
            [
                "00:00,Age,58",
                "00:00,Gender,0",
                "00:30,HR,80",
                "00:30,NISysABP,100",
                "00:30,NIDiasABP,60",
                "00:30,SaO2,92",
                "02:30,HR,100",
            ],
        )
    (c12_dir / "Outcomes-a.txt").write_text("\n".join(outcomes) + "\n", encoding="utf-8")

    summary = validate_challenge2012_raw(c12_dir)
    assert summary["matched_records"] == 2
    assert summary["positive_deaths"] == 1

    static_df, hourly_df = build_challenge2012_tables(c12_dir, window_hours=4)
    feats = build_serving_aligned_features(static_df, hourly_df, include_missingness=False)
    assert len(feats) == 2
    assert feats.loc[0, "hr_last"] == 100.0
    assert feats.loc[0, "shock_index_last"] == 1.0  # 100 / 100
    assert feats.loc[0, "pulse_pressure_last"] == 40.0  # 100 - 60
    assert feats.loc[0, "spo2_deficit_last"] == 3.0  # 95 - 92

    cols = [c for c in feats.columns if c not in ("record_id", "label")]
    schema_a = compute_feature_schema(
        cols, dataset_name="fixture", window_hours=4, include_missingness=False
    )
    schema_b = compute_feature_schema(
        cols, dataset_name="fixture", window_hours=4, include_missingness=False
    )
    assert schema_a["sha256"] == schema_b["sha256"]


def test_train_only_imputer_scaler_enforces_fit_invariant() -> None:
    x_train = np.array([[1.0, 10.0], [3.0, 20.0], [5.0, np.nan]])
    x_test = np.array([[100.0, 1000.0]])  # huge outlier must NOT influence train stats

    scaler = TrainOnlyImputerScaler()
    with pytest.raises(RuntimeError):
        scaler.transform(x_test)

    x_tr_scaled = scaler.fit_transform(x_train)
    assert np.isclose(x_tr_scaled[:, 0].mean(), 0.0)
    # Train median for column 1 is 15.0, unaffected by test value 1000.0
    assert np.isclose(scaler.imputer.statistics_[1], 15.0)
    assert scaler.transform(x_test)[0, 0] > 10.0

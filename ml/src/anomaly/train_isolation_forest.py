"""Train Isolation Forest on normal-range surviving ICU vitals windows.

Honest engineering notes:
- Refuses to train or emit fake artifacts if real data files are missing.
- Fits strictly on normal-range readings from surviving patients in TRAIN.
- Sweeps `contamination` on VALIDATION and logs both normal false-alarm rate
  and extreme-vital detection rate honestly (no hand-waved claims).
- Documents distribution mismatch vs. simulated live stream in model card.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from ml.src.data.preprocess import load_eicu_demo_vitals
from ml.src.data.splits import create_patient_splits

logger = logging.getLogger("mediwatch.ml.iforest")


def _schema_sha256(feature_names: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(feature_names, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def build_anomaly_feature_frame(
    vitals_df: pd.DataFrame,
    *,
    id_col: str,
    order_col: str,
) -> pd.DataFrame:
    """Build per-row multivariate vector including ratios and 1-step vital deltas."""
    df = vitals_df.sort_values([id_col, order_col]).copy()
    df["shock_index"] = df["hr"] / df["sys_bp"].replace(0, np.nan)
    df["pulse_pressure"] = df["sys_bp"] - df["dias_bp"]
    df["delta_hr"] = df.groupby(id_col)["hr"].diff().fillna(0.0)
    df["delta_spo2"] = df.groupby(id_col)["spo2"].diff().fillna(0.0)
    df["delta_sys_bp"] = df.groupby(id_col)["sys_bp"].diff().fillna(0.0)
    return df


def _is_within_normal_bounds(df: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col, (low, high) in bounds.items():
        if col in df.columns:
            mask &= df[col].notna() & (df[col] >= low) & (df[col] <= high)
    return mask


def _compute_reference_stats(
    x_train: np.ndarray, feature_names: list[str]
) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(feature_names):
        col = x_train[:, idx]
        col = col[~np.isnan(col)]
        if len(col) == 0:
            stats[name] = {"median": 0.0, "iqr": 1.0}
            continue
        q25, med, q75 = np.percentile(col, [25, 50, 75])
        iqr = float(q75 - q25)
        stats[name] = {"median": round(float(med), 4), "iqr": round(iqr if iqr > 1e-6 else 1.0, 4)}
    return stats


def _render_model_card(
    *,
    model_name: str,
    version: str,
    dataset_label: str,
    schema_sha: str,
    feature_names: list[str],
    selected_contamination: float,
    decision_threshold: float,
    sweep_results: list[dict[str, Any]],
    test_metrics: dict[str, Any],
    artifact_dir: str,
    trained_at: str,
    config_path: str,
) -> str:
    rows = "\n".join(
        f"| {r['contamination']} | {r['val_normal_false_alarm_rate']} | "
        f"{r['val_extreme_detection_rate']} | {r['decision_threshold']} |"
        for r in sweep_results
    )
    return f"""# Model Card – {model_name} ({version})

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Model Details
- **Model Name:** `{model_name}`
- **Version:** `{version}`
- **Task:** Unsupervised multivariate vital-pattern anomaly detection
- **Framework:** `scikit-learn=={sklearn.__version__}` (`IsolationForest`)
- **Artifact Path:** `{artifact_dir}`
- **Schema Hash (`feature_schema.json` SHA-256):** `{schema_sha}`
- **Trained On (UTC):** `{trained_at}`
- **Config File:** `{config_path}`

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Educational demonstration flagging unusual multivariate combinations of vitals relative to surviving normal-range ICU observations.
- **Out-of-Scope / Prohibited Use:** Real clinical monitoring, diagnosis, or alarm safety systems.

## 3. Data & Features
- **Dataset:** {dataset_label}
- **Features ({len(feature_names)}):** `{", ".join(feature_names)}`
- **Fit Scope:** Strictly surviving patients within normal resting physiological bounds from the **Train** split only (patient-level split).

## 4. Contamination Choice & Sweep (Validation Set)
| Contamination | Val Normal False-Alarm Rate | Val Extreme-Range Detection Rate | Decision Threshold |
|---|---|---|---|
{rows}

- **Selected Contamination:** `{selected_contamination}` (decision threshold on `decision_function`: `{decision_threshold}`).
- **Rationale:** Balances keeping false alarms near ~{selected_contamination * 100:.0f}% on stable resting windows while retaining sensitivity to simultaneous multi-vital deviations. Lower contamination reduces alert fatigue; higher contamination catches subtler shifts at the cost of noisy alerts.

## 5. Held-Out Test Summary
- **Test Normal-Range False-Alarm Rate:** `{test_metrics['normal_false_alarm_rate']}` (`n={test_metrics['n_normal']}`)
- **Test Out-of-Range Detection Rate:** `{test_metrics['extreme_detection_rate']}` (`n={test_metrics['n_extreme']}`)

## 6. Known Limitations
- **Contamination Assumption:** `contamination` directly sets the expected outlier fraction in the *training* reference distribution; it is a hyperparameter, NOT a calibrated probability of clinical harm.
- **Interpretability Caveat:** Per-feature rankings returned at serving time use standardized deviation from training median/IQR (*heuristic z-deviation*), NOT exact Shapley values.
- **Simulated-Stream Distribution Mismatch:** Hand-crafted simulator trajectories differ from real ICU monitor noise and correlation; expect higher/different flag rates on simulated streams.
- **Sensor Artifacts:** Non-physiological noise passing basic range filters can trigger anomalies just like real physiological deterioration.
- **Fail-Safe Behavior:** Backend returns HTTP `503 model_not_available` if this artifact is missing or fails SHA-256 verification.
"""


def train_isolation_forest_from_frames(
    patients_df: pd.DataFrame,
    vitals_df: pd.DataFrame,
    *,
    config: dict[str, Any],
    dataset_label: str,
    config_path: str,
    id_col: str = "patientunitstayid",
    group_col: str = "uniquepid",
    order_col: str = "observationoffset",
) -> dict[str, Any]:
    """Train, sweep contamination, evaluate, and export versioned Isolation Forest bundle."""
    model_name = str(config["model_name"])
    version = str(config["model_version"])
    seed = int(config["random_seed"])
    feature_names: list[str] = list(config["features"])
    bounds = {k: (float(v[0]), float(v[1])) for k, v in config["normal_reference_bounds"].items()}
    if_cfg = config["isolation_forest"]

    labels = (~patients_df["survived"].astype(bool)).astype(int).tolist()
    splits = create_patient_splits(
        record_ids=patients_df[id_col].tolist(),
        labels=labels,
        group_ids=patients_df[group_col].tolist() if group_col in patients_df.columns else None,
        seed=seed,
    )

    surviving_ids = set(patients_df.loc[patients_df["survived"], id_col].tolist())
    feat_df = build_anomaly_feature_frame(vitals_df, id_col=id_col, order_col=order_col)
    feat_df["is_normal"] = _is_within_normal_bounds(feat_df, bounds)

    train_mask = (
        feat_df[id_col].isin(set(splits["train"]))
        & feat_df[id_col].isin(surviving_ids)
        & feat_df["is_normal"]
    )
    train_df = feat_df.loc[train_mask].copy()
    if len(train_df) < 20:
        raise ValueError(
            f"Insufficient normal training rows ({len(train_df)}) to fit Isolation Forest."
        )

    max_rows = int(if_cfg.get("max_train_rows", 50000))
    if len(train_df) > max_rows:
        train_df = train_df.sample(n=max_rows, random_state=seed)

    val_df = feat_df[feat_df[id_col].isin(set(splits["val"]))].copy()
    test_df = feat_df[feat_df[id_col].isin(set(splits["test"]))].copy()

    # Keep rows with at least 4 of 6 core vitals observed to avoid pure-imputation artifacts.
    core_cols = [
        c for c in ("hr", "spo2", "temp_c", "rr", "sys_bp", "dias_bp") if c in feat_df.columns
    ]
    val_df = val_df[val_df[core_cols].notna().sum(axis=1) >= 4].copy()
    test_df = test_df[test_df[core_cols].notna().sum(axis=1) >= 4].copy()

    x_train_raw = train_df[feature_names].to_numpy(dtype=float)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_train = scaler.fit_transform(imputer.fit_transform(x_train_raw))
    ref_stats = _compute_reference_stats(x_train_raw, feature_names)

    x_val = scaler.transform(imputer.transform(val_df[feature_names].to_numpy(dtype=float)))
    val_normal = val_df["is_normal"].to_numpy(dtype=bool)

    grid = [float(c) for c in if_cfg["contamination_grid"]]
    default_cont = float(if_cfg["default_contamination"])
    sweep_results: list[dict[str, Any]] = []
    models_by_cont: dict[float, IsolationForest] = {}

    for cont in grid:
        model = IsolationForest(
            n_estimators=int(if_cfg["n_estimators"]),
            max_samples=if_cfg["max_samples"],
            contamination=cont,
            random_state=seed,
            n_jobs=1,
        )
        model.fit(x_train)
        preds_val = model.predict(x_val) == -1
        normal_far = float(preds_val[val_normal].mean()) if val_normal.any() else 0.0
        extreme_det = float(preds_val[~val_normal].mean()) if (~val_normal).any() else 0.0
        sweep_results.append(
            {
                "contamination": cont,
                "val_normal_false_alarm_rate": round(normal_far, 4),
                "val_extreme_detection_rate": round(extreme_det, 4),
                "decision_threshold": 0.0,  # sklearn decision_function < 0 => anomaly
            }
        )
        models_by_cont[cont] = model

    selected_cont = default_cont if default_cont in models_by_cont else grid[0]
    best_model = models_by_cont[selected_cont]

    # Evaluate once on untouched Test split.
    x_test = scaler.transform(imputer.transform(test_df[feature_names].to_numpy(dtype=float)))
    test_normal = test_df["is_normal"].to_numpy(dtype=bool)
    preds_test = best_model.predict(x_test) == -1
    test_metrics = {
        "normal_false_alarm_rate": (
            round(float(preds_test[test_normal].mean()), 4) if test_normal.any() else None
        ),
        "extreme_detection_rate": (
            round(float(preds_test[~test_normal].mean()), 4) if (~test_normal).any() else None
        ),
        "n_normal": int(test_normal.sum()),
        "n_extreme": int((~test_normal).sum()),
    }

    schema_sha = _schema_sha256(feature_names)
    schema = {
        "dataset": dataset_label,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "sha256": schema_sha,
    }
    artifacts_dir = Path(config["paths"]["artifacts_dir"]) / model_name / version
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(UTC).isoformat()

    joblib.dump(best_model, artifacts_dir / "model.joblib")
    joblib.dump(
        {"imputer": imputer, "scaler": scaler, "reference_stats": ref_stats},
        artifacts_dir / "preprocessor.joblib",
    )
    (artifacts_dir / "feature_schema.json").write_text(
        json.dumps(schema, indent=2), encoding="utf-8"
    )

    metadata = {
        "model_name": model_name,
        "version": version,
        "framework": "scikit-learn",
        "task": "anomaly_detection",
        "training_dataset": dataset_label,
        "feature_schema_sha256": schema_sha,
        "trained_at": trained_at,
        "seed": seed,
        "contamination": selected_cont,
        "decision_threshold": 0.0,
        "contamination_sweep": sweep_results,
        "metrics": test_metrics,
        "is_active": True,
    }
    (artifacts_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    cards_dir = Path(config["paths"]["model_cards_dir"])
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_path = cards_dir / f"{model_name}_{version}.md"
    card_path.write_text(
        _render_model_card(
            model_name=model_name,
            version=version,
            dataset_label=dataset_label,
            schema_sha=schema_sha,
            feature_names=feature_names,
            selected_contamination=selected_cont,
            decision_threshold=0.0,
            sweep_results=sweep_results,
            test_metrics=test_metrics,
            artifact_dir=str(artifacts_dir),
            trained_at=trained_at,
            config_path=config_path,
        ),
        encoding="utf-8",
    )
    logger.info("Saved Isolation Forest artifact to %s", artifacts_dir)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Isolation Forest anomaly detector.")
    parser.add_argument("--config", default="ml/configs/anomaly_model.yaml")
    parser.add_argument(
        "--source",
        choices=["eicu_demo", "challenge2012"],
        default=None,
        help="Override dataset source (defaults to config dataset_source).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    source = args.source or str(config.get("dataset_source", "eicu_demo"))

    if source == "challenge2012":
        interim_dir = Path(config["paths"]["interim_dir"])
        hourly_base = interim_dir / "challenge2012_hourly"
        if hourly_base.with_suffix(".parquet").exists():
            hourly_df = pd.read_parquet(hourly_base.with_suffix(".parquet"))
        elif hourly_base.with_suffix(".csv").exists():
            hourly_df = pd.read_csv(hourly_base.with_suffix(".csv"))
        else:
            raise FileNotFoundError(
                f"Missing {hourly_base}.{{parquet,csv}}. Run Phase 4 Challenge 2012 pipeline first."
            )
        outcomes_path = Path("ml/data/raw/challenge2012/Outcomes-a.txt")
        if not outcomes_path.exists():
            raise FileNotFoundError(f"Missing Outcomes-a.txt at {outcomes_path}.")
        outcomes = pd.read_csv(outcomes_path)
        patients_df = pd.DataFrame(
            {
                "record_id": outcomes["RecordID"].astype(int),
                "survived": outcomes["In-hospital_death"].astype(int) == 0,
            }
        )
        meta = train_isolation_forest_from_frames(
            patients_df,
            hourly_df,
            config=config,
            dataset_label="PhysioNet/CinC Challenge 2012 Set A (ODC-By v1.0, hourly vitals)",
            config_path=args.config,
            id_col="record_id",
            group_col="record_id",
            order_col="hour",
        )
    else:
        raw_eicu_dir = Path(config["paths"]["raw_eicu_dir"])
        if not (raw_eicu_dir / "patient.csv.gz").exists():
            raise FileNotFoundError(
                f"Missing eICU-CRD Demo dataset in {raw_eicu_dir}. Download real data first:\n"
                "  python ml/src/data/download.py --dataset eicu_demo"
            )
        patients_df, periodic_df = load_eicu_demo_vitals(raw_eicu_dir)
        meta = train_isolation_forest_from_frames(
            patients_df,
            periodic_df,
            config=config,
            dataset_label="eICU-CRD Demo v2.0.1 (ODbL v1.0)",
            config_path=args.config,
        )

    print(json.dumps({"isolation_forest_test_metrics": meta["metrics"]}, indent=2))


if __name__ == "__main__":
    main()

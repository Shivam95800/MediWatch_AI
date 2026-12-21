"""Train Logistic Regression baseline and XGBoost outcome-risk models.

Non-negotiable rules:
- Loads ONLY real preprocessed data produced by Phase 4 (`ml/data/processed/`).
- Refuses to train or emit fake artifacts if real data files are missing.
- Fits imputers/scalers strictly on TRAIN; tunes threshold strictly on VAL;
  evaluates once on untouched TEST.
- Saves versioned artifact bundle (`model.joblib`, `preprocessor.joblib`,
  `feature_schema.json`, `metadata.json`) + honest completed model card.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.src.evaluation.metrics import (
    compute_classification_metrics,
    compute_shap_summary,
    find_best_threshold,
    save_evaluation_plots,
)

logger = logging.getLogger("mediwatch.ml.train_outcome")


def _load_split_table(processed_dir: Path, split_name: str) -> pd.DataFrame:
    parquet_path = processed_dir / f"{split_name}_vitals.parquet"
    csv_path = processed_dir / f"{split_name}_vitals.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"Missing processed dataset file for split '{split_name}' in {processed_dir}. "
        "Download real open-access data and run Phase 4 first:\n"
        "  python ml/src/data/download.py --dataset challenge2012\n"
        "  python -m ml.src.data.run_pipeline --config ml/configs/data_pipeline.yaml"
    )


def _measure_cpu_latency_ms(
    predict_fn, x_sample: np.ndarray, repeats: int = 50
) -> dict[str, float]:
    single = x_sample[:1]
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(single)
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "median_ms": round(float(np.median(times)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
    }


def _render_model_card(
    *,
    model_name: str,
    version: str,
    dataset_name: str,
    schema: dict[str, Any],
    xgb_metrics: dict[str, Any],
    logreg_metrics: dict[str, Any],
    latency_ms: dict[str, float],
    top_shap: list[dict[str, float]] | None,
    artifact_dir: str,
    trained_at: str,
    config_path: str,
    train_n: int,
    val_n: int,
    test_n: int,
) -> str:
    cm = xgb_metrics["confusion_matrix"]
    shap_lines = (
        "\n".join(f"- `{item['feature']}`: {item['mean_abs_shap']}" for item in top_shap[:10])
        if top_shap
        else "- SHAP plot skipped (`shap` not installed)."
    )
    return f"""# Model Card – {model_name} ({version})

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Model Details
- **Model Name:** `{model_name}`
- **Version:** `{version}`
- **Task:** Binary ICU in-hospital mortality-risk proxy (serving-aligned vitals only)
- **Framework Versions:** `xgboost=={xgb.__version__}`, `scikit-learn=={sklearn.__version__}`
- **Artifact Path:** `{artifact_dir}`
- **Schema Hash (`feature_schema.json` SHA-256):** `{schema["sha256"]}`
- **Trained On (UTC):** `{trained_at}`
- **Config File:** `{config_path}`

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Educational/portfolio demonstration of real-time analytics pipelines and model serving.
- **Out-of-Scope / Prohibited Use:** Any clinical decision-making, diagnosis, triage, or real patient care.

## 3. Training Data & Split
- **Dataset:** {dataset_name} (ODC-By v1.0, Open Access)
- **Split Strategy:** Patient-level (`RecordID`), stratified by `In-hospital_death` — Train: `{train_n}`, Val: `{val_n}`, Test: `{test_n}`
- **Test Prevalence:** `{xgb_metrics["prevalence"]}`

## 4. Features & Preprocessing
- **Feature Count:** `{schema["n_features"]}` (strictly serving-aligned runtime vitals + demographics)
- **Missing Value Handling:** Median imputation fitted **strictly on Train**
- **Imbalance Strategy:** `scale_pos_weight = n_neg / n_pos` (XGBoost), `class_weight='balanced'` (LogReg)

## 5. Held-Out Test Evaluation Results
| Metric | LogReg Baseline | XGBoost ({version}) |
|---|---|---|
| AUROC | {logreg_metrics["auroc"]} | {xgb_metrics["auroc"]} |
| AUPRC | {logreg_metrics["auprc"]} | {xgb_metrics["auprc"]} |
| Brier Score (lower=better) | {logreg_metrics["brier"]} | {xgb_metrics["brier"]} |
| Precision @ Threshold | {logreg_metrics["precision"]} | {xgb_metrics["precision"]} |
| Recall @ Threshold | {logreg_metrics["recall"]} | {xgb_metrics["recall"]} |
| Specificity @ Threshold | {logreg_metrics["specificity"]} | {xgb_metrics["specificity"]} |
| F2 @ Threshold | {logreg_metrics["f2"]} | {xgb_metrics["f2"]} |
| Alert Threshold (tuned on Val) | {logreg_metrics["threshold"]} | {xgb_metrics["threshold"]} |

- **XGBoost Confusion Matrix (Test):** TP=`{cm["tp"]}`, FP=`{cm["fp"]}`, TN=`{cm["tn"]}`, FN=`{cm["fn"]}`
- **CPU Inference Latency (single patient):** median `{latency_ms["median_ms"]} ms`, p95 `{latency_ms["p95_ms"]} ms`

## 6. Top SHAP Drivers (Global)
{shap_lines}

## 7. Known Limitations & Ethical Considerations
- **Simulated-Stream Distribution Mismatch:** Trained on irregular adult ICU research data (including arterial `SaO2` lab values), NOT synthetic continuous live simulator ticks (`SpO2`). Scores on simulated feeds are for systems demonstration only.
- **Population Scope:** Adult US ICU cohort from 2012; not representative of pediatric, general-ward, or modern global populations.
- **Fail-Safe Behavior:** Backend returns HTTP `503 model_not_available` if this artifact bundle is missing or fails SHA-256 schema validation.
"""


def train_outcome_models(config_path: Path) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    processed_dir = Path(config["paths"]["processed_dir"])
    artifacts_root = Path(config["paths"]["artifacts_dir"])
    model_cards_dir = Path(config["paths"]["model_cards_dir"])
    version = str(config["model_version"])
    seed = int(config["random_seed"])
    dataset_name = str(config["dataset_name"])

    schema_path = processed_dir / "feature_schema.json"
    if not schema_path.exists():
        raise FileNotFoundError(
            f"Missing feature_schema.json at {schema_path}. Run Phase 4 preprocessing first."
        )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    feature_cols: list[str] = schema["feature_names"]

    train_df = _load_split_table(processed_dir, "train")
    val_df = _load_split_table(processed_dir, "val")
    test_df = _load_split_table(processed_dir, "test")

    x_train_raw = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["label"].to_numpy(dtype=int)
    x_val_raw = val_df[feature_cols].to_numpy(dtype=float)
    y_val = val_df["label"].to_numpy(dtype=int)
    x_test_raw = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df["label"].to_numpy(dtype=int)

    trained_at = datetime.now(UTC).isoformat()
    thresh_cfg = config["threshold_tuning"]

    # --- 1. Logistic Regression Baseline ---
    lr_cfg = config["logistic_regression"]
    lr_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=float(lr_cfg["C"]),
                    max_iter=int(lr_cfg["max_iter"]),
                    class_weight=lr_cfg["class_weight"],
                    random_state=seed,
                ),
            ),
        ]
    )
    lr_pipeline.fit(x_train_raw, y_train)
    lr_val_prob = lr_pipeline.predict_proba(x_val_raw)[:, 1]
    lr_thresh = find_best_threshold(
        y_val,
        lr_val_prob,
        metric=str(thresh_cfg["metric"]),
        grid_min=float(thresh_cfg["grid_min"]),
        grid_max=float(thresh_cfg["grid_max"]),
        grid_steps=int(thresh_cfg["grid_steps"]),
    )
    lr_test_prob = lr_pipeline.predict_proba(x_test_raw)[:, 1]
    lr_metrics = compute_classification_metrics(y_test, lr_test_prob, threshold=lr_thresh)

    lr_dir = artifacts_root / lr_cfg["model_name"] / version
    lr_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_pipeline.named_steps["model"], lr_dir / "model.joblib")
    joblib.dump(
        Pipeline(
            [
                ("imputer", lr_pipeline.named_steps["imputer"]),
                ("scaler", lr_pipeline.named_steps["scaler"]),
            ]
        ),
        lr_dir / "preprocessor.joblib",
    )
    (lr_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (lr_dir / "metadata.json").write_text(
        json.dumps(
            {
                "model_name": lr_cfg["model_name"],
                "version": version,
                "framework": "scikit-learn",
                "task": "mortality_risk_proxy",
                "training_dataset": dataset_name,
                "trained_at": trained_at,
                "seed": seed,
                "alert_threshold": lr_thresh,
                "metrics": lr_metrics,
                "is_active": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # --- 2. XGBoost Outcome Model ---
    xgb_cfg = config["xgboost"]
    xgb_imputer = SimpleImputer(strategy="median")
    x_train = xgb_imputer.fit_transform(x_train_raw)
    x_val = xgb_imputer.transform(x_val_raw)
    x_test = xgb_imputer.transform(x_test_raw)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    xgb_model = xgb.XGBClassifier(
        n_estimators=int(xgb_cfg["n_estimators"]),
        max_depth=int(xgb_cfg["max_depth"]),
        learning_rate=float(xgb_cfg["learning_rate"]),
        subsample=float(xgb_cfg["subsample"]),
        colsample_bytree=float(xgb_cfg["colsample_bytree"]),
        min_child_weight=float(xgb_cfg["min_child_weight"]),
        reg_alpha=float(xgb_cfg["reg_alpha"]),
        reg_lambda=float(xgb_cfg["reg_lambda"]),
        scale_pos_weight=scale_pos_weight,
        eval_metric=str(xgb_cfg["eval_metric"]),
        early_stopping_rounds=int(xgb_cfg["early_stopping_rounds"]),
        random_state=seed,
        n_jobs=1,
    )
    xgb_model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)

    xgb_val_prob = xgb_model.predict_proba(x_val)[:, 1]
    xgb_thresh = find_best_threshold(
        y_val,
        xgb_val_prob,
        metric=str(thresh_cfg["metric"]),
        grid_min=float(thresh_cfg["grid_min"]),
        grid_max=float(thresh_cfg["grid_max"]),
        grid_steps=int(thresh_cfg["grid_steps"]),
    )
    xgb_test_prob = xgb_model.predict_proba(x_test)[:, 1]
    xgb_metrics = compute_classification_metrics(y_test, xgb_test_prob, threshold=xgb_thresh)
    latency_ms = _measure_cpu_latency_ms(lambda arr: xgb_model.predict_proba(arr)[:, 1], x_test)

    xgb_dir = artifacts_root / xgb_cfg["model_name"] / version
    reports_dir = xgb_dir / "reports"
    xgb_dir.mkdir(parents=True, exist_ok=True)

    plots = save_evaluation_plots(
        y_test, xgb_test_prob, output_dir=reports_dir, model_label=f"XGBoost ({version})"
    )
    top_shap = None
    if bool(config.get("shap", {}).get("enabled", True)):
        top_shap = compute_shap_summary(
            xgb_model,
            x_test,
            feature_cols,
            output_dir=reports_dir,
            max_samples=int(config.get("shap", {}).get("max_background_samples", 300)),
        )

    joblib.dump(xgb_model, xgb_dir / "model.joblib")
    joblib.dump(xgb_imputer, xgb_dir / "preprocessor.joblib")
    (xgb_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    metadata = {
        "model_name": xgb_cfg["model_name"],
        "version": version,
        "framework": "xgboost",
        "task": "mortality_risk_proxy",
        "training_dataset": dataset_name,
        "feature_schema_sha256": schema["sha256"],
        "trained_at": trained_at,
        "seed": seed,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "alert_threshold": xgb_thresh,
        "metrics": xgb_metrics,
        "baseline_logreg_metrics": lr_metrics,
        "cpu_latency": latency_ms,
        "top_shap_features": top_shap,
        "plots": plots,
        "is_active": True,
    }
    (xgb_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save completed model card alongside docs.
    model_cards_dir.mkdir(parents=True, exist_ok=True)
    card_path = model_cards_dir / f"{xgb_cfg['model_name']}_{version}.md"
    card_path.write_text(
        _render_model_card(
            model_name=xgb_cfg["model_name"],
            version=version,
            dataset_name=dataset_name,
            schema=schema,
            xgb_metrics=xgb_metrics,
            logreg_metrics=lr_metrics,
            latency_ms=latency_ms,
            top_shap=top_shap,
            artifact_dir=str(xgb_dir),
            trained_at=trained_at,
            config_path=str(config_path),
            train_n=len(train_df),
            val_n=len(val_df),
            test_n=len(test_df),
        ),
        encoding="utf-8",
    )

    logger.info("Saved XGBoost artifact bundle to %s", xgb_dir)
    logger.info("Saved completed model card to %s", card_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LogReg baseline and XGBoost outcome model.")
    parser.add_argument("--config", default="ml/configs/outcome_model.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = train_outcome_models(Path(args.config))
    print(json.dumps({"xgboost_test_metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()

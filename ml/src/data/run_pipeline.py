"""Phase 4 pipeline CLI: validate -> patient-level split -> preprocess -> features.

Strictly NO model training happens in this script (starts in Phase 5).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from ml.src.data.preprocess import build_challenge2012_tables
from ml.src.data.splits import create_patient_splits, save_splits
from ml.src.data.validate import validate_challenge2012_raw, validate_eicu_demo_raw
from ml.src.features.vitals_features import (
    build_serving_aligned_features,
    compute_feature_schema,
    save_feature_schema,
)

logger = logging.getLogger("mediwatch.ml.pipeline")


def _write_table(df: pd.DataFrame, base_path: Path) -> Path:
    """Write parquet if pyarrow/fastparquet exists, otherwise clean CSV fallback."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = base_path.with_suffix(".parquet")
        df.to_parquet(out, index=False)
        return out
    except ImportError:
        out = base_path.with_suffix(".csv")
        df.to_csv(out, index=False)
        return out


def run_challenge2012_pipeline(config: dict) -> dict:
    raw_dir = Path(config["paths"]["raw_dir"]) / "challenge2012"
    interim_dir = Path(config["paths"]["interim_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    seed = int(config["random_seed"])
    window_hours = int(config["datasets"]["challenge2012"]["window_hours"])
    bounds = {k: tuple(v) for k, v in config["physiological_bounds"].items()}

    report: dict = {"challenge2012_validation": validate_challenge2012_raw(raw_dir)}

    static_df, hourly_df = build_challenge2012_tables(
        raw_dir,
        window_hours=window_hours,
        bounds=bounds,
    )
    splits = create_patient_splits(
        record_ids=static_df["record_id"].astype(int).tolist(),
        labels=static_df["label"].astype(int).tolist(),
        train_ratio=float(config["splits"]["train_ratio"]),
        val_ratio=float(config["splits"]["val_ratio"]),
        test_ratio=float(config["splits"]["test_ratio"]),
        seed=seed,
    )
    save_splits(
        splits,
        interim_dir / "splits.json",
        metadata={"dataset": "challenge2012_set_a", "seed": seed, "window_hours": window_hours},
    )

    include_miss = bool(config["features"]["include_missingness_indicators"])
    include_static = bool(config["features"]["include_static_demographics"])
    feat_df = build_serving_aligned_features(
        static_df,
        hourly_df,
        include_missingness=include_miss,
        include_static=include_static,
    )
    feature_cols = [c for c in feat_df.columns if c not in ("record_id", "label")]
    schema = compute_feature_schema(
        feature_cols,
        dataset_name="challenge2012_set_a",
        window_hours=window_hours,
        include_missingness=include_miss,
    )
    save_feature_schema(schema, processed_dir / "feature_schema.json")

    # Persist hourly series for Phase 7 LSTM and tabular splits for Phase 5 XGBoost.
    _write_table(hourly_df, interim_dir / "challenge2012_hourly")
    split_summary = {}
    for split_name, ids in splits.items():
        id_set = set(ids)
        part = feat_df[feat_df["record_id"].isin(id_set)].copy()
        _write_table(part, processed_dir / f"{split_name}_vitals")
        split_summary[split_name] = {
            "rows": int(len(part)),
            "positives": int((part["label"] == 1).sum()),
            "prevalence": round(float((part["label"] == 1).mean()), 4) if len(part) else 0.0,
        }

    report["splits"] = split_summary
    report["feature_schema_sha256"] = schema["sha256"]
    report["n_features"] = schema["n_features"]
    report["missingness_fraction"] = {
        col: round(float(feat_df[col].isna().mean()), 4) for col in feature_cols
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 preprocessing (NO model training).")
    parser.add_argument("--config", default="ml/configs/data_pipeline.yaml")
    parser.add_argument(
        "--check-eicu", action="store_true", help="Also validate eICU-CRD Demo raw files."
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    report = run_challenge2012_pipeline(config)

    if args.check_eicu:
        eicu_dir = Path(config["paths"]["raw_dir"]) / "eicu_demo"
        report["eicu_demo_validation"] = validate_eicu_demo_raw(eicu_dir)

    interim_dir = Path(config["paths"]["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)
    report_path = interim_dir / "data_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Phase 4 pipeline complete. Quality report saved to %s", report_path)


if __name__ == "__main__":
    main()

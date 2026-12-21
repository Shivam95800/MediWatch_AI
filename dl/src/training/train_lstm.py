"""Offline PyTorch LSTM training loop with early stopping and honest XGBoost comparison.

Non-negotiable rules:
- Reuses canonical patient-level split IDs (`ml/data/interim/splits.json`).
- Refuses to train or emit fake artifacts if real data files are missing.
- Saves pure JSON `preprocessor.json` + safe `state_dict` (`model.pt`) +
  `feature_schema.json` (SHA-256) + `metadata.json` + completed model card.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader

from dl.src.data.sequences import (
    SequenceScaler,
    VitalsSequenceDataset,
    build_patient_sequence_arrays,
    compute_channel_schema_sha256,
    sequence_channel_names,
)
from dl.src.models.lstm_net import VitalsLSTM

logger = logging.getLogger("mediwatch.dl.train_lstm")


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray, metric: str = "f2") -> float:
    beta = 2.0 if metric.lower() == "f2" else 1.0
    best_t, best_s = 0.5, -1.0
    for t in np.linspace(0.05, 0.90, 171):
        score = float(fbeta_score(y_true, (y_prob >= t).astype(int), beta=beta, zero_division=0))
        if score > best_s:
            best_s, best_t = score, float(t)
    return round(best_t, 4)


def _eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_t = y_true.astype(int)
    y_p = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
    both = len(np.unique(y_t)) > 1
    return {
        "auroc": round(float(roc_auc_score(y_t, y_prob)), 4) if both else None,
        "auprc": round(float(average_precision_score(y_t, y_prob)), 4) if both else None,
        "brier": round(float(brier_score_loss(y_t, y_prob)), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 4),
        "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4),
        "specificity": round(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0, 4),
        "f2": round(float(fbeta_score(y_t, y_p, beta=2.0, zero_division=0)), 4),
        "prevalence": round(float(y_t.mean()), 4),
        "n_samples": int(len(y_t)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb.to(device))
            probs.append(torch.sigmoid(logits).cpu().numpy())
            labels.append(yb.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def _measure_cpu_latency_ms(model: nn.Module, seq_len: int, input_size: int) -> dict[str, float]:
    model_cpu = model.to("cpu").eval()
    sample = torch.zeros((1, seq_len, input_size), dtype=torch.float32)
    times = []
    with torch.no_grad():
        for _ in range(30):
            t0 = time.perf_counter()
            model_cpu(sample)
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
    seq_len: int,
    min_window_steps: int,
    channels: list[str],
    schema_sha: str,
    lstm_metrics: dict[str, Any],
    xgb_metrics: dict[str, Any] | None,
    latency_ms: dict[str, float],
    best_epoch: int,
    artifact_dir: str,
    trained_at: str,
    config_path: str,
) -> str:
    xgb_row = (
        f"| XGBoost baseline | {xgb_metrics.get('auroc')} | {xgb_metrics.get('auprc')} | "
        f"{xgb_metrics.get('brier')} | {xgb_metrics.get('f2')} |"
        if xgb_metrics
        else "| XGBoost baseline | — (not trained yet) | — | — | — |"
    )
    honest_note = (
        "On relatively small/irregular tabularized ICU cohorts (~4,000 stays), well-tuned gradient-boosted "
        "trees (XGBoost) frequently match or outperform shallow LSTMs. Compare both rows above directly "
        "without assuming deep learning is automatically better."
    )
    cm = lstm_metrics["confusion_matrix"]
    return f"""# Model Card – {model_name} ({version})

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Model Details
- **Model Name:** `{model_name}`
- **Version:** `{version}`
- **Task:** Temporal deterioration / mortality-risk proxy over rolling vital sequences
- **Framework:** `torch=={torch.__version__}` (CPU inference compatible)
- **Artifact Path:** `{artifact_dir}`
- **Schema Hash (`feature_schema.json` SHA-256):** `{schema_sha}`
- **Best Validation Epoch:** `{best_epoch}`
- **Trained On (UTC):** `{trained_at}`
- **Config File:** `{config_path}`

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Educational demonstration of sequence windowing, causal masking, and PyTorch model serving.
- **Out-of-Scope / Prohibited Use:** Any clinical decision-making, diagnosis, or real patient monitoring.

## 3. Data & Sequence Design
- **Dataset:** {dataset_name} (canonical patient-level split reused from `ml/data/interim/splits.json`)
- **Sequence Length:** `{seq_len}` steps (`min_window_steps={min_window_steps}` required at serving time)
- **Channels ({len(channels)}):** `{", ".join(channels)}`
- **Scaling:** Per-vital mean/std fitted strictly on **observed (`mask=1`)** cells in the Train split.

## 4. Held-Out Test Comparison vs. XGBoost Baseline
| Model | AUROC | AUPRC | Brier (lower=better) | F2 @ Val Threshold |
|---|---|---|---|---|
{xgb_row}
| **PyTorch LSTM ({version})** | **{lstm_metrics['auroc']}** | **{lstm_metrics['auprc']}** | **{lstm_metrics['brier']}** | **{lstm_metrics['f2']}** |

- **LSTM Confusion Matrix (Test @ `{lstm_metrics['threshold']}`):** TP=`{cm['tp']}`, FP=`{cm['fp']}`, TN=`{cm['tn']}`, FN=`{cm['fn']}`
- **CPU Inference Latency (single patient):** median `{latency_ms['median_ms']} ms`, p95 `{latency_ms['p95_ms']} ms`
- **Honest Performance Note:** {honest_note}

## 5. Known Limitations
- **Warm-Up Requirement:** Patients with fewer than `{min_window_steps}` readings receive explicit `422 insufficient_window` rather than padded guesses.
- **Simulated-Stream Cadence Mismatch:** Trained on hourly resampled Challenge 2012 ICU stays, NOT 2-second simulator ticks.
- **Fail-Safe Behavior:** Backend returns HTTP `503 model_not_available` if this artifact is missing or fails SHA-256 verification.
"""


def train_lstm_from_frames(
    hourly_df: pd.DataFrame,
    splits: dict[str, list[int]],
    label_map: dict[int, int],
    *,
    config: dict[str, Any],
    config_path: str,
    xgb_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train LSTM on canonical patient splits, compare vs XGBoost, and export artifact."""
    seed = int(config["random_seed"])
    set_deterministic_seed(seed)

    model_name = str(config["model_name"])
    version = str(config["model_version"])
    seq_cfg = config["sequence"]
    seq_len = int(seq_cfg["seq_len"])
    min_window_steps = int(seq_cfg["min_window_steps"])
    vitals = list(seq_cfg["vitals"])
    channels = sequence_channel_names(vitals)
    schema_sha = compute_channel_schema_sha256(channels)

    x_tr_v, x_tr_m, y_tr, _ = build_patient_sequence_arrays(
        hourly_df, splits["train"], vitals, seq_len=seq_len, label_map=label_map
    )
    x_va_v, x_va_m, y_va, _ = build_patient_sequence_arrays(
        hourly_df, splits["val"], vitals, seq_len=seq_len, label_map=label_map
    )
    x_te_v, x_te_m, y_te, _ = build_patient_sequence_arrays(
        hourly_df, splits["test"], vitals, seq_len=seq_len, label_map=label_map
    )
    assert y_tr is not None and y_va is not None and y_te is not None

    scaler = SequenceScaler(vitals).fit(x_tr_v, x_tr_m)
    x_tr = scaler.transform(x_tr_v, x_tr_m)
    x_va = scaler.transform(x_va_v, x_va_m)
    x_te = scaler.transform(x_te_v, x_te_m)

    train_cfg = config["training"]
    batch_size = int(train_cfg["batch_size"])
    tr_loader = DataLoader(VitalsSequenceDataset(x_tr, y_tr), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(VitalsSequenceDataset(x_va, y_va), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(VitalsSequenceDataset(x_te, y_te), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_cfg = config["model"]
    model = VitalsLSTM(
        input_size=len(channels),
        hidden_size=int(m_cfg["hidden_size"]),
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
    ).to(device)

    n_pos = float(max(1.0, y_tr.sum()))
    n_neg = float(max(1.0, len(y_tr) - y_tr.sum()))
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    max_epochs = int(train_cfg["max_epochs"])
    patience = int(train_cfg["early_stopping_patience"])
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))

    best_score = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            logits = model(xb.to(device))
            loss = criterion(logits, yb.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)

        avg_loss = total_loss / max(1, len(tr_loader.dataset))
        va_y, va_prob = _predict_probs(model, va_loader, device)
        val_metric = (
            float(average_precision_score(va_y, va_prob)) if len(np.unique(va_y)) > 1 else -avg_loss
        )
        history.append(
            {"epoch": epoch, "train_loss": round(avg_loss, 4), "val_auprc": round(val_metric, 4)}
        )

        if val_metric > best_score:
            best_score = val_metric
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
                break

    model.load_state_dict(best_state)
    va_y, va_prob = _predict_probs(model, va_loader, device)
    threshold = _find_best_threshold(
        va_y, va_prob, metric=str(train_cfg.get("threshold_metric", "f2"))
    )

    te_y, te_prob = _predict_probs(model, te_loader, device)
    test_metrics = _eval_metrics(te_y, te_prob, threshold)
    latency_ms = _measure_cpu_latency_ms(model, seq_len=seq_len, input_size=len(channels))

    out_dir = Path(config["paths"]["artifacts_dir"]) / model_name / version
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.to("cpu").state_dict(), out_dir / "model.pt")
    (out_dir / "preprocessor.json").write_text(
        json.dumps(scaler.to_dict(), indent=2), encoding="utf-8"
    )

    schema = {
        "dataset": config["dataset_name"],
        "seq_len": seq_len,
        "min_window_steps": min_window_steps,
        "n_features": len(channels),
        "feature_names": channels,
        "vitals": vitals,
        "sha256": schema_sha,
    }
    (out_dir / "feature_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")

    trained_at = datetime.now(UTC).isoformat()
    metadata = {
        "model_name": model_name,
        "version": version,
        "framework": "pytorch",
        "task": "temporal_deterioration_risk",
        "training_dataset": config["dataset_name"],
        "feature_schema_sha256": schema_sha,
        "trained_at": trained_at,
        "seed": seed,
        "seq_len": seq_len,
        "min_window_steps": min_window_steps,
        "architecture": {
            "input_size": len(channels),
            "hidden_size": int(m_cfg["hidden_size"]),
            "num_layers": int(m_cfg["num_layers"]),
            "dropout": float(m_cfg["dropout"]),
        },
        "best_epoch": best_epoch,
        "alert_threshold": threshold,
        "metrics": test_metrics,
        "xgboost_comparison": xgb_metrics,
        "cpu_latency": latency_ms,
        "training_history": history,
        "is_active": True,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    cards_dir = Path(config["paths"]["model_cards_dir"])
    cards_dir.mkdir(parents=True, exist_ok=True)
    card_path = cards_dir / f"{model_name}_{version}.md"
    card_path.write_text(
        _render_model_card(
            model_name=model_name,
            version=version,
            dataset_name=str(config["dataset_name"]),
            seq_len=seq_len,
            min_window_steps=min_window_steps,
            channels=channels,
            schema_sha=schema_sha,
            lstm_metrics=test_metrics,
            xgb_metrics=xgb_metrics,
            latency_ms=latency_ms,
            best_epoch=best_epoch,
            artifact_dir=str(out_dir),
            trained_at=trained_at,
            config_path=config_path,
        ),
        encoding="utf-8",
    )
    logger.info("Saved LSTM artifact bundle to %s", out_dir)
    return metadata


def _load_hourly_table(base_path: Path) -> pd.DataFrame:
    if base_path.with_suffix(".parquet").exists():
        return pd.read_parquet(base_path.with_suffix(".parquet"))
    if base_path.with_suffix(".csv").exists():
        return pd.read_csv(base_path.with_suffix(".csv"))
    raise FileNotFoundError(
        f"Missing hourly sequence table at {base_path}.{{parquet,csv}}. Run Phase 4 pipeline first."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch LSTM temporal model.")
    parser.add_argument("--config", default="dl/configs/lstm_temporal.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    hourly_df = _load_hourly_table(Path(config["paths"]["hourly_interim_path"]))
    splits_path = Path(config["paths"]["splits_path"])
    if not splits_path.exists():
        raise FileNotFoundError(f"Missing canonical splits at {splits_path}. Run Phase 4 first.")
    splits = json.loads(splits_path.read_text(encoding="utf-8"))["splits"]

    outcomes_path = Path("ml/data/raw/challenge2012/Outcomes-a.txt")
    if not outcomes_path.exists():
        raise FileNotFoundError(f"Missing Outcomes-a.txt at {outcomes_path}.")
    outcomes = pd.read_csv(outcomes_path)
    label_map = dict(
        zip(
            outcomes["RecordID"].astype(int), outcomes["In-hospital_death"].astype(int), strict=True
        )
    )

    xgb_meta_path = Path(config["paths"]["xgb_metadata_path"])
    xgb_metrics = None
    if xgb_meta_path.exists():
        xgb_metrics = json.loads(xgb_meta_path.read_text(encoding="utf-8")).get("metrics")

    result = train_lstm_from_frames(
        hourly_df,
        splits,
        label_map,
        config=config,
        config_path=args.config,
        xgb_metrics=xgb_metrics,
    )
    print(json.dumps({"lstm_test_metrics": result["metrics"]}, indent=2))


if __name__ == "__main__":
    main()

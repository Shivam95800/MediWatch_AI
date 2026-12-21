"""Imbalanced binary classification metrics, calibration curves, and SHAP summaries."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger("mediwatch.ml.eval")


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    metric: str = "f2",
    grid_min: float = 0.05,
    grid_max: float = 0.90,
    grid_steps: int = 171,
) -> float:
    """Tune binary alert threshold strictly on the VALIDATION set."""
    beta = 2.0 if metric.lower() == "f2" else 1.0
    best_thresh = 0.5
    best_score = -1.0

    for threshold in np.linspace(grid_min, grid_max, grid_steps):
        preds = (y_prob >= threshold).astype(int)
        score = float(fbeta_score(y_true, preds, beta=beta, zero_division=0))
        if score > best_score:
            best_score = score
            best_thresh = float(threshold)
    return round(best_thresh, 4)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Compute discrimination, calibration, and thresholded confusion metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    both_classes = len(np.unique(y_true_arr)) > 1

    return {
        "auroc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4) if both_classes else None,
        "auprc": (
            round(float(average_precision_score(y_true_arr, y_prob_arr)), 4)
            if both_classes
            else None
        ),
        "brier": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1": round(float(fbeta_score(y_true_arr, y_pred, beta=1.0, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_true_arr, y_pred, beta=2.0, zero_division=0)), 4),
        "prevalence": round(float(y_true_arr.mean()), 4),
        "n_samples": int(len(y_true_arr)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def save_evaluation_plots(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    output_dir: Path,
    model_label: str,
) -> dict[str, str]:
    """Save ROC, PR, and calibration reliability plots headless (Agg backend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, str] = {}

    if len(np.unique(y_true)) < 2:
        logger.warning("Skipping ROC/PR plots: only one class present in evaluation split.")
        return saved

    # ROC + PR side-by-side
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].plot(fpr, tpr, label=f"{model_label}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve")
    axes[0].legend()
    axes[1].plot(rec, prec, label=f"{model_label}")
    axes[1].axhline(float(np.mean(y_true)), linestyle="--", color="gray", label="Prevalence")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall Curve")
    axes[1].legend()
    fig.tight_layout()
    roc_pr_path = output_dir / "roc_pr_curves.png"
    fig.savefig(roc_pr_path, dpi=140)
    plt.close(fig)
    saved["roc_pr_curves"] = str(roc_pr_path)

    # Calibration curve
    n_bins = min(10, max(2, len(y_true) // 40))
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    ax.plot(prob_pred, prob_true, "o-", label=model_label)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed fraction", title="Calibration")
    ax.legend()
    fig.tight_layout()
    cal_path = output_dir / "calibration_curve.png"
    fig.savefig(cal_path, dpi=140)
    plt.close(fig)
    saved["calibration_curve"] = str(cal_path)

    return saved


def compute_shap_summary(
    model: Any,
    x_eval: np.ndarray,
    feature_names: list[str],
    *,
    output_dir: Path,
    max_samples: int = 300,
) -> list[dict[str, float]] | None:
    """Generate SHAP global importance plot and top-15 feature ranking for tree models."""
    try:
        import shap
    except ImportError:
        logger.warning("`shap` package not installed; skipping SHAP summary plot.")
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    sample = x_eval[:max_samples]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs = np.abs(shap_values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top_features = [
        {"feature": feature_names[idx], "mean_abs_shap": round(float(mean_abs[idx]), 5)}
        for idx in order[:15]
    ]

    fig = plt.figure(figsize=(7.5, 5.0))
    shap.summary_plot(shap_values, sample, feature_names=feature_names, show=False, max_display=15)
    fig.tight_layout()
    plot_path = output_dir / "shap_summary.png"
    fig.savefig(plot_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return top_features

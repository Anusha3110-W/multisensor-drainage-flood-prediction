"""Model evaluation metrics, flood lead-time analysis, and visualization plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

# Use non-interactive backend so plotting never fails in headless terminals or tests
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate_classification(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    labels: Sequence[object],
) -> Dict[str, object]:
    """Compute standard classification metrics, confusion matrix, and false-alarm rates."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    labels_list = list(labels)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_list)

    metrics: Dict[str, object] = {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "precision_macro": round(
            float(precision_score(y_true_arr, y_pred_arr, labels=labels_list, average="macro", zero_division=0)),
            4,
        ),
        "recall_macro": round(
            float(recall_score(y_true_arr, y_pred_arr, labels=labels_list, average="macro", zero_division=0)),
            4,
        ),
        "f1_macro": round(
            float(f1_score(y_true_arr, y_pred_arr, labels=labels_list, average="macro", zero_division=0)),
            4,
        ),
        "f1_weighted": round(
            float(f1_score(y_true_arr, y_pred_arr, labels=labels_list, average="weighted", zero_division=0)),
            4,
        ),
        "labels": [str(lbl) for lbl in labels_list],
        "confusion_matrix": cm.tolist(),
    }

    # False-alarm rate calculation
    if set(labels_list) == {0, 1} and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        metrics["false_alarm_rate"] = round(far, 4)
        metrics["true_positives"] = int(tp)
        metrics["false_positives"] = int(fp)
        metrics["true_negatives"] = int(tn)
        metrics["false_negatives"] = int(fn)
    else:
        # Multiclass: false alarm when NORMAL is predicted as an active event
        if "NORMAL" in labels_list:
            normal_mask = y_true_arr == "NORMAL"
            if np.any(normal_mask):
                normal_far = float(np.mean(y_pred_arr[normal_mask] != "NORMAL"))
                metrics["normal_false_alarm_rate"] = round(normal_far, 4)
        if "BLOCKAGE_INDUCED" in labels_list:
            non_blockage_mask = y_true_arr != "BLOCKAGE_INDUCED"
            if np.any(non_blockage_mask):
                blockage_far = float(np.mean(y_pred_arr[non_blockage_mask] == "BLOCKAGE_INDUCED"))
                metrics["blockage_false_alarm_rate"] = round(blockage_far, 4)

    return metrics


def evaluate_regression(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, float]:
    """Compute MAE, RMSE, and R2 for regression models."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true_arr, y_pred_arr))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr)))
    r2 = float(r2_score(y_true_arr, y_pred_arr)) if len(y_true_arr) >= 2 else 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def compute_flood_prediction_lead_time(
    df: pd.DataFrame,
    flood_probabilities: Sequence[float],
    critical_water_level_cm: float,
    prob_threshold: float = 0.5,
) -> Dict[str, object]:
    """Measure how early the flood classifier warns before water reaches critical level.

    Evaluates each `experiment_id` independently in chronological order.
    """
    work = df[["experiment_id", "timestamp", "upstream_water_level"]].copy()
    work["flood_prob"] = np.asarray(flood_probabilities, dtype=float)
    work["_ts"] = pd.to_datetime(work["timestamp"], format="mixed", utc=True)
    work = work.sort_values(["experiment_id", "_ts"]).reset_index(drop=True)

    lead_times: List[float] = []
    runs_reaching_critical = 0
    runs_detected_early = 0
    per_run: List[Dict[str, object]] = []

    for exp_id, grp in work.groupby("experiment_id", sort=False):
        crit_rows = grp[grp["upstream_water_level"] >= critical_water_level_cm]
        if crit_rows.empty:
            continue

        runs_reaching_critical += 1
        t_crit = crit_rows["_ts"].iloc[0]

        pre_crit_alerts = grp[(grp["_ts"] <= t_crit) & (grp["flood_prob"] >= prob_threshold)]
        if not pre_crit_alerts.empty:
            t_alert = pre_crit_alerts["_ts"].iloc[0]
            lead_min = round((t_crit - t_alert).total_seconds() / 60.0, 2)
            lead_times.append(lead_min)
            if lead_min > 0:
                runs_detected_early += 1
            per_run.append(
                {
                    "experiment_id": str(exp_id),
                    "detected_before_critical": True,
                    "lead_time_minutes": lead_min,
                }
            )
        else:
            per_run.append(
                {
                    "experiment_id": str(exp_id),
                    "detected_before_critical": False,
                    "lead_time_minutes": 0.0,
                }
            )

    return {
        "runs_reaching_critical": runs_reaching_critical,
        "runs_detected_early": runs_detected_early,
        "mean_lead_time_minutes": round(float(np.mean(lead_times)), 2) if lead_times else None,
        "min_lead_time_minutes": round(float(np.min(lead_times)), 2) if lead_times else None,
        "max_lead_time_minutes": round(float(np.max(lead_times)), 2) if lead_times else None,
        "per_run_details": per_run,
    }


def plot_confusion_matrix(
    cm: List[List[int]],
    labels: Sequence[object],
    title: str,
    output_path: Path,
) -> Path:
    """Save a labeled confusion matrix heatmap as a PNG image."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    str_labels = [str(lbl) for lbl in labels]
    ax.set(
        xticks=np.arange(len(str_labels)),
        yticks=np.arange(len(str_labels)),
        xticklabels=str_labels,
        yticklabels=str_labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_regression_scatter(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
) -> Path:
    """Save a predicted-vs-actual scatter plot with ideal y=x reference line."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_t, y_p, alpha=0.35, edgecolors="none", s=18)
    low = float(min(np.min(y_t), np.min(y_p)))
    high = float(max(np.max(y_t), np.max(y_p)))
    ax.plot([low, high], [low, high], "r--", linewidth=1.5, label="Ideal Fit")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_feature_importances(
    feature_names: Sequence[str],
    importances: Sequence[float],
    title: str,
    output_path: Path,
    top_n: int = 12,
) -> Path:
    """Save a horizontal bar chart of the top-N most important model features."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = np.asarray(feature_names)
    imps = np.asarray(importances, dtype=float)
    order = np.argsort(imps)[-top_n:]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(names[order], imps[order], color="#2563eb")
    ax.set_title(title)
    ax.set_xlabel("Feature Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path

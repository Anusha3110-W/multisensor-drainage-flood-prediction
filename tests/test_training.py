"""Stage 3 tests: grouped splitting, evaluation metrics, and full training pipeline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import joblib
import pandas as pd
import pytest

from backend.config import load_settings
from backend.preprocessing import MODEL_FEATURE_COLUMNS
from dataset.generate_synthetic import generate_synthetic_dataset
from dataset.schema import DRAINAGE_CLASSES
from training.evaluate import (
    compute_flood_prediction_lead_time,
    evaluate_classification,
    evaluate_regression,
)
from training.run_all_training import run_training_pipeline
from training.split_utils import assert_no_experiment_leakage, grouped_train_val_test_split


def test_grouped_split_prevents_experiment_leakage(tmp_path: Path) -> None:
    """No experiment_id may ever appear in more than one split."""
    csv_path = tmp_path / "sim.csv"
    df, _, _ = generate_synthetic_dataset(
        output_csv_path=csv_path,
        steps_per_run=25,
        normal_runs=3,
        rainfall_runs=3,
        blockage_runs_per_level=2,
        seed=11,
    )
    splits = grouped_train_val_test_split(df, random_state=11)
    assert_no_experiment_leakage(splits.train, splits.val, splits.test)

    ids = splits.split_experiment_ids
    assert len(ids["train"]) > 0
    assert len(ids["val"]) > 0
    assert len(ids["test"]) > 0


def test_evaluation_helpers_and_lead_time() -> None:
    """Classification, regression, false-alarm rate, and lead-time calculations must be exact."""
    cls_metrics = evaluate_classification(
        y_true=[0, 0, 1, 1],
        y_pred=[0, 1, 1, 1],
        labels=[0, 1],
    )
    assert cls_metrics["accuracy"] == pytest.approx(0.75)
    assert cls_metrics["false_alarm_rate"] == pytest.approx(0.5)

    reg_metrics = evaluate_regression(y_true=[10.0, 20.0], y_pred=[12.0, 18.0])
    assert reg_metrics["mae"] == pytest.approx(2.0)
    assert reg_metrics["rmse"] == pytest.approx(2.0)

    df_lt = pd.DataFrame(
        [
            {"experiment_id": "R1", "timestamp": "2026-01-01T00:00:00Z", "upstream_water_level": 50.0},
            {"experiment_id": "R1", "timestamp": "2026-01-01T00:05:00Z", "upstream_water_level": 65.0},
            {"experiment_id": "R1", "timestamp": "2026-01-01T00:10:00Z", "upstream_water_level": 82.0},
        ]
    )
    lt = compute_flood_prediction_lead_time(
        df=df_lt,
        flood_probabilities=[0.2, 0.75, 0.95],
        critical_water_level_cm=80.0,
        prob_threshold=0.5,
    )
    assert lt["runs_reaching_critical"] == 1
    assert lt["runs_detected_early"] == 1
    assert lt["mean_lead_time_minutes"] == pytest.approx(5.0)


def test_full_training_pipeline_saves_demonstration_artifacts(tmp_path: Path) -> None:
    """Training pipeline must save Joblib models, metadata, plots, and DEMONSTRATION_ONLY tag."""
    csv_path = tmp_path / "sim_train.csv"
    models_dir = tmp_path / "models"
    base_cfg = load_settings()
    cfg = replace(base_cfg, synthetic_dataset_path=csv_path, models_dir=models_dir)

    generate_synthetic_dataset(
        output_csv_path=csv_path,
        cfg=cfg,
        steps_per_run=40,
        normal_runs=3,
        rainfall_runs=3,
        blockage_runs_per_level=2,
        seed=21,
    )

    report = run_training_pipeline(source="synthetic", csv_path=csv_path, cfg=cfg, random_state=21)
    assert report["provenance"]["provenance_label"] == "DEMONSTRATION_ONLY"

    for fname in [
        "condition_classifier.joblib",
        "blockage_regressor.joblib",
        "flood_classifier.joblib",
        "anomaly_detector.joblib",
        "model_metadata.json",
        "evaluation_report.json",
        "evaluation_report.md",
    ]:
        assert (models_dir / fname).is_file(), f"Missing trained artifact: {fname}"

    meta = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["is_demonstration_only"] is True
    assert meta["provenance_label"] == "DEMONSTRATION_ONLY"
    assert meta["feature_names"] == MODEL_FEATURE_COLUMNS
    assert meta["class_names"] == list(DRAINAGE_CLASSES)

    cond_bundle = joblib.load(models_dir / "condition_classifier.joblib")
    assert cond_bundle["feature_names"] == MODEL_FEATURE_COLUMNS

    anom_bundle = joblib.load(models_dir / "anomaly_detector.joblib")
    assert anom_bundle["trained_on_normal_samples"] > 0

    assert (models_dir / "plots" / "condition_confusion_matrix.png").is_file()
    assert (models_dir / "plots" / "flood_confusion_matrix.png").is_file()
    assert (models_dir / "plots" / "blockage_actual_vs_predicted.png").is_file()

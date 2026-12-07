"""Unified training pipeline orchestrator for all drainage ML models.

Loads either synthetic OR experimental data (never mixing them), performs
grouped train/val/test splitting by `experiment_id`, trains each model
independently, saves Joblib artifacts + metadata, and writes evaluation reports.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from backend.config import Settings, settings
from backend.preprocessing import MODEL_FEATURE_COLUMNS
from dataset.schema import DRAINAGE_CLASSES
from training.split_utils import prepare_training_splits
from training.train_anomaly_detector import train_anomaly_detector
from training.train_blockage_regressor import train_blockage_regressor
from training.train_condition_classifier import train_condition_classifier
from training.train_flood_classifier import train_flood_classifier
from training.train_time_to_critical import train_time_to_critical_regressor

PIPELINE_VERSION = "1.0.0"


def _build_markdown_report(report: Dict[str, object]) -> str:
    """Render a beginner-friendly Markdown evaluation summary."""
    prov = report["provenance"]
    banner = (
        "> **WARNING — DEMONSTRATION ONLY:** Trained on SYNTHETIC / SIMULATED data "
        "for initial software verification. NOT validated on real physical hardware."
        if prov["is_simulated"]
        else "> **EXPERIMENTAL DATASET:** Trained on recorded experimental sensor data."
    )

    lines = [
        "# Model Training & Evaluation Report",
        "",
        banner,
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Model Version:** `{report['model_version']}`",
        f"- **Data Source:** `{prov['source']}` (`{prov['provenance_label']}`)",
        f"- **Split Counts (Experiments):** Train={report['splits']['train_experiments']}, "
        f"Val={report['splits']['val_experiments']}, Test={report['splits']['test_experiments']}",
        f"- **Split Counts (Rows):** Train={report['splits']['train_rows']}, "
        f"Val={report['splits']['val_rows']}, Test={report['splits']['test_rows']}",
        "",
        "## Test Set Summary",
        "",
    ]

    cond = report["models"]["condition_classifier"]["test_metrics"]
    lines.extend(
        [
            "### 1. Drainage Condition Classifier (`RandomForestClassifier`)",
            f"- Accuracy: `{cond['accuracy']}`",
            f"- Precision (macro): `{cond['precision_macro']}`",
            f"- Recall (macro): `{cond['recall_macro']}`",
            f"- F1 (macro): `{cond['f1_macro']}`",
            f"- Normal False-Alarm Rate: `{cond.get('normal_false_alarm_rate')}`",
            f"- Blockage False-Alarm Rate: `{cond.get('blockage_false_alarm_rate')}`",
            "",
        ]
    )

    block = report["models"]["blockage_regressor"]["test_metrics"]
    lines.extend(
        [
            "### 2. Blockage Severity Regressor (`RandomForestRegressor`)",
            f"- MAE: `{block['mae']}` %",
            f"- RMSE: `{block['rmse']}` %",
            f"- R2: `{block['r2']}`",
            "",
        ]
    )

    flood = report["models"]["flood_classifier"]
    fm = flood["test_metrics"]
    lt = flood["lead_time_metrics"]
    lines.extend(
        [
            "### 3. Short-Term Flood Probability Classifier (`RandomForestClassifier`)",
            f"- Accuracy: `{fm['accuracy']}`",
            f"- Precision (macro): `{fm['precision_macro']}`",
            f"- Recall (macro): `{fm['recall_macro']}`",
            f"- F1 (macro): `{fm['f1_macro']}`",
            f"- False-Alarm Rate: `{fm.get('false_alarm_rate')}`",
            f"- Mean Flood Lead Time: `{lt['mean_lead_time_minutes']}` min "
            f"(detected early in {lt['runs_detected_early']}/{lt['runs_reaching_critical']} critical runs)",
            "",
        ]
    )

    anom = report["models"]["anomaly_detector"]["test_metrics"]
    lines.extend(
        [
            "### 4. Anomaly Detector (`IsolationForest`, trained strictly on NORMAL rows)",
            f"- Normal False-Alarm Rate: `{anom['normal_false_alarm_rate']}`",
            f"- Non-Normal Anomaly Rate: `{anom['non_normal_anomaly_rate']}`",
            "- *Note: Anomaly flags indicate deviation from normal baseline, not necessarily blockage.*",
            "",
        ]
    )

    ttc = report["models"]["time_to_critical_regressor"]
    lines.append("### 5. Time-to-Critical Regressor (Optional)")
    if ttc.get("status") == "TRAINED":
        tm = ttc["test_metrics"]
        lines.extend(
            [
                f"- MAE: `{tm['mae']}` min",
                f"- RMSE: `{tm['rmse']}` min",
                f"- R2: `{tm['r2']}`",
            ]
        )
    else:
        lines.append(f"- Status: `{ttc.get('status')}` — {ttc.get('reason')}")

    return "\n".join(lines) + "\n"


def run_training_pipeline(
    source: str | None = None,
    csv_path: Path | None = None,
    cfg: Settings = settings,
    random_state: int = 42,
) -> Dict[str, object]:
    """Run all model training scripts and save metadata + evaluation reports."""
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    splits, provenance, prep_report = prepare_training_splits(
        source=source,
        csv_path=csv_path,
        cfg=cfg,
        random_state=random_state,
    )

    cond_res = train_condition_classifier(splits, provenance, cfg=cfg, random_state=random_state)
    block_res = train_blockage_regressor(splits, provenance, cfg=cfg, random_state=random_state)
    flood_res = train_flood_classifier(splits, provenance, cfg=cfg, random_state=random_state)
    anom_res = train_anomaly_detector(splits, provenance, cfg=cfg, random_state=random_state)
    ttc_res = train_time_to_critical_regressor(splits, provenance, cfg=cfg, random_state=random_state)

    exp_ids = splits.split_experiment_ids
    generated_at = datetime.now(timezone.utc).isoformat()

    report: Dict[str, object] = {
        "generated_at_utc": generated_at,
        "model_version": PIPELINE_VERSION,
        "provenance": provenance,
        "preprocessing_report": prep_report.to_dict(),
        "config": {
            "critical_water_level_cm": cfg.critical_water_level_cm,
            "warning_water_level_cm": cfg.warning_water_level_cm,
            "flood_horizon_minutes": cfg.flood_horizon_minutes,
            "rolling_window_steps": cfg.rolling_window_steps,
            "sampling_interval_seconds": cfg.sampling_interval_seconds,
            "blockage_levels": list(cfg.blockage_levels),
        },
        "splits": {
            "train_rows": int(len(splits.train)),
            "val_rows": int(len(splits.val)),
            "test_rows": int(len(splits.test)),
            "train_experiments": len(exp_ids["train"]),
            "val_experiments": len(exp_ids["val"]),
            "test_experiments": len(exp_ids["test"]),
            "train_experiment_ids": sorted(exp_ids["train"]),
            "val_experiment_ids": sorted(exp_ids["val"]),
            "test_experiment_ids": sorted(exp_ids["test"]),
        },
        "models": {
            "condition_classifier": cond_res,
            "blockage_regressor": block_res,
            "flood_classifier": flood_res,
            "anomaly_detector": anom_res,
            "time_to_critical_regressor": ttc_res,
        },
    }

    metadata = {
        "model_version": PIPELINE_VERSION,
        "trained_at_utc": generated_at,
        "data_source": provenance["source"],
        "provenance_label": provenance["provenance_label"],
        "is_demonstration_only": bool(provenance["is_simulated"]),
        "feature_names": list(MODEL_FEATURE_COLUMNS),
        "class_names": list(DRAINAGE_CLASSES),
        "config": report["config"],
        "artifacts": {
            "condition_classifier": "condition_classifier.joblib",
            "blockage_regressor": "blockage_regressor.joblib",
            "flood_classifier": "flood_classifier.joblib",
            "anomaly_detector": "anomaly_detector.joblib",
            "time_to_critical_regressor": (
                "time_to_critical_regressor.joblib"
                if ttc_res.get("status") == "TRAINED"
                else None
            ),
        },
    }

    (cfg.models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    (cfg.models_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (cfg.models_dir / "evaluation_report.md").write_text(
        _build_markdown_report(report), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate all ML models using grouped experiment splitting."
    )
    parser.add_argument(
        "--source",
        choices=["synthetic", "experimental"],
        default=None,
        help="Dataset source (defaults to DATA_SOURCE_MODE in .env).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional explicit CSV dataset path.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Optional directory to store Joblib models and reports.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    effective_cfg = (
        replace(settings, models_dir=args.models_dir)
        if args.models_dir is not None
        else settings
    )
    report = run_training_pipeline(
        source=args.source,
        csv_path=args.csv,
        cfg=effective_cfg,
        random_state=args.seed,
    )
    prov = report["provenance"]
    print(f"[{prov['provenance_label']}] Training pipeline finished.")
    print(f"Metadata: {effective_cfg.models_dir / 'model_metadata.json'}")
    print(f"Evaluation Report: {effective_cfg.models_dir / 'evaluation_report.md'}")


if __name__ == "__main__":
    main()

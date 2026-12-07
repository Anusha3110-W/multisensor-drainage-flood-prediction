"""Model D: Anomaly Detector (IsolationForest).

Trained STRICTLY on verified `NORMAL` drainage observations from the training
split. Flags unusual hydraulic behavior as `ANOMALY` vs `NORMAL`.

IMPORTANT: An anomaly is NOT automatically equated with a blockage—it may also
arise from sensor faults, debris transients, or extreme storm conditions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.config import Settings, settings
from backend.preprocessing import MODEL_FEATURE_COLUMNS
from training.split_utils import (
    DatasetSplits,
    prepare_training_splits,
    save_model_bundle,
)

MODEL_VERSION = "1.0.0"
ARTIFACT_FILENAME = "anomaly_detector.joblib"


def _evaluate_anomaly_split(pipeline: Pipeline, df_split) -> Dict[str, object]:
    """Compute normal false-alarm rate and non-normal anomaly detection rate."""
    X = df_split[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    raw_preds = pipeline.predict(X)  # 1 = NORMAL, -1 = ANOMALY
    is_anomaly = raw_preds == -1

    conditions = df_split["drainage_condition"].astype(str).to_numpy()
    normal_mask = conditions == "NORMAL"
    non_normal_mask = ~normal_mask

    normal_far = float(np.mean(is_anomaly[normal_mask])) if np.any(normal_mask) else None
    non_normal_flag_rate = (
        float(np.mean(is_anomaly[non_normal_mask])) if np.any(non_normal_mask) else None
    )

    return {
        "total_samples": int(len(df_split)),
        "total_flagged_anomalies": int(np.sum(is_anomaly)),
        "normal_false_alarm_rate": round(normal_far, 4) if normal_far is not None else None,
        "non_normal_anomaly_rate": (
            round(non_normal_flag_rate, 4) if non_normal_flag_rate is not None else None
        ),
    }


def train_anomaly_detector(
    splits: DatasetSplits,
    provenance: Dict[str, object],
    cfg: Settings = settings,
    random_state: int = 42,
    contamination: float = 0.02,
) -> Dict[str, object]:
    """Train IsolationForest strictly on verified NORMAL training observations."""
    normal_train = splits.train[splits.train["drainage_condition"] == "NORMAL"]
    if normal_train.empty:
        raise ValueError(
            "Cannot train IsolationForest anomaly detector: no NORMAL observations in training split."
        )

    X_normal_train = normal_train[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=150,
                    contamination=contamination,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_normal_train)

    val_metrics = _evaluate_anomaly_split(pipeline, splits.val)
    test_metrics = _evaluate_anomaly_split(pipeline, splits.test)

    bundle = {
        "model": pipeline,
        "model_name": "anomaly_detector",
        "algorithm": "IsolationForest",
        "model_version": MODEL_VERSION,
        "feature_names": list(MODEL_FEATURE_COLUMNS),
        "class_names": ["NORMAL", "ANOMALY"],
        "trained_on_normal_samples": int(len(normal_train)),
        "note": "An ANOMALY flag indicates deviation from normal baseline, not necessarily a blockage.",
        "provenance_label": provenance["provenance_label"],
        "is_demonstration_only": bool(provenance["is_simulated"]),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    artifact_path = save_model_bundle(bundle, cfg.models_dir / ARTIFACT_FILENAME)

    return {
        "model_name": "anomaly_detector",
        "algorithm": "IsolationForest",
        "artifact_path": str(artifact_path),
        "trained_on_normal_samples": int(len(normal_train)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    splits, provenance, _ = prepare_training_splits()
    result = train_anomaly_detector(splits, provenance)
    print(f"[{provenance['provenance_label']}] Saved Anomaly Detector -> {result['artifact_path']}")
    print("Test Metrics:", result["test_metrics"])


if __name__ == "__main__":
    main()

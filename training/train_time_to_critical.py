"""Model E (Optional): Time-to-Critical Regressor (RandomForestRegressor).

During initial software development and deployment, time-to-critical is
estimated transparently from recent rising upstream water-level trends
(`backend/predictor.py`). When sufficient labeled `time_to_critical` observations
are available from runs that reached the critical water level, this module
trains and evaluates a separate regression model.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from backend.config import Settings, settings
from backend.preprocessing import MODEL_FEATURE_COLUMNS
from training.evaluate import evaluate_regression, plot_regression_scatter
from training.split_utils import (
    DatasetSplits,
    prepare_training_splits,
    save_model_bundle,
)

MODEL_VERSION = "1.0.0"
ARTIFACT_FILENAME = "time_to_critical_regressor.joblib"


def _filter_valid_ttc(df):
    ttc = df["time_to_critical"].astype(float)
    mask = np.isfinite(ttc.to_numpy()) & (ttc.to_numpy() >= 0.0)
    return df.loc[mask].copy()


def train_time_to_critical_regressor(
    splits: DatasetSplits,
    provenance: Dict[str, object],
    cfg: Settings = settings,
    random_state: int = 42,
    min_train_samples: int = 30,
) -> Dict[str, object]:
    """Train optional RandomForestRegressor when sufficient time-to-critical labels exist."""
    train_valid = _filter_valid_ttc(splits.train)
    val_valid = _filter_valid_ttc(splits.val)
    test_valid = _filter_valid_ttc(splits.test)

    if len(train_valid) < min_train_samples or val_valid.empty or test_valid.empty:
        return {
            "model_name": "time_to_critical_regressor",
            "status": "SKIPPED_INSUFFICIENT_LABELS",
            "reason": (
                f"Need at least {min_train_samples} finite training labels and non-empty "
                f"val/test labels; got train={len(train_valid)}, val={len(val_valid)}, "
                f"test={len(test_valid)}. Trend-based estimator will be used."
            ),
        }

    X_train = train_valid[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = train_valid["time_to_critical"].to_numpy(dtype=float)

    X_val = val_valid[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_val = val_valid["time_to_critical"].to_numpy(dtype=float)

    X_test = test_valid[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = test_valid["time_to_critical"].to_numpy(dtype=float)

    reg = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    reg.fit(X_train, y_train)

    val_pred = np.maximum(0.0, reg.predict(X_val))
    test_pred = np.maximum(0.0, reg.predict(X_test))

    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_test, test_pred)

    scatter_plot = plot_regression_scatter(
        y_true=y_test,
        y_pred=test_pred,
        title=f"Time-to-Critical: Actual vs Predicted ({provenance['provenance_label']})",
        xlabel="Actual Time to Critical (min)",
        ylabel="Predicted Time to Critical (min)",
        output_path=cfg.models_dir / "plots" / "time_to_critical_actual_vs_predicted.png",
    )

    bundle = {
        "model": reg,
        "model_name": "time_to_critical_regressor",
        "algorithm": "RandomForestRegressor",
        "model_version": MODEL_VERSION,
        "feature_names": list(MODEL_FEATURE_COLUMNS),
        "unit": "minutes",
        "provenance_label": provenance["provenance_label"],
        "is_demonstration_only": bool(provenance["is_simulated"]),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    artifact_path = save_model_bundle(bundle, cfg.models_dir / ARTIFACT_FILENAME)

    return {
        "model_name": "time_to_critical_regressor",
        "status": "TRAINED",
        "algorithm": "RandomForestRegressor",
        "artifact_path": str(artifact_path),
        "plots": [str(scatter_plot)],
        "train_samples": int(len(train_valid)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    splits, provenance, _ = prepare_training_splits()
    result = train_time_to_critical_regressor(splits, provenance)
    print("Time-to-Critical Training Result:", result)


if __name__ == "__main__":
    main()

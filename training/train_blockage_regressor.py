"""Model B: Blockage Severity Regressor (RandomForestRegressor).

Estimates continuous drainage blockage severity between 0% and 100% from
multisensor readings and engineered hydraulic features. Trained strictly on
labeled experimental or simulated blockage targets.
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
ARTIFACT_FILENAME = "blockage_regressor.joblib"


def train_blockage_regressor(
    splits: DatasetSplits,
    provenance: Dict[str, object],
    cfg: Settings = settings,
    random_state: int = 42,
) -> Dict[str, object]:
    """Train, evaluate, and save the RandomForest blockage severity regressor."""
    X_train = splits.train[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = splits.train["blockage_percentage"].to_numpy(dtype=float)

    X_val = splits.val[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_val = splits.val["blockage_percentage"].to_numpy(dtype=float)

    X_test = splits.test[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = splits.test["blockage_percentage"].to_numpy(dtype=float)

    reg = RandomForestRegressor(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    reg.fit(X_train, y_train)

    val_pred = np.clip(reg.predict(X_val), 0.0, 100.0)
    test_pred = np.clip(reg.predict(X_test), 0.0, 100.0)

    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_test, test_pred)

    scatter_plot = plot_regression_scatter(
        y_true=y_test,
        y_pred=test_pred,
        title=f"Blockage Severity: Actual vs Predicted ({provenance['provenance_label']})",
        xlabel="Actual Blockage (%)",
        ylabel="Predicted Blockage (%)",
        output_path=cfg.models_dir / "plots" / "blockage_actual_vs_predicted.png",
    )

    bundle = {
        "model": reg,
        "model_name": "blockage_regressor",
        "algorithm": "RandomForestRegressor",
        "model_version": MODEL_VERSION,
        "feature_names": list(MODEL_FEATURE_COLUMNS),
        "output_range": [0.0, 100.0],
        "provenance_label": provenance["provenance_label"],
        "is_demonstration_only": bool(provenance["is_simulated"]),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    artifact_path = save_model_bundle(bundle, cfg.models_dir / ARTIFACT_FILENAME)

    return {
        "model_name": "blockage_regressor",
        "algorithm": "RandomForestRegressor",
        "artifact_path": str(artifact_path),
        "plots": [str(scatter_plot)],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    splits, provenance, _ = prepare_training_splits()
    result = train_blockage_regressor(splits, provenance)
    print(f"[{provenance['provenance_label']}] Saved Blockage Regressor -> {result['artifact_path']}")
    print("Test Metrics:", result["test_metrics"])


if __name__ == "__main__":
    main()

"""Model C: Short-Term Flood Probability Classifier (RandomForestClassifier).

Predicts the probability that upstream water will reach the configurable
critical level within the configured prediction horizon (`FLOOD_HORIZON_MINUTES`).
Targets (`flood_within_horizon`) are derived from actual future outcomes in each
experiment, never arbitrary inference-time rules.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from backend.config import Settings, settings
from backend.preprocessing import MODEL_FEATURE_COLUMNS
from training.evaluate import (
    compute_flood_prediction_lead_time,
    evaluate_classification,
    plot_confusion_matrix,
    plot_feature_importances,
)
from training.split_utils import (
    DatasetSplits,
    prepare_training_splits,
    save_model_bundle,
)

MODEL_VERSION = "1.0.0"
ARTIFACT_FILENAME = "flood_classifier.joblib"


def extract_positive_probabilities(clf: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Safely extract class-1 probability even if training data had only one class."""
    probs = clf.predict_proba(X)
    classes = list(clf.classes_)
    if 1 in classes:
        return probs[:, classes.index(1)]
    return np.zeros(len(X), dtype=float)


def train_flood_classifier(
    splits: DatasetSplits,
    provenance: Dict[str, object],
    cfg: Settings = settings,
    random_state: int = 42,
) -> Dict[str, object]:
    """Train, evaluate, and save the RandomForest flood probability classifier."""
    X_train = splits.train[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = splits.train["flood_within_horizon"].to_numpy(dtype=int)

    X_val = splits.val[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_val = splits.val["flood_within_horizon"].to_numpy(dtype=int)

    X_test = splits.test[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = splits.test["flood_within_horizon"].to_numpy(dtype=int)

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    val_pred = clf.predict(X_val)
    test_pred = clf.predict(X_test)
    test_probs = extract_positive_probabilities(clf, X_test)

    val_metrics = evaluate_classification(y_val, val_pred, labels=[0, 1])
    test_metrics = evaluate_classification(y_test, test_pred, labels=[0, 1])
    lead_time_metrics = compute_flood_prediction_lead_time(
        df=splits.test,
        flood_probabilities=test_probs,
        critical_water_level_cm=cfg.critical_water_level_cm,
        prob_threshold=0.5,
    )

    plots_dir = cfg.models_dir / "plots"
    cm_plot = plot_confusion_matrix(
        cm=test_metrics["confusion_matrix"],
        labels=["SAFE (0)", "FLOOD_RISK (1)"],
        title=f"Flood Classifier Confusion Matrix ({provenance['provenance_label']})",
        output_path=plots_dir / "flood_confusion_matrix.png",
    )
    imp_plot = plot_feature_importances(
        feature_names=MODEL_FEATURE_COLUMNS,
        importances=clf.feature_importances_,
        title="Flood Classifier Top Feature Importances",
        output_path=plots_dir / "flood_feature_importance.png",
    )

    bundle = {
        "model": clf,
        "model_name": "flood_classifier",
        "algorithm": "RandomForestClassifier",
        "model_version": MODEL_VERSION,
        "feature_names": list(MODEL_FEATURE_COLUMNS),
        "class_names": [0, 1],
        "flood_horizon_minutes": cfg.flood_horizon_minutes,
        "critical_water_level_cm": cfg.critical_water_level_cm,
        "provenance_label": provenance["provenance_label"],
        "is_demonstration_only": bool(provenance["is_simulated"]),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    artifact_path = save_model_bundle(bundle, cfg.models_dir / ARTIFACT_FILENAME)

    return {
        "model_name": "flood_classifier",
        "algorithm": "RandomForestClassifier",
        "artifact_path": str(artifact_path),
        "plots": [str(cm_plot), str(imp_plot)],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "lead_time_metrics": lead_time_metrics,
    }


def main() -> None:
    splits, provenance, _ = prepare_training_splits()
    result = train_flood_classifier(splits, provenance)
    print(f"[{provenance['provenance_label']}] Saved Flood Classifier -> {result['artifact_path']}")
    print("Test Metrics:", result["test_metrics"])
    print("Lead Time Metrics:", result["lead_time_metrics"])


if __name__ == "__main__":
    main()

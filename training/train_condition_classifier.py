"""Model A: Drainage Condition Classifier (RandomForestClassifier).

Classifies each drainage observation into one of:
- NORMAL
- RAINFALL_INDUCED
- BLOCKAGE_INDUCED

Uses raw multisensor readings plus engineered hydraulic features so heavy
rainfall accumulation is distinguished from drainage blockage.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from backend.config import Settings, settings
from backend.preprocessing import MODEL_FEATURE_COLUMNS
from dataset.schema import DRAINAGE_CLASSES
from training.evaluate import (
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
ARTIFACT_FILENAME = "condition_classifier.joblib"


def train_condition_classifier(
    splits: DatasetSplits,
    provenance: Dict[str, object],
    cfg: Settings = settings,
    random_state: int = 42,
) -> Dict[str, object]:
    """Train, evaluate, and save the RandomForest drainage condition classifier."""
    X_train = splits.train[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = splits.train["drainage_condition"].astype(str).to_numpy()

    X_val = splits.val[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_val = splits.val["drainage_condition"].astype(str).to_numpy()

    X_test = splits.test[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)
    y_test = splits.test["drainage_condition"].astype(str).to_numpy()

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    val_metrics = evaluate_classification(y_val, clf.predict(X_val), labels=DRAINAGE_CLASSES)
    test_metrics = evaluate_classification(y_test, clf.predict(X_test), labels=DRAINAGE_CLASSES)

    plots_dir = cfg.models_dir / "plots"
    cm_plot = plot_confusion_matrix(
        cm=test_metrics["confusion_matrix"],
        labels=DRAINAGE_CLASSES,
        title=f"Condition Classifier Confusion Matrix ({provenance['provenance_label']})",
        output_path=plots_dir / "condition_confusion_matrix.png",
    )
    imp_plot = plot_feature_importances(
        feature_names=MODEL_FEATURE_COLUMNS,
        importances=clf.feature_importances_,
        title="Condition Classifier Top Feature Importances",
        output_path=plots_dir / "condition_feature_importance.png",
    )

    bundle = {
        "model": clf,
        "model_name": "condition_classifier",
        "algorithm": "RandomForestClassifier",
        "model_version": MODEL_VERSION,
        "feature_names": list(MODEL_FEATURE_COLUMNS),
        "class_names": list(DRAINAGE_CLASSES),
        "provenance_label": provenance["provenance_label"],
        "is_demonstration_only": bool(provenance["is_simulated"]),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    artifact_path = save_model_bundle(bundle, cfg.models_dir / ARTIFACT_FILENAME)

    return {
        "model_name": "condition_classifier",
        "algorithm": "RandomForestClassifier",
        "artifact_path": str(artifact_path),
        "plots": [str(cm_plot), str(imp_plot)],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }


def main() -> None:
    splits, provenance, _ = prepare_training_splits()
    result = train_condition_classifier(splits, provenance)
    print(f"[{provenance['provenance_label']}] Saved Condition Classifier -> {result['artifact_path']}")
    print("Test Metrics:", result["test_metrics"])


if __name__ == "__main__":
    main()

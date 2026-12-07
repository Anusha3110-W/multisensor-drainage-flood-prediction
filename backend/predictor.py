"""Real-time ML inference and trend-based time-to-critical estimation.

Loads trained Joblib bundles saved in Stage 3, maintains a causal rolling
history buffer per stream/experiment, applies the exact same preprocessing and
feature engineering (`backend/preprocessing.py`) used during training, and
produces structured predictions.

Design safeguards:
- Never falls back to a rule-based threshold heuristic disguised as ML if
  trained models are missing. Raises `ModelNotTrainedError` clearly instead.
- Safely handles cold-start single readings, falling/stable water levels,
  and unrealistic time-to-critical extrapolations.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from backend.config import Settings, settings
from backend.preprocessing import (
    MODEL_FEATURE_COLUMNS,
    engineer_features,
    validate_single_reading,
)
from training.train_flood_classifier import extract_positive_probabilities

REQUIRED_MODEL_FILES: Dict[str, str] = {
    "condition_classifier": "condition_classifier.joblib",
    "blockage_regressor": "blockage_regressor.joblib",
    "flood_classifier": "flood_classifier.joblib",
    "anomaly_detector": "anomaly_detector.joblib",
}
OPTIONAL_TTC_MODEL_FILE = "time_to_critical_regressor.joblib"


class ModelNotTrainedError(RuntimeError):
    """Raised when real-time ML inference is requested before models are trained."""


def classify_flood_risk(flood_probability: float) -> str:
    """Map continuous flood probability [0, 1] into a clear risk tier."""
    if flood_probability >= 0.65:
        return "HIGH"
    if flood_probability >= 0.35:
        return "MODERATE"
    return "LOW"


def estimate_time_to_critical(
    timestamps: Sequence[datetime],
    upstream_levels_cm: Sequence[float],
    critical_water_level_cm: float,
    min_rise_rate_cm_per_min: float = 0.05,
    max_reasonable_minutes: float = 240.0,
) -> Dict[str, object]:
    """Estimate minutes remaining until upstream water reaches critical level.

    Uses a transparent linear trend fitted over recent upstream readings.

    Returns:
        Dictionary containing:
        - `minutes`: float minutes remaining, or None if not rising / unavailable
        - `status`: CRITICAL_REACHED | INSUFFICIENT_HISTORY | STABLE_OR_FALLING |
          BEYOND_HORIZON | RISING_TOWARD_CRITICAL
        - `rise_rate_cm_per_min`: estimated slope (or None if insufficient history)
    """
    if len(upstream_levels_cm) == 0 or len(timestamps) == 0:
        return {
            "minutes": None,
            "status": "INSUFFICIENT_HISTORY",
            "rise_rate_cm_per_min": None,
        }

    current_level = float(upstream_levels_cm[-1])
    if current_level >= critical_water_level_cm:
        return {
            "minutes": 0.0,
            "status": "CRITICAL_REACHED",
            "rise_rate_cm_per_min": None,
        }

    if len(upstream_levels_cm) < 2 or len(timestamps) < 2:
        return {
            "minutes": None,
            "status": "INSUFFICIENT_HISTORY",
            "rise_rate_cm_per_min": None,
        }

    t0 = timestamps[0]
    elapsed_minutes = np.array(
        [(ts - t0).total_seconds() / 60.0 for ts in timestamps],
        dtype=float,
    )
    levels = np.asarray(upstream_levels_cm, dtype=float)

    if (elapsed_minutes[-1] - elapsed_minutes[0]) <= 1e-6:
        return {
            "minutes": None,
            "status": "INSUFFICIENT_HISTORY",
            "rise_rate_cm_per_min": None,
        }

    # Linear regression slope (cm per minute) over the recent window
    slope, _ = np.polyfit(elapsed_minutes, levels, 1)
    slope_val = round(float(slope), 4)

    if slope <= min_rise_rate_cm_per_min:
        return {
            "minutes": None,
            "status": "STABLE_OR_FALLING",
            "rise_rate_cm_per_min": slope_val,
        }

    remaining_cm = critical_water_level_cm - current_level
    est_minutes = remaining_cm / float(slope)
    if not np.isfinite(est_minutes) or est_minutes > max_reasonable_minutes:
        return {
            "minutes": None,
            "status": "BEYOND_HORIZON",
            "rise_rate_cm_per_min": slope_val,
        }

    return {
        "minutes": round(float(est_minutes), 2),
        "status": "RISING_TOWARD_CRITICAL",
        "rise_rate_cm_per_min": slope_val,
    }


class DrainagePredictor:
    """Thread-safe real-time ML predictor for multisensor drainage readings."""

    def __init__(self, cfg: Settings = settings, max_buffer_size: int = 100) -> None:
        self.cfg = cfg
        self.max_buffer_size = max(max_buffer_size, cfg.rolling_window_steps * 4)
        self._lock = threading.Lock()
        self._buffers: Dict[str, Deque[Dict[str, object]]] = {}

        self.bundles: Dict[str, Dict[str, object]] = {}
        self.optional_ttc_bundle: Optional[Dict[str, object]] = None
        self.metadata: Dict[str, object] = {}
        self.missing_models: List[str] = []
        self.load_error: Optional[str] = None

        self.load_models()

    @property
    def is_ready(self) -> bool:
        """Return True only when all required ML model bundles are loaded."""
        return len(self.missing_models) == 0 and self.load_error is None

    @property
    def provenance_label(self) -> str:
        """Return provenance tag of loaded models (e.g. DEMONSTRATION_ONLY or EXPERIMENTAL)."""
        if self.metadata.get("provenance_label"):
            return str(self.metadata["provenance_label"])
        for bundle in self.bundles.values():
            if bundle.get("provenance_label"):
                return str(bundle["provenance_label"])
        return "UNKNOWN"

    @property
    def model_version(self) -> str:
        """Return loaded model pipeline version."""
        return str(self.metadata.get("model_version", "untrained"))

    def load_models(self) -> bool:
        """Attempt to load trained Joblib bundles without crashing if absent."""
        with self._lock:
            self.bundles = {}
            self.optional_ttc_bundle = None
            self.metadata = {}
            self.missing_models = []
            self.load_error = None

            models_dir = Path(self.cfg.models_dir)
            meta_path = models_dir / "model_metadata.json"
            if meta_path.is_file():
                try:
                    self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    self.load_error = f"Failed to parse model_metadata.json: {exc}"

            for model_key, filename in REQUIRED_MODEL_FILES.items():
                artifact_path = models_dir / filename
                if not artifact_path.is_file():
                    self.missing_models.append(filename)
                    continue
                try:
                    bundle = joblib.load(artifact_path)
                    expected_features = bundle.get("feature_names")
                    if expected_features != MODEL_FEATURE_COLUMNS:
                        raise ValueError(
                            f"Feature mismatch in {filename}: expected {MODEL_FEATURE_COLUMNS}, "
                            f"got {expected_features}."
                        )
                    self.bundles[model_key] = bundle
                except Exception as exc:
                    self.load_error = f"Failed to load {filename}: {exc}"

            ttc_path = models_dir / OPTIONAL_TTC_MODEL_FILE
            if ttc_path.is_file():
                try:
                    self.optional_ttc_bundle = joblib.load(ttc_path)
                except Exception:
                    self.optional_ttc_bundle = None

            return self.is_ready

    def get_status(self) -> Dict[str, object]:
        """Return model readiness and provenance details for `/api/health`."""
        return {
            "models_loaded": self.is_ready,
            "missing_models": list(self.missing_models),
            "load_error": self.load_error,
            "model_version": self.model_version,
            "provenance_label": self.provenance_label,
            "is_demonstration_only": bool(
                self.metadata.get("is_demonstration_only", self.provenance_label == "DEMONSTRATION_ONLY")
            ),
            "optional_ttc_model_loaded": self.optional_ttc_bundle is not None,
        }

    def clear_buffers(self) -> None:
        """Clear in-memory stream history buffers (useful for resets or tests)."""
        with self._lock:
            self._buffers.clear()

    def _parse_timestamp(self, raw_ts: object) -> datetime:
        if isinstance(raw_ts, datetime):
            dt = raw_ts
        elif raw_ts is None or str(raw_ts).strip() == "":
            dt = datetime.now(timezone.utc)
        else:
            dt = pd.to_datetime(raw_ts, format="mixed", utc=True).to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def predict(
        self,
        rainfall_intensity: float,
        upstream_water_level: float,
        downstream_water_level: float,
        flow_rate: float,
        timestamp: object = None,
        experiment_id: str = "LIVE_STREAM",
    ) -> Dict[str, object]:
        """Validate one sensor reading, update rolling features, and run ML models.

        Raises:
            ModelNotTrainedError: If trained Joblib artifacts are missing.
            ValueError: If sensor readings fail physical range validation.
        """
        if not self.is_ready:
            missing_str = ", ".join(self.missing_models) if self.missing_models else "unknown"
            detail = self.load_error or f"Missing model files: {missing_str}."
            raise ModelNotTrainedError(
                f"Trained ML models are unavailable ({detail}). "
                "Run 'python -m dataset.generate_synthetic' (for demo) and "
                "'python -m training.run_all_training' before making predictions."
            )

        validation_errors = validate_single_reading(
            rainfall_intensity=rainfall_intensity,
            upstream_water_level=upstream_water_level,
            downstream_water_level=downstream_water_level,
            flow_rate=flow_rate,
            bounds=self.cfg.sensor_bounds,
        )
        if validation_errors:
            raise ValueError("; ".join(validation_errors))

        parsed_ts = self._parse_timestamp(timestamp)
        stream_key = str(experiment_id).strip() or "LIVE_STREAM"

        row = {
            "timestamp": parsed_ts.isoformat(),
            "experiment_id": stream_key,
            "rainfall_intensity": float(rainfall_intensity),
            "upstream_water_level": float(upstream_water_level),
            "downstream_water_level": float(downstream_water_level),
            "flow_rate": float(flow_rate),
            "_dt_obj": parsed_ts,
        }

        with self._lock:
            buf = self._buffers.setdefault(stream_key, deque(maxlen=self.max_buffer_size))
            buf.append(row)
            buffer_snapshot = list(buf)

        # Sort chronologically and compute shared causal engineered features
        buffer_snapshot.sort(key=lambda item: item["_dt_obj"])
        buffer_df = pd.DataFrame(
            [
                {
                    "timestamp": item["timestamp"],
                    "experiment_id": item["experiment_id"],
                    "rainfall_intensity": item["rainfall_intensity"],
                    "upstream_water_level": item["upstream_water_level"],
                    "downstream_water_level": item["downstream_water_level"],
                    "flow_rate": item["flow_rate"],
                }
                for item in buffer_snapshot
            ]
        )
        featured_df = engineer_features(buffer_df, cfg=self.cfg)
        latest_features = featured_df.iloc[[-1]][MODEL_FEATURE_COLUMNS].to_numpy(dtype=float)

        # Model A: Drainage Condition Classifier
        cond_model = self.bundles["condition_classifier"]["model"]
        cond_pred = str(cond_model.predict(latest_features)[0])
        cond_probs_arr = cond_model.predict_proba(latest_features)[0]
        cond_probs = {
            str(cls_name): round(float(prob), 4)
            for cls_name, prob in zip(cond_model.classes_, cond_probs_arr)
        }
        cond_confidence = round(float(np.max(cond_probs_arr)), 4)

        # Model B: Blockage Severity Regressor (clipped 0..100%)
        block_model = self.bundles["blockage_regressor"]["model"]
        block_pct = round(float(np.clip(block_model.predict(latest_features)[0], 0.0, 100.0)), 2)

        # Model C: Short-Term Flood Probability Classifier
        flood_model = self.bundles["flood_classifier"]["model"]
        flood_prob = round(float(extract_positive_probabilities(flood_model, latest_features)[0]), 4)
        flood_risk = classify_flood_risk(flood_prob)

        # Model D: Anomaly Detector (IsolationForest)
        anom_model = self.bundles["anomaly_detector"]["model"]
        anom_raw = int(anom_model.predict(latest_features)[0])  # 1=NORMAL, -1=ANOMALY
        anom_status = "ANOMALY" if anom_raw == -1 else "NORMAL"
        anom_score = round(float(anom_model.decision_function(latest_features)[0]), 4)

        # Model E: Transparent Trend-Based Time-to-Critical (+ optional regressor)
        trend_window = max(3, self.cfg.rolling_window_steps)
        recent = buffer_snapshot[-trend_window:]
        ttc_trend = estimate_time_to_critical(
            timestamps=[item["_dt_obj"] for item in recent],
            upstream_levels_cm=[float(item["upstream_water_level"]) for item in recent],
            critical_water_level_cm=self.cfg.critical_water_level_cm,
        )

        optional_ttc_minutes: Optional[float] = None
        if self.optional_ttc_bundle is not None:
            ttc_model = self.optional_ttc_bundle["model"]
            optional_ttc_minutes = round(float(max(0.0, ttc_model.predict(latest_features)[0])), 2)

        engineered_latest = {
            col: round(float(featured_df.iloc[-1][col]), 4)
            for col in MODEL_FEATURE_COLUMNS
        }

        return {
            "timestamp": parsed_ts.isoformat(),
            "experiment_id": stream_key,
            "drainage_condition": cond_pred,
            "condition_confidence": cond_confidence,
            "condition_probabilities": cond_probs,
            "blockage_percentage": block_pct,
            "flood_probability": flood_prob,
            "flood_risk_level": flood_risk,
            "flood_horizon_minutes": self.cfg.flood_horizon_minutes,
            "anomaly_status": anom_status,
            "anomaly_score": anom_score,
            "anomaly_note": (
                "An ANOMALY flag indicates deviation from normal baseline and is not automatically a blockage."
                if anom_status == "ANOMALY"
                else None
            ),
            "time_to_critical_minutes": ttc_trend["minutes"],
            "time_to_critical_status": ttc_trend["status"],
            "upstream_rise_rate_cm_per_min": ttc_trend["rise_rate_cm_per_min"],
            "optional_ml_time_to_critical_minutes": optional_ttc_minutes,
            "critical_water_level_cm": self.cfg.critical_water_level_cm,
            "model_version": self.model_version,
            "provenance_label": self.provenance_label,
            "engineered_features": engineered_latest,
        }

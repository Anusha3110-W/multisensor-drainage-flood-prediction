"""Shared data preprocessing and causal hydraulic feature engineering.

This module is used by BOTH offline model training (`training/`) and real-time
inference (`backend/predictor.py`) so feature definitions, cleaning rules, and
scaling remain 100% consistent.

Key design guarantees:
1. Strictly causal: features at time `t` depend ONLY on readings at `<= t`
   within the same `experiment_id` (no future leakage).
2. Safe on cold-start / first observation: missing history produces finite
   fallback rates (`0.0`) and `min_periods=1` rolling averages.
3. Non-destructive outlier investigation: statistical outliers are reported
   separately from physical sensor-range errors so real flood surges are not
   silently deleted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from backend.config import SensorBounds, Settings, settings
from dataset.schema import NUMERIC_SENSOR_COLUMNS

ENGINEERED_FEATURE_COLUMNS: List[str] = [
    "water_level_diff",
    "upstream_rise_rate",
    "downstream_rise_rate",
    "flow_rate_delta",
    "flow_rate_change_rate",
    "upstream_rolling_mean",
    "downstream_rolling_mean",
    "flow_rate_rolling_mean",
    "rainfall_rolling_mean",
    "rainfall_to_flow_ratio",
    "upstream_to_rainfall_ratio",
    "flow_to_upstream_ratio",
    "hydraulic_head_ratio",
    "differential_to_flow_ratio",
]

MODEL_FEATURE_COLUMNS: List[str] = NUMERIC_SENSOR_COLUMNS + ENGINEERED_FEATURE_COLUMNS


@dataclass
class PreprocessingReport:
    """Structured summary of data quality checks performed during preprocessing."""

    initial_rows: int
    duplicates_removed: int
    missing_values_filled: int
    rows_dropped_missing: int
    out_of_range_rows: int
    final_rows: int
    outlier_summary: Dict[str, Dict[str, object]]

    def to_dict(self) -> Dict[str, object]:
        """Convert report to a JSON-serializable dictionary."""
        return asdict(self)


def validate_single_reading(
    rainfall_intensity: float,
    upstream_water_level: float,
    downstream_water_level: float,
    flow_rate: float,
    bounds: SensorBounds = settings.sensor_bounds,
) -> List[str]:
    """Validate one sensor reading against physical min/max bounds.

    Returns:
        List of human-readable error messages (empty list means valid).
    """
    errors: List[str] = []
    checks = [
        ("rainfall_intensity", rainfall_intensity, bounds.rainfall_min, bounds.rainfall_max),
        ("upstream_water_level", upstream_water_level, bounds.water_level_min, bounds.water_level_max),
        ("downstream_water_level", downstream_water_level, bounds.water_level_min, bounds.water_level_max),
        ("flow_rate", flow_rate, bounds.flow_rate_min, bounds.flow_rate_max),
    ]
    for name, value, min_val, max_val in checks:
        if value is None or not np.isfinite(float(value)):
            errors.append(f"{name} must be a finite numeric value.")
        elif float(value) < min_val or float(value) > max_val:
            errors.append(
                f"{name}={value} is outside valid physical range [{min_val}, {max_val}]."
            )
    return errors


def validate_dataframe_ranges(
    df: pd.DataFrame,
    bounds: SensorBounds = settings.sensor_bounds,
) -> pd.Series:
    """Return a boolean mask where True indicates every sensor value is within range."""
    valid = pd.Series(True, index=df.index)
    range_map = {
        "rainfall_intensity": (bounds.rainfall_min, bounds.rainfall_max),
        "upstream_water_level": (bounds.water_level_min, bounds.water_level_max),
        "downstream_water_level": (bounds.water_level_min, bounds.water_level_max),
        "flow_rate": (bounds.flow_rate_min, bounds.flow_rate_max),
    }
    for col, (low, high) in range_map.items():
        numeric_col = pd.to_numeric(df[col], errors="coerce")
        valid &= numeric_col.notna() & (numeric_col >= low) & (numeric_col <= high)
    return valid


def investigate_outliers(df: pd.DataFrame, iqr_multiplier: float = 1.5) -> Dict[str, Dict[str, object]]:
    """Inspect sensor distributions for statistical outliers using IQR fences.

    Note: In hydrological data, genuine heavy storms or flood peaks can appear as
    statistical outliers. This function reports them for engineering review
    rather than deleting them automatically.
    """
    report: Dict[str, Dict[str, object]] = {}
    for col in NUMERIC_SENSOR_COLUMNS:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            report[col] = {"outlier_count": 0, "lower_fence": None, "upper_fence": None}
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_fence = q1 - iqr_multiplier * iqr
        upper_fence = q3 + iqr_multiplier * iqr
        outlier_mask = (series < lower_fence) | (series > upper_fence)
        report[col] = {
            "outlier_count": int(outlier_mask.sum()),
            "lower_fence": round(lower_fence, 3),
            "upper_fence": round(upper_fence, 3),
            "observed_min": round(float(series.min()), 3),
            "observed_max": round(float(series.max()), 3),
        }
    return report


def clean_sensor_dataframe(
    df: pd.DataFrame,
    cfg: Settings = settings,
    drop_out_of_range: bool = True,
) -> Tuple[pd.DataFrame, PreprocessingReport]:
    """Clean raw sensor DataFrame: parse timestamps, deduplicate, handle missing & bounds.

    Args:
        df: Input DataFrame containing at least `SENSOR_INPUT_COLUMNS`.
        cfg: Application configuration settings.
        drop_out_of_range: If True, removes rows outside physical `cfg.sensor_bounds`.

    Returns:
        Tuple of `(cleaned_df, PreprocessingReport)`.
    """
    if df.empty:
        raise ValueError("Cannot preprocess an empty DataFrame.")

    work = df.copy()
    initial_rows = len(work)

    # Parse timestamps and ensure numeric sensor types
    work["_parsed_ts"] = pd.to_datetime(work["timestamp"], format="mixed", utc=True, errors="coerce")
    bad_ts_mask = work["_parsed_ts"].isna()
    if bad_ts_mask.any():
        work = work.loc[~bad_ts_mask].copy()

    for col in NUMERIC_SENSOR_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    if "experiment_id" not in work.columns:
        work["experiment_id"] = "LIVE_STREAM"

    # Sort chronologically within each experiment before deduplication or causal fill
    work = work.sort_values(["experiment_id", "_parsed_ts"]).reset_index(drop=True)

    # Duplicate detection on (experiment_id, timestamp)
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["experiment_id", "_parsed_ts"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(work)

    # Causal missing-value handling: forward-fill at most 2 consecutive gaps from PAST rows only
    missing_before = int(work[NUMERIC_SENSOR_COLUMNS].isna().sum().sum())
    work[NUMERIC_SENSOR_COLUMNS] = (
        work.groupby("experiment_id", sort=False)[NUMERIC_SENSOR_COLUMNS]
        .ffill(limit=2)
    )
    missing_after_ffill = int(work[NUMERIC_SENSOR_COLUMNS].isna().sum().sum())
    missing_values_filled = missing_before - missing_after_ffill

    # Drop any rows that still have missing core sensor readings (e.g., first row was NaN)
    before_drop_na = len(work)
    work = work.dropna(subset=NUMERIC_SENSOR_COLUMNS).reset_index(drop=True)
    rows_dropped_missing = before_drop_na - len(work)

    # Physical sensor range validation
    valid_range_mask = validate_dataframe_ranges(work, bounds=cfg.sensor_bounds)
    out_of_range_rows = int((~valid_range_mask).sum())
    if drop_out_of_range and out_of_range_rows > 0:
        work = work.loc[valid_range_mask].reset_index(drop=True)

    outlier_summary = investigate_outliers(work)
    work["timestamp"] = work["_parsed_ts"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    work = work.drop(columns=["_parsed_ts"])

    report = PreprocessingReport(
        initial_rows=initial_rows,
        duplicates_removed=duplicates_removed,
        missing_values_filled=missing_values_filled,
        rows_dropped_missing=rows_dropped_missing,
        out_of_range_rows=out_of_range_rows,
        final_rows=len(work),
        outlier_summary=outlier_summary,
    )
    return work, report


def engineer_features(
    df: pd.DataFrame,
    window_seconds: int | None = None,
    cfg: Settings = settings,
) -> pd.DataFrame:
    """Compute strictly causal hydraulic and temporal features per `experiment_id`.

    Features at row `t` only use observations at `<= t` within the same
    `experiment_id`. First observations without prior history safely receive
    `0.0` for rate-of-change features and `min_periods=1` for rolling averages.
    """
    if df.empty:
        raise ValueError("Cannot engineer features on an empty DataFrame.")

    work = df.copy()
    if "experiment_id" not in work.columns:
        work["experiment_id"] = "LIVE_STREAM"

    work["_ts"] = pd.to_datetime(work["timestamp"], format="mixed", utc=True)
    work = work.sort_values(["experiment_id", "_ts"]).reset_index(drop=True)

    resolved_window_sec = (
        window_seconds
        if window_seconds is not None
        else max(1, cfg.rolling_window_steps * cfg.sampling_interval_seconds)
    )
    window_spec = f"{int(resolved_window_sec)}s"

    # Pre-allocate engineered columns
    for col in ENGINEERED_FEATURE_COLUMNS:
        work[col] = 0.0

    for _, group in work.groupby("experiment_id", sort=False):
        idx = group.index
        ts_series = group["_ts"]
        dt_minutes = ts_series.diff().dt.total_seconds() / 60.0

        up = group["upstream_water_level"].astype(float)
        down = group["downstream_water_level"].astype(float)
        flow = group["flow_rate"].astype(float)
        rain = group["rainfall_intensity"].astype(float)

        # Safe causal rate computation: first row or zero/duplicate dt gets 0.0
        valid_dt = dt_minutes.where(dt_minutes > 1e-6)
        up_rate = (up.diff() / valid_dt).fillna(0.0)
        down_rate = (down.diff() / valid_dt).fillna(0.0)
        flow_delta = flow.diff().fillna(0.0)
        flow_rate_chg = (flow_delta / valid_dt).fillna(0.0)

        # Strictly backward-looking time-based rolling means
        indexed = pd.DataFrame(
            {
                "up": up.to_numpy(),
                "down": down.to_numpy(),
                "flow": flow.to_numpy(),
                "rain": rain.to_numpy(),
            },
            index=ts_series,
        )
        rolled = indexed.rolling(window=window_spec, min_periods=1).mean()

        up_roll = rolled["up"].to_numpy()
        down_roll = rolled["down"].to_numpy()
        flow_roll = rolled["flow"].to_numpy()
        rain_roll = rolled["rain"].to_numpy()

        level_diff = up.to_numpy() - down.to_numpy()
        flow_arr = flow.to_numpy()
        up_arr = up.to_numpy()
        down_arr = down.to_numpy()
        rain_arr = rain.to_numpy()

        work.loc[idx, "water_level_diff"] = level_diff
        work.loc[idx, "upstream_rise_rate"] = up_rate.to_numpy()
        work.loc[idx, "downstream_rise_rate"] = down_rate.to_numpy()
        work.loc[idx, "flow_rate_delta"] = flow_delta.to_numpy()
        work.loc[idx, "flow_rate_change_rate"] = flow_rate_chg.to_numpy()
        work.loc[idx, "upstream_rolling_mean"] = up_roll
        work.loc[idx, "downstream_rolling_mean"] = down_roll
        work.loc[idx, "flow_rate_rolling_mean"] = flow_roll
        work.loc[idx, "rainfall_rolling_mean"] = rain_roll
        work.loc[idx, "rainfall_to_flow_ratio"] = rain_arr / (flow_arr + 1.0)
        work.loc[idx, "upstream_to_rainfall_ratio"] = up_arr / (rain_roll + 1.0)
        work.loc[idx, "flow_to_upstream_ratio"] = flow_arr / (up_arr + 1.0)
        work.loc[idx, "hydraulic_head_ratio"] = (up_arr + 1.0) / (down_arr + 1.0)
        work.loc[idx, "differential_to_flow_ratio"] = level_diff / (flow_arr + 1.0)

    work = work.drop(columns=["_ts"])
    return work


def preprocess_dataset(
    df: pd.DataFrame,
    cfg: Settings = settings,
    drop_out_of_range: bool = True,
) -> Tuple[pd.DataFrame, PreprocessingReport]:
    """Run full cleaning + causal hydraulic feature engineering pipeline."""
    cleaned, report = clean_sensor_dataframe(
        df=df,
        cfg=cfg,
        drop_out_of_range=drop_out_of_range,
    )
    if cleaned.empty:
        raise ValueError("No valid rows remain after cleaning and range validation.")
    featured = engineer_features(cleaned, cfg=cfg)
    return featured, report


def fit_feature_scaler(feature_df: pd.DataFrame) -> StandardScaler:
    """Fit a StandardScaler on `MODEL_FEATURE_COLUMNS` (training split only)."""
    scaler = StandardScaler()
    scaler.fit(feature_df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float))
    return scaler


def transform_with_scaler(
    feature_df: pd.DataFrame,
    scaler: StandardScaler,
) -> np.ndarray:
    """Transform `MODEL_FEATURE_COLUMNS` using a previously fitted StandardScaler."""
    return scaler.transform(feature_df[MODEL_FEATURE_COLUMNS].to_numpy(dtype=float))

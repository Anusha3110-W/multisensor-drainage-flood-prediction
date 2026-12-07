"""Dataset schema definitions, validation helpers, and future-outcome labeling.

This module defines the exact CSV column contract shared by synthetic
testing datasets and future experimental hardware datasets.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

# Required sensor input columns collected from ESP32 or simulator
SENSOR_INPUT_COLUMNS: List[str] = [
    "timestamp",
    "experiment_id",
    "rainfall_intensity",
    "upstream_water_level",
    "downstream_water_level",
    "flow_rate",
]

# Required target columns for supervised training and evaluation
TARGET_COLUMNS: List[str] = [
    "drainage_condition",
    "blockage_percentage",
    "flood_within_horizon",
    "time_to_critical",
]

# Optional provenance column to prevent ever confusing simulated vs real data
OPTIONAL_PROVENANCE_COLUMNS: List[str] = [
    "data_source",
]

REQUIRED_DATASET_COLUMNS: List[str] = SENSOR_INPUT_COLUMNS + TARGET_COLUMNS

# Allowed drainage condition labels
DRAINAGE_CLASSES: tuple[str, ...] = (
    "NORMAL",
    "RAINFALL_INDUCED",
    "BLOCKAGE_INDUCED",
)

NUMERIC_SENSOR_COLUMNS: List[str] = [
    "rainfall_intensity",
    "upstream_water_level",
    "downstream_water_level",
    "flow_rate",
]


def validate_dataset_schema(
    df: pd.DataFrame,
    require_targets: bool = True,
) -> Dict[str, object]:
    """Validate that a DataFrame conforms to the project's CSV dataset schema.

    Args:
        df: Loaded dataset DataFrame.
        require_targets: If True, target columns must also be present.

    Returns:
        Summary dictionary with row count, experiment count, and provenance info.

    Raises:
        ValueError: If required columns are missing, dataset is empty, or
            categorical/binary target values contain invalid labels.
    """
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    required = REQUIRED_DATASET_COLUMNS if require_targets else SENSOR_INPUT_COLUMNS
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Expected at least: {required}"
        )

    if df["experiment_id"].isna().any() or (df["experiment_id"].astype(str).str.strip() == "").any():
        raise ValueError("Column 'experiment_id' must not contain empty or null values.")

    # Validate timestamp parseability
    parsed_ts = pd.to_datetime(df["timestamp"], format="mixed", utc=True, errors="coerce")
    if parsed_ts.isna().any():
        bad_count = int(parsed_ts.isna().sum())
        raise ValueError(f"Column 'timestamp' has {bad_count} unparseable datetime values.")

    if require_targets:
        invalid_classes = set(df["drainage_condition"].dropna().astype(str)) - set(DRAINAGE_CLASSES)
        if invalid_classes:
            raise ValueError(
                f"Invalid drainage_condition labels found: {sorted(invalid_classes)}. "
                f"Allowed values: {DRAINAGE_CLASSES}"
            )

        blockage_vals = pd.to_numeric(df["blockage_percentage"], errors="coerce")
        if blockage_vals.isna().any():
            raise ValueError("Column 'blockage_percentage' contains non-numeric or missing values.")
        if ((blockage_vals < 0) | (blockage_vals > 100)).any():
            raise ValueError("Column 'blockage_percentage' must be between 0 and 100.")

        flood_vals = pd.to_numeric(df["flood_within_horizon"], errors="coerce")
        if flood_vals.isna().any() or not set(flood_vals.unique()).issubset({0, 1}):
            raise ValueError("Column 'flood_within_horizon' must contain only 0 or 1.")

    return {
        "num_rows": int(len(df)),
        "num_experiments": int(df["experiment_id"].nunique()),
        "columns": list(df.columns),
    }


def derive_future_flood_targets(
    df: pd.DataFrame,
    critical_water_level_cm: float,
    flood_horizon_minutes: int,
) -> pd.DataFrame:
    """Compute `flood_within_horizon` and `time_to_critical` from actual future rows.

    Intended strictly for offline target labeling on completed experimental runs
    (never used as input features during inference). Computes targets independently
    within each `experiment_id` so one run never bleeds into another.

    Args:
        df: DataFrame containing `timestamp`, `experiment_id`, and `upstream_water_level`.
        critical_water_level_cm: Configured critical upstream water level (cm).
        flood_horizon_minutes: Prediction horizon window in minutes.

    Returns:
        Copy of `df` with `flood_within_horizon` (int 0/1) and `time_to_critical`
        (float minutes, or NaN if critical level is never reached later in that run).
    """
    result = df.copy()
    result["_ts"] = pd.to_datetime(result["timestamp"], format="mixed", utc=True)
    result = result.sort_values(["experiment_id", "_ts"]).reset_index(drop=True)

    horizon_seconds = float(flood_horizon_minutes) * 60.0
    flood_labels = np.zeros(len(result), dtype=int)
    ttc_values = np.full(len(result), np.nan, dtype=float)

    for _, group in result.groupby("experiment_id", sort=False):
        idxs = group.index.to_numpy()
        times_sec = (group["_ts"] - group["_ts"].iloc[0]).dt.total_seconds().to_numpy()
        levels = pd.to_numeric(group["upstream_water_level"], errors="coerce").to_numpy()

        for pos, row_idx in enumerate(idxs):
            current_t = times_sec[pos]
            current_lvl = levels[pos]

            if np.isnan(current_lvl):
                continue

            if current_lvl >= critical_water_level_cm:
                flood_labels[row_idx] = 1
                ttc_values[row_idx] = 0.0
                continue

            # Look ahead only within the same experiment_id
            future_mask = (times_sec >= current_t) & (times_sec <= current_t + horizon_seconds)
            if np.any(levels[future_mask] >= critical_water_level_cm):
                flood_labels[row_idx] = 1

            # Find first future timestamp in this experiment reaching critical level
            later_indices = np.where(levels[pos:] >= critical_water_level_cm)[0]
            if len(later_indices) > 0:
                first_hit = pos + int(later_indices[0])
                ttc_values[row_idx] = round((times_sec[first_hit] - current_t) / 60.0, 2)

    result["flood_within_horizon"] = flood_labels
    result["time_to_critical"] = ttc_values
    result = result.drop(columns=["_ts"])
    return result


def get_expected_csv_header(include_provenance: bool = False) -> Sequence[str]:
    """Return the ordered CSV header columns."""
    if include_provenance:
        return REQUIRED_DATASET_COLUMNS + OPTIONAL_PROVENANCE_COLUMNS
    return REQUIRED_DATASET_COLUMNS

"""Stage 2 tests: cleaning, validation, outlier reporting, and causal features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from backend.preprocessing import (
    MODEL_FEATURE_COLUMNS,
    clean_sensor_dataframe,
    engineer_features,
    fit_feature_scaler,
    preprocess_dataset,
    transform_with_scaler,
    validate_single_reading,
)


def _sample_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": "2026-01-01T10:00:00Z",
                "experiment_id": "EXP_1",
                "rainfall_intensity": 10.0,
                "upstream_water_level": 20.0,
                "downstream_water_level": 15.0,
                "flow_rate": 50.0,
            },
            {
                "timestamp": "2026-01-01T10:00:10Z",
                "experiment_id": "EXP_1",
                "rainfall_intensity": 20.0,
                "upstream_water_level": 24.0,
                "downstream_water_level": 17.0,
                "flow_rate": 55.0,
            },
            {
                "timestamp": "2026-01-01T10:00:20Z",
                "experiment_id": "EXP_1",
                "rainfall_intensity": 35.0,
                "upstream_water_level": 30.0,
                "downstream_water_level": 19.0,
                "flow_rate": 60.0,
            },
            {
                "timestamp": "2026-01-01T10:00:30Z",
                "experiment_id": "EXP_1",
                "rainfall_intensity": 50.0,
                "upstream_water_level": 38.0,
                "downstream_water_level": 20.0,
                "flow_rate": 45.0,
            },
            {
                "timestamp": "2026-01-01T10:00:40Z",
                "experiment_id": "EXP_1",
                "rainfall_intensity": 60.0,
                "upstream_water_level": 48.0,
                "downstream_water_level": 20.0,
                "flow_rate": 30.0,
            },
        ]
    )


def test_validate_single_reading_bounds() -> None:
    """Single reading validation should pass valid bounds and reject physical impossibilities."""
    assert validate_single_reading(25.0, 40.0, 20.0, 80.0) == []

    errors = validate_single_reading(-5.0, 450.0, 10.0, float("nan"))
    assert len(errors) == 3


def test_cleaning_handles_duplicates_missing_and_out_of_range() -> None:
    """Cleaning must deduplicate, causally forward-fill short gaps, and drop invalid bounds."""
    raw = pd.DataFrame(
        [
            {
                "timestamp": "2026-01-01T10:00:00Z",
                "experiment_id": "E1",
                "rainfall_intensity": 10.0,
                "upstream_water_level": 20.0,
                "downstream_water_level": 15.0,
                "flow_rate": 50.0,
            },
            # Exact duplicate timestamp
            {
                "timestamp": "2026-01-01T10:00:00Z",
                "experiment_id": "E1",
                "rainfall_intensity": 10.0,
                "upstream_water_level": 20.0,
                "downstream_water_level": 15.0,
                "flow_rate": 50.0,
            },
            # Missing flow_rate (should be forward-filled from 50.0)
            {
                "timestamp": "2026-01-01T10:00:10Z",
                "experiment_id": "E1",
                "rainfall_intensity": 15.0,
                "upstream_water_level": 22.0,
                "downstream_water_level": 16.0,
                "flow_rate": np.nan,
            },
            # Out-of-range negative upstream level (should be dropped)
            {
                "timestamp": "2026-01-01T10:00:20Z",
                "experiment_id": "E1",
                "rainfall_intensity": 15.0,
                "upstream_water_level": -12.0,
                "downstream_water_level": 16.0,
                "flow_rate": 52.0,
            },
        ]
    )

    cleaned, report = clean_sensor_dataframe(raw)
    assert report.duplicates_removed == 1
    assert report.missing_values_filled == 1
    assert report.out_of_range_rows == 1
    assert report.final_rows == 2
    assert cleaned.loc[1, "flow_rate"] == 50.0
    assert "upstream_water_level" in report.outlier_summary


def test_first_observation_is_safe_without_nans() -> None:
    """First observation (no history) must produce finite engineered features."""
    single_row = _sample_rows().iloc[[0]].copy()
    featured, _ = preprocess_dataset(single_row)

    assert len(featured) == 1
    assert featured.loc[0, "upstream_rise_rate"] == 0.0
    assert featured.loc[0, "downstream_rise_rate"] == 0.0
    assert featured.loc[0, "flow_rate_delta"] == 0.0
    assert featured.loc[0, "water_level_diff"] == 5.0
    assert featured.loc[0, "upstream_rolling_mean"] == 20.0
    assert not featured[MODEL_FEATURE_COLUMNS].isna().any().any()


def test_feature_engineering_is_strictly_causal() -> None:
    """Mutating future rows must NEVER alter engineered features of earlier rows."""
    base_df = _sample_rows()
    base_features = engineer_features(base_df)

    mutated_df = _sample_rows()
    mutated_df.loc[3:, "upstream_water_level"] = 250.0
    mutated_df.loc[3:, "rainfall_intensity"] = 290.0
    mutated_df.loc[3:, "flow_rate"] = 1.0
    mutated_features = engineer_features(mutated_df)

    assert_frame_equal(
        base_features.iloc[:3][MODEL_FEATURE_COLUMNS].reset_index(drop=True),
        mutated_features.iloc[:3][MODEL_FEATURE_COLUMNS].reset_index(drop=True),
    )


def test_features_do_not_bleed_across_experiments() -> None:
    """Each experiment_id must compute its own independent rates and rolling windows."""
    exp1 = _sample_rows().iloc[:2].copy()
    exp2 = _sample_rows().iloc[:2].copy()
    exp2["experiment_id"] = "EXP_2"
    exp2["upstream_water_level"] = [80.0, 81.0]

    combined = pd.concat([exp1, exp2], ignore_index=True)
    featured = engineer_features(combined)

    exp2_first = featured[featured["experiment_id"] == "EXP_2"].iloc[0]
    assert exp2_first["upstream_rise_rate"] == 0.0
    assert exp2_first["upstream_rolling_mean"] == 80.0


def test_feature_scaler_fit_and_transform() -> None:
    """Feature scaler should preserve shape and standardize training features."""
    featured, _ = preprocess_dataset(_sample_rows())
    scaler = fit_feature_scaler(featured)
    scaled = transform_with_scaler(featured, scaler)
    assert scaled.shape == (len(featured), len(MODEL_FEATURE_COLUMNS))
    assert np.allclose(scaled.mean(axis=0), 0.0, atol=1e-7)

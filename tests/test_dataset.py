"""Stage 2 tests: dataset schema, synthetic simulation, and strict source isolation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from backend.config import load_settings
from dataset.generate_synthetic import generate_synthetic_dataset
from dataset.loader import load_dataset
from dataset.schema import (
    DRAINAGE_CLASSES,
    REQUIRED_DATASET_COLUMNS,
    derive_future_flood_targets,
    validate_dataset_schema,
)


def test_synthetic_generator_creates_explicitly_simulated_dataset(tmp_path: Path) -> None:
    """Synthetic data must be tagged as simulated and cover all classes and blockage levels."""
    cfg = load_settings()
    csv_out = tmp_path / "sim.csv"
    df, csv_path, meta_path = generate_synthetic_dataset(
        output_csv_path=csv_out,
        cfg=cfg,
        steps_per_run=30,
        normal_runs=2,
        rainfall_runs=2,
        blockage_runs_per_level=1,
        seed=123,
    )

    assert csv_path.is_file()
    assert meta_path.is_file()
    for col in REQUIRED_DATASET_COLUMNS:
        assert col in df.columns

    assert (df["data_source"] == "SIMULATED_DATA_NOT_REAL").all()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["is_simulated"] is True

    assert set(df["drainage_condition"].unique()) == set(DRAINAGE_CLASSES)
    assert set(df["rainfall_intensity"].unique()).issubset({0.0, 5.0, 10.0})
    for lvl in (0.0, 25.0, 50.0, 75.0, 100.0):
        assert (df["blockage_percentage"] == lvl).any(), f"Missing blockage level {lvl}%"


def test_loader_loads_synthetic_with_demonstration_provenance(tmp_path: Path) -> None:
    """Loading synthetic data must return DEMONSTRATION_ONLY provenance."""
    csv_out = tmp_path / "sim.csv"
    generate_synthetic_dataset(
        output_csv_path=csv_out,
        steps_per_run=20,
        normal_runs=1,
        rainfall_runs=1,
        blockage_runs_per_level=1,
        seed=7,
    )
    loaded_df, provenance = load_dataset(source="synthetic", csv_path=csv_out)
    assert not loaded_df.empty
    assert provenance["is_simulated"] is True
    assert provenance["provenance_label"] == "DEMONSTRATION_ONLY"


def test_loader_missing_experimental_raises_clear_error(tmp_path: Path) -> None:
    """Missing experimental CSV must fail cleanly with instructions."""
    missing_csv = tmp_path / "missing_experimental.csv"
    with pytest.raises(FileNotFoundError, match="Experimental dataset not found"):
        load_dataset(source="experimental", csv_path=missing_csv)


def test_loader_blocks_simulated_data_in_experimental_mode(tmp_path: Path) -> None:
    """Loader must refuse to treat SIMULATED rows as real experimental data."""
    csv_out = tmp_path / "fake_real.csv"
    generate_synthetic_dataset(
        output_csv_path=csv_out,
        steps_per_run=15,
        normal_runs=1,
        rainfall_runs=1,
        blockage_runs_per_level=1,
        seed=9,
    )
    with pytest.raises(ValueError, match="SIMULATED"):
        load_dataset(source="experimental", csv_path=csv_out)


def test_schema_validation_catches_invalid_inputs() -> None:
    """Missing columns or invalid drainage classes must raise ValueError."""
    bad_df = pd.DataFrame({"timestamp": ["2026-01-01T00:00:00Z"], "experiment_id": ["E1"]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_dataset_schema(bad_df, require_targets=True)

    valid_cols_bad_label = pd.DataFrame(
        [
            {
                "timestamp": "2026-01-01T00:00:00Z",
                "experiment_id": "E1",
                "rainfall_intensity": 10.0,
                "upstream_water_level": 20.0,
                "downstream_water_level": 15.0,
                "flow_rate": 40.0,
                "drainage_condition": "UNKNOWN_CLASS",
                "blockage_percentage": 0,
                "flood_within_horizon": 0,
                "time_to_critical": None,
            }
        ]
    )
    with pytest.raises(ValueError, match="Invalid drainage_condition"):
        validate_dataset_schema(valid_cols_bad_label, require_targets=True)


def test_derive_future_flood_targets_respects_experiment_boundaries() -> None:
    """Future flood labels must come from actual future levels within each experiment_id."""
    df = pd.DataFrame(
        [
            # Run A never reaches critical (80 cm)
            {"timestamp": "2026-01-01T00:00:00Z", "experiment_id": "RUN_A", "upstream_water_level": 30.0},
            {"timestamp": "2026-01-01T00:05:00Z", "experiment_id": "RUN_A", "upstream_water_level": 40.0},
            # Run B reaches 82 cm 10 minutes after start
            {"timestamp": "2026-01-01T00:00:00Z", "experiment_id": "RUN_B", "upstream_water_level": 60.0},
            {"timestamp": "2026-01-01T00:10:00Z", "experiment_id": "RUN_B", "upstream_water_level": 82.0},
        ]
    )
    labeled = derive_future_flood_targets(
        df, critical_water_level_cm=80.0, flood_horizon_minutes=15
    )

    run_a = labeled[labeled["experiment_id"] == "RUN_A"]
    assert (run_a["flood_within_horizon"] == 0).all()
    assert run_a["time_to_critical"].isna().all()

    run_b = labeled[labeled["experiment_id"] == "RUN_B"].reset_index(drop=True)
    assert run_b.loc[0, "flood_within_horizon"] == 1
    assert run_b.loc[0, "time_to_critical"] == pytest.approx(10.0)
    assert run_b.loc[1, "flood_within_horizon"] == 1
    assert run_b.loc[1, "time_to_critical"] == pytest.approx(0.0)

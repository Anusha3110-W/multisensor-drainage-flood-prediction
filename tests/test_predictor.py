"""Stage 4 tests: real-time ML inference, missing-model safety, time-to-critical, alerts."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.alerts import evaluate_alert
from backend.config import load_settings
from backend.predictor import (
    DrainagePredictor,
    ModelNotTrainedError,
    estimate_time_to_critical,
)
from dataset.generate_synthetic import generate_synthetic_dataset
from dataset.schema import DRAINAGE_CLASSES
from training.run_all_training import run_training_pipeline


def test_missing_models_raises_clear_error_without_fallback(tmp_path: Path) -> None:
    """Missing model files must never crash init or fall back to fake rules."""
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    cfg = replace(load_settings(), models_dir=empty_models)

    predictor = DrainagePredictor(cfg=cfg)
    assert predictor.is_ready is False
    assert len(predictor.missing_models) == 4
    assert predictor.get_status()["models_loaded"] is False

    with pytest.raises(ModelNotTrainedError, match="run_all_training"):
        predictor.predict(
            rainfall_intensity=10.0,
            upstream_water_level=20.0,
            downstream_water_level=15.0,
            flow_rate=40.0,
        )


def test_time_to_critical_handles_all_edge_cases() -> None:
    """Trend estimator must safely handle rising, falling, critical, short, and distant cases."""
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Single reading -> INSUFFICIENT_HISTORY
    res_short = estimate_time_to_critical([t0], [40.0], critical_water_level_cm=80.0)
    assert res_short["status"] == "INSUFFICIENT_HISTORY"
    assert res_short["minutes"] is None

    # 2. Already critical -> 0.0 min
    res_crit = estimate_time_to_critical([t0, t0 + timedelta(minutes=1)], [78.0, 82.0], 80.0)
    assert res_crit["status"] == "CRITICAL_REACHED"
    assert res_crit["minutes"] == 0.0

    # 3. Falling or flat water level -> STABLE_OR_FALLING
    res_fall = estimate_time_to_critical(
        [t0, t0 + timedelta(minutes=1), t0 + timedelta(minutes=2)],
        [50.0, 48.0, 45.0],
        80.0,
    )
    assert res_fall["status"] == "STABLE_OR_FALLING"
    assert res_fall["minutes"] is None

    # 4. Clear rising trend: +5 cm/min from 70 cm -> 2.0 min to 80 cm
    res_rise = estimate_time_to_critical(
        [t0, t0 + timedelta(minutes=1), t0 + timedelta(minutes=2)],
        [60.0, 65.0, 70.0],
        80.0,
    )
    assert res_rise["status"] == "RISING_TOWARD_CRITICAL"
    assert res_rise["minutes"] == pytest.approx(2.0)

    # 5. Unrealistically slow rise -> BEYOND_HORIZON
    res_far = estimate_time_to_critical(
        [t0, t0 + timedelta(minutes=1), t0 + timedelta(minutes=2)],
        [20.0, 20.06, 20.12],
        80.0,
        max_reasonable_minutes=120.0,
    )
    assert res_far["status"] == "BEYOND_HORIZON"
    assert res_far["minutes"] is None


def test_real_time_predictor_and_alerts_end_to_end(tmp_path: Path) -> None:
    """Predictor must validate bounds, run all trained ML models, and produce alerts."""
    csv_path = tmp_path / "sim.csv"
    models_dir = tmp_path / "models"
    cfg = replace(load_settings(), synthetic_dataset_path=csv_path, models_dir=models_dir)

    generate_synthetic_dataset(
        output_csv_path=csv_path,
        cfg=cfg,
        steps_per_run=35,
        normal_runs=3,
        rainfall_runs=3,
        blockage_runs_per_level=2,
        seed=33,
    )
    run_training_pipeline(source="synthetic", csv_path=csv_path, cfg=cfg, random_state=33)

    predictor = DrainagePredictor(cfg=cfg)
    assert predictor.is_ready is True
    assert predictor.provenance_label == "DEMONSTRATION_ONLY"

    # Invalid negative reading must raise ValueError
    with pytest.raises(ValueError, match="outside valid physical range"):
        predictor.predict(-5.0, 20.0, 15.0, 40.0)

    # Cold-start first reading followed by sequential readings
    t0 = datetime(2026, 2, 1, 9, 0, 0, tzinfo=timezone.utc)
    pred1 = predictor.predict(5.0, 18.0, 15.0, 48.0, timestamp=t0, experiment_id="STREAM_1")
    assert pred1["drainage_condition"] in DRAINAGE_CLASSES
    assert 0.0 <= pred1["blockage_percentage"] <= 100.0
    assert 0.0 <= pred1["flood_probability"] <= 1.0
    assert pred1["anomaly_status"] in ("NORMAL", "ANOMALY")
    assert pred1["time_to_critical_status"] == "INSUFFICIENT_HISTORY"

    pred2 = predictor.predict(
        40.0,
        84.0,
        12.0,
        5.0,
        timestamp=t0 + timedelta(seconds=10),
        experiment_id="STREAM_1",
    )
    assert pred2["time_to_critical_status"] == "CRITICAL_REACHED"
    assert pred2["time_to_critical_minutes"] == 0.0

    crit_alert = evaluate_alert(
        {"upstream_water_level": 84.0},
        pred2,
        cfg=cfg,
    )
    assert crit_alert["alert_level"] == "CRITICAL"

    normal_alert = evaluate_alert(
        {"upstream_water_level": 18.0},
        {
            "timestamp": t0.isoformat(),
            "experiment_id": "STREAM_1",
            "drainage_condition": "NORMAL",
            "blockage_percentage": 0.0,
            "flood_probability": 0.05,
            "anomaly_status": "NORMAL",
            "time_to_critical_minutes": None,
            "time_to_critical_status": "STABLE_OR_FALLING",
            "provenance_label": "DEMONSTRATION_ONLY",
        },
        cfg=cfg,
    )
    assert normal_alert["alert_level"] == "NORMAL"

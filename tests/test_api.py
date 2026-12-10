"""Stage 5 tests: FastAPI endpoints, validation, missing-model 503, and system modes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import load_settings
from backend.predictor import DrainagePredictor
from backend.storage import LocalDrainageStore
from dataset.generate_synthetic import generate_synthetic_dataset
from dataset.schema import DRAINAGE_CLASSES
from training.run_all_training import run_training_pipeline


def _build_trained_test_client(
    tmp_path: Path,
    system_mode: str = "DEMONSTRATION",
) -> TestClient:
    csv_path = tmp_path / "sim.csv"
    models_dir = tmp_path / "models"
    db_path = tmp_path / "local_db.json"

    cfg = replace(
        load_settings(),
        system_mode=system_mode,
        synthetic_dataset_path=csv_path,
        models_dir=models_dir,
        local_db_path=db_path,
    )
    generate_synthetic_dataset(
        output_csv_path=csv_path,
        cfg=cfg,
        steps_per_run=30,
        normal_runs=3,
        rainfall_runs=3,
        blockage_runs_per_level=2,
        seed=51,
    )
    run_training_pipeline(source="synthetic", csv_path=csv_path, cfg=cfg, random_state=51)

    predictor = DrainagePredictor(cfg=cfg)
    store = LocalDrainageStore(db_path=db_path)
    app = create_app(cfg=cfg, predictor=predictor, store=store)
    return TestClient(app)


def test_missing_models_does_not_crash_and_returns_503(tmp_path: Path) -> None:
    """Backend must start cleanly without models and return 503 on prediction routes."""
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    cfg = replace(
        load_settings(),
        models_dir=empty_models,
        local_db_path=tmp_path / "local_db.json",
    )
    app = create_app(cfg=cfg)
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "models_not_trained"
    assert health_data["models_loaded"] is False
    assert len(health_data["missing_models"]) == 4

    post_res = client.post(
        "/api/sensor-data",
        json={
            "rainfall_intensity": 10.0,
            "upstream_water_level": 25.0,
            "downstream_water_level": 20.0,
            "flow_rate": 45.0,
        },
    )
    assert post_res.status_code == 503
    assert "run_all_training" in post_res.json()["detail"]

    pred_res = client.get("/api/prediction")
    assert pred_res.status_code == 503


def test_api_endpoints_full_flow_demonstration_mode(tmp_path: Path) -> None:
    """Verify health, sensor ingestion, simulate, latest, history, and prediction endpoints."""
    client = _build_trained_test_client(tmp_path, system_mode="DEMONSTRATION")

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["models_loaded"] is True
    assert health["system_mode"] == "DEMONSTRATION"
    assert health["provenance_label"] == "DEMONSTRATION_ONLY"
    assert health["database_mode"] == "LOCAL_FALLBACK"

    # Empty store initially returns 404 on /latest and /prediction
    assert client.get("/api/latest").status_code == 404
    assert client.get("/api/prediction").status_code == 404

    # Out-of-range sensor reading returns 422
    bad_res = client.post(
        "/api/sensor-data",
        json={
            "rainfall_intensity": -15.0,
            "upstream_water_level": 25.0,
            "downstream_water_level": 20.0,
            "flow_rate": 45.0,
        },
    )
    assert bad_res.status_code == 422

    # Valid sensor reading via /api/sensor-data
    ingest_res = client.post(
        "/api/sensor-data",
        json={
            "rainfall_intensity": 8.0,
            "upstream_water_level": 22.0,
            "downstream_water_level": 19.0,
            "flow_rate": 52.0,
            "experiment_id": "API_TEST_1",
        },
    )
    assert ingest_res.status_code == 200
    body = ingest_res.json()
    assert body["data_origin"] == "SIMULATED"
    assert body["is_simulated"] is True
    assert body["prediction"]["drainage_condition"] in DRAINAGE_CLASSES

    # Preset simulation via /api/simulate
    sim_res = client.post(
        "/api/simulate",
        json={"scenario": "BLOCKAGE_INDUCED", "blockage_level": 75, "experiment_id": "API_TEST_1"},
    )
    assert sim_res.status_code == 200
    sim_body = sim_res.json()
    assert sim_body["is_simulated"] is True
    assert sim_body["data_origin"] == "SIMULATED"
    assert sim_body["alert"]["alert_level"] in {"NORMAL", "WARNING", "CRITICAL"}

    latest = client.get("/api/latest")
    assert latest.status_code == 200
    assert latest.json()["sensor_reading"]["upstream_water_level"] == sim_body["sensor_reading"]["upstream_water_level"]

    history = client.get("/api/history?limit=10")
    assert history.status_code == 200
    assert history.json()["count"] == 2

    pred = client.get("/api/prediction")
    assert pred.status_code == 200
    assert pred.json()["prediction"]["drainage_condition"] in DRAINAGE_CLASSES


def test_hardware_mode_tags_hardware_vs_simulate_correctly(tmp_path: Path) -> None:
    """In HARDWARE mode, ESP32 posts are HARDWARE while /api/simulate stays SIMULATED."""
    client = _build_trained_test_client(tmp_path, system_mode="HARDWARE")

    hw_res = client.post(
        "/api/sensor-data",
        json={
            "rainfall_intensity": 12.0,
            "upstream_water_level": 26.0,
            "downstream_water_level": 22.0,
            "flow_rate": 60.0,
            "device_id": "ESP32_REAL_01",
        },
    )
    assert hw_res.status_code == 200
    assert hw_res.json()["data_origin"] == "HARDWARE"
    assert hw_res.json()["is_simulated"] is False

    sim_res = client.post("/api/simulate", json={"scenario": "RAINFALL_INDUCED"})
    assert sim_res.status_code == 200
    assert sim_res.json()["data_origin"] == "SIMULATED"
    assert sim_res.json()["is_simulated"] is True


def test_dashboard_frontend_routes_are_served(tmp_path: Path) -> None:
    """FastAPI must serve the Stage 7 dashboard HTML, CSS, and JS assets."""
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    cfg = replace(
        load_settings(),
        models_dir=empty_models,
        local_db_path=tmp_path / "local_db.json",
    )
    client = TestClient(create_app(cfg=cfg))

    home = client.get("/")
    assert home.status_code == 200
    assert "Multisensor Drainage Failure Diagnosis" in home.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200

    js = client.get("/static/app.js")
    assert js.status_code == 200

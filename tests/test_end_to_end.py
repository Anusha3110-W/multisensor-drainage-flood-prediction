"""Stage 9 end-to-end tests: complete pipeline from data generation to dashboard."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main as cli_main
from backend.app import create_app
from backend.config import load_settings
from backend.predictor import DrainagePredictor
from dataset.generate_synthetic import generate_synthetic_dataset
from dataset.loader import load_dataset
from dataset.schema import DRAINAGE_CLASSES
from firebase.client import FirebaseDrainageClient
from integration.mock_sensor_sender import generate_mock_stream_payloads, send_reading
from training.run_all_training import run_training_pipeline


def test_complete_end_to_end_demonstration_pipeline(tmp_path: Path) -> None:
    """Verify full lifecycle: generate -> load -> train -> API -> mock stream -> DB -> UI."""
    csv_path = tmp_path / "e2e_sim.csv"
    models_dir = tmp_path / "e2e_models"
    db_path = tmp_path / "e2e_local_db.json"

    cfg = replace(
        load_settings(),
        system_mode="DEMONSTRATION",
        data_source_mode="synthetic",
        synthetic_dataset_path=csv_path,
        models_dir=models_dir,
        local_db_path=db_path,
        firebase_enabled=False,
    )

    # 1. Generate explicitly simulated dataset
    df_gen, _, _ = generate_synthetic_dataset(
        output_csv_path=csv_path,
        cfg=cfg,
        steps_per_run=40,
        normal_runs=3,
        rainfall_runs=3,
        blockage_runs_per_level=2,
        seed=99,
    )
    assert not df_gen.empty

    # 2. Load dataset with strict provenance tracking
    _, provenance = load_dataset(source="synthetic", csv_path=csv_path, cfg=cfg)
    assert provenance["is_simulated"] is True
    assert provenance["provenance_label"] == "DEMONSTRATION_ONLY"

    # 3. Train and evaluate all ML models
    report = run_training_pipeline(source="synthetic", csv_path=csv_path, cfg=cfg, random_state=99)
    assert report["provenance"]["provenance_label"] == "DEMONSTRATION_ONLY"

    # 4. Boot FastAPI backend with trained predictor + local-fallback storage
    predictor = DrainagePredictor(cfg=cfg)
    store = FirebaseDrainageClient(cfg=cfg)
    client = TestClient(create_app(cfg=cfg, predictor=predictor, store=store))

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["models_loaded"] is True
    assert health["system_mode"] == "DEMONSTRATION"
    assert health["database_mode"] == "LOCAL_FALLBACK"
    assert health["is_demonstration_only"] is True

    # 5. Stream mock telemetry through POST /api/sensor-data
    payloads = generate_mock_stream_payloads(
        scenario="FULL_DEMO",
        steps=12,
        blockage_level=100,
        experiment_id="E2E_DEMO_RUN",
        seed=99,
    )
    responses = []
    for payload in payloads:
        res = send_reading("/api/sensor-data", payload, session=client)
        assert res["ok"] is True
        body = res["data"]
        assert body["is_simulated"] is True
        assert body["data_origin"] == "SIMULATED"
        assert body["prediction"]["drainage_condition"] in DRAINAGE_CLASSES
        assert 0.0 <= body["prediction"]["blockage_percentage"] <= 100.0
        assert 0.0 <= body["prediction"]["flood_probability"] <= 1.0
        responses.append(body)

    # 6. Verify latest, prediction, history, alerts, and dashboard UI routes
    latest = client.get("/api/latest")
    assert latest.status_code == 200
    assert latest.json()["sensor_reading"]["experiment_id"] == "E2E_DEMO_RUN"

    prediction = client.get("/api/prediction")
    assert prediction.status_code == 200
    assert prediction.json()["prediction"]["provenance_label"] == "DEMONSTRATION_ONLY"

    history = client.get("/api/history?limit=20")
    assert history.status_code == 200
    assert history.json()["count"] == 12
    assert len(history.json()["alerts"]) >= 1

    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert "Multisensor Drainage Failure Diagnosis" in dashboard.text


def test_main_cli_help_parses_cleanly() -> None:
    """Unified main.py CLI parser and subcommands must initialize cleanly."""
    parser = cli_main.build_parser()
    parsed = parser.parse_args(["mock-stream", "--scenario", "NORMAL", "--steps", "5"])
    assert parsed.command == "mock-stream"
    assert parsed.scenario == "NORMAL"
    assert parsed.steps == 5

    with pytest.raises(SystemExit) as exc_info:
        cli_main.main(["--help"])
    assert exc_info.value.code == 0

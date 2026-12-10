"""Stage 8 tests: mock sensor streaming, error handling, and ESP32 template checks."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import PROJECT_ROOT, load_settings
from backend.predictor import DrainagePredictor
from backend.preprocessing import validate_single_reading
from dataset.generate_synthetic import generate_synthetic_dataset
from firebase.client import FirebaseDrainageClient
from integration.mock_sensor_sender import (
    generate_mock_stream_payloads,
    send_reading,
)
from training.run_all_training import run_training_pipeline


def test_mock_payload_generator_scenarios() -> None:
    """Mock generator must produce valid, explicitly simulated readings per scenario."""
    for scenario in ("NORMAL", "RAINFALL_INDUCED", "BLOCKAGE_INDUCED", "FULL_DEMO"):
        payloads = generate_mock_stream_payloads(
            scenario=scenario, steps=9, blockage_level=75, seed=7
        )
        assert len(payloads) == 9
        for p in payloads:
            assert p["is_simulated"] is True
            assert validate_single_reading(
                p["rainfall_intensity"],
                p["upstream_water_level"],
                p["downstream_water_level"],
                p["flow_rate"],
            ) == []

    # Verify hydraulic distinction: RAINFALL_INDUCED has high flow, BLOCKAGE_INDUCED has suppressed flow
    rain_last = generate_mock_stream_payloads("RAINFALL_INDUCED", steps=6, seed=7)[-1]
    block_last = generate_mock_stream_payloads("BLOCKAGE_INDUCED", steps=6, blockage_level=90, seed=7)[-1]
    assert rain_last["flow_rate"] > block_last["flow_rate"]


def test_send_reading_handles_connection_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Connection exceptions must be caught cleanly and return ok=False."""
    def _raise_conn(*_args, **_kwargs):
        raise requests.ConnectionError("Server offline")

    monkeypatch.setattr(requests, "post", _raise_conn)
    res = send_reading("http://127.0.0.1:9999/api/sensor-data", {"test": 1})
    assert res["ok"] is False
    assert "Connection error" in res["error"]


def test_mock_sensor_stream_integrates_with_fastapi(tmp_path: Path) -> None:
    """Mock sensor payloads must flow cleanly through FastAPI, ML models, and DB."""
    csv_path = tmp_path / "sim.csv"
    models_dir = tmp_path / "models"
    cfg = replace(
        load_settings(),
        system_mode="HARDWARE",  # Even in HARDWARE mode, mock payloads must stay SIMULATED!
        synthetic_dataset_path=csv_path,
        models_dir=models_dir,
        local_db_path=tmp_path / "local_db.json",
    )
    generate_synthetic_dataset(
        output_csv_path=csv_path,
        cfg=cfg,
        steps_per_run=30,
        normal_runs=3,
        rainfall_runs=3,
        blockage_runs_per_level=2,
        seed=88,
    )
    run_training_pipeline(source="synthetic", csv_path=csv_path, cfg=cfg, random_state=88)

    client = TestClient(
        create_app(
            cfg=cfg,
            predictor=DrainagePredictor(cfg=cfg),
            store=FirebaseDrainageClient(cfg=cfg),
        )
    )

    payloads = generate_mock_stream_payloads(scenario="FULL_DEMO", steps=9, blockage_level=100, seed=88)
    for payload in payloads:
        res = send_reading("/api/sensor-data", payload, session=client)
        assert res["ok"] is True
        assert res["data"]["is_simulated"] is True
        assert res["data"]["data_origin"] == "SIMULATED"

    history = client.get("/api/history?limit=20").json()
    assert history["count"] == 9


def test_esp32_firmware_template_has_placeholders_and_no_firebase_secrets() -> None:
    """ESP32 .ino template must mark placeholders clearly and never expose Firebase secrets."""
    ino_path = PROJECT_ROOT / "integration" / "esp32_drainage_node" / "esp32_drainage_node.ino"
    assert ino_path.is_file()
    content = ino_path.read_text(encoding="utf-8")

    assert "[PLACEHOLDER]" in content
    assert "/api/sensor-data" in content
    assert "HTTPClient" in content
    assert "serviceAccount" not in content
    assert "firebaseio.com" not in content


def test_mock_sensor_cli_help_parses_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI parser in mock_sensor_sender must initialize cleanly without argparse errors."""
    import sys
    from integration import mock_sensor_sender

    monkeypatch.setattr(sys, "argv", ["mock_sensor_sender", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        mock_sensor_sender.main()
    assert exc_info.value.code == 0

"""Stage 6 tests: Firebase Realtime Database integration and local fallback mode."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.config import load_settings
from firebase import client as fb_client_module
from firebase.client import FirebaseDrainageClient


def _sample_record(alert_level: str = "WARNING") -> Dict[str, Any]:
    return {
        "status": "ok",
        "system_mode": "DEMONSTRATION",
        "data_origin": "SIMULATED",
        "is_simulated": True,
        "sensor_reading": {
            "timestamp": "2026-02-01T10:00:00+00:00",
            "experiment_id": "FB_TEST_1",
            "device_id": "SIM_NODE",
            "rainfall_intensity": 35.0,
            "upstream_water_level": 62.0,
            "downstream_water_level": 18.0,
            "flow_rate": 25.0,
        },
        "prediction": {
            "timestamp": "2026-02-01T10:00:00+00:00",
            "experiment_id": "FB_TEST_1",
            "drainage_condition": "BLOCKAGE_INDUCED",
            "condition_confidence": 0.91,
            "blockage_percentage": 50.0,
            "flood_probability": 0.45,
            "flood_risk_level": "MODERATE",
            "anomaly_status": "ANOMALY",
            "time_to_critical_minutes": 8.0,
            "time_to_critical_status": "RISING_TOWARD_CRITICAL",
            "provenance_label": "DEMONSTRATION_ONLY",
        },
        "alert": {
            "timestamp": "2026-02-01T10:00:00+00:00",
            "experiment_id": "FB_TEST_1",
            "alert_level": alert_level,
            "title": "DRAINAGE WARNING",
            "reasons": ["Test warning"],
            "recommended_action": "Monitor",
        },
    }


def test_local_fallback_mode_when_firebase_disabled(tmp_path: Path) -> None:
    """When FIREBASE_ENABLED=false, client must persist locally without errors."""
    cfg = replace(
        load_settings(),
        firebase_enabled=False,
        local_db_path=tmp_path / "local_db.json",
    )
    client = FirebaseDrainageClient(cfg=cfg)
    status = client.get_status()
    assert status["database_mode"] == "LOCAL_FALLBACK"
    assert status["database_connected"] is True

    rec = _sample_record("CRITICAL")
    client.save_record(rec)
    assert client.get_latest()["sensor_reading"]["experiment_id"] == "FB_TEST_1"
    assert len(client.get_history(limit=10)) == 1
    assert len(client.get_alerts(limit=10)) == 1


def test_missing_firebase_credentials_falls_back_cleanly(tmp_path: Path) -> None:
    """Missing credentials file must not crash; client must enter LOCAL_FALLBACK."""
    cfg = replace(
        load_settings(),
        firebase_enabled=True,
        firebase_database_url="https://example-default-rtdb.firebaseio.com",
        firebase_credentials_path=str(tmp_path / "nonexistent_key.json"),
        local_db_path=tmp_path / "local_db.json",
    )
    client = FirebaseDrainageClient(cfg=cfg)
    status = client.get_status()
    assert status["database_mode"] == "LOCAL_FALLBACK"
    assert "not found" in str(status["database_error"])

    client.save_record(_sample_record("NORMAL"))
    assert len(client.get_history()) == 1


def test_mocked_firebase_writes_and_runtime_failure_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RTDB node writes when connected and graceful local fallback if network fails."""
    fake_cred = tmp_path / "serviceAccountKey.json"
    fake_cred.write_text('{"type": "service_account"}', encoding="utf-8")

    written_ops: List[tuple[str, str, Any]] = []
    should_fail = {"flag": False}

    class FakeRef:
        def __init__(self, path: str) -> None:
            self.path = path

        def set(self, value: Any) -> None:
            if should_fail["flag"]:
                raise ConnectionError("Simulated Firebase outage")
            written_ops.append(("set", self.path, value))

        def push(self, value: Any) -> None:
            if should_fail["flag"]:
                raise ConnectionError("Simulated Firebase outage")
            written_ops.append(("push", self.path, value))

        def get(self) -> Any:
            if should_fail["flag"]:
                raise ConnectionError("Simulated Firebase read timeout")
            return _sample_record("CRITICAL")

        def order_by_key(self) -> "FakeRef":
            return self

        def limit_to_last(self, _n: int) -> "FakeRef":
            return self

    class FakeCredModule:
        @staticmethod
        def Certificate(path: str) -> Dict[str, str]:
            return {"cert": path}

    class FakeAdminModule:
        @staticmethod
        def initialize_app(cred: Any, opts: Dict[str, str], name: str) -> Dict[str, Any]:
            return {"cred": cred, "opts": opts, "name": name}

    class FakeDbModule:
        @staticmethod
        def reference(path: str, app: Any = None) -> FakeRef:
            return FakeRef(path)

    monkeypatch.setattr(fb_client_module, "credentials", FakeCredModule)
    monkeypatch.setattr(fb_client_module, "firebase_admin", FakeAdminModule)
    monkeypatch.setattr(fb_client_module, "firebase_db", FakeDbModule)

    cfg = replace(
        load_settings(),
        firebase_enabled=True,
        firebase_database_url="https://mock-project-default-rtdb.firebaseio.com",
        firebase_credentials_path=str(fake_cred),
        local_db_path=tmp_path / "local_db.json",
    )
    client = FirebaseDrainageClient(cfg=cfg)
    assert client.get_status()["database_mode"] == "FIREBASE_RTDB"
    assert client.get_status()["database_connected"] is True

    # Verify writes target latest, readings, predictions, alerts, and history_records
    client.save_record(_sample_record("CRITICAL"))
    written_paths = {path for _, path, _ in written_ops}
    assert "drainage_monitoring/latest" in written_paths
    assert "drainage_monitoring/readings" in written_paths
    assert "drainage_monitoring/predictions" in written_paths
    assert "drainage_monitoring/alerts" in written_paths
    assert "drainage_monitoring/history_records" in written_paths

    # Simulate Firebase network failure during read/write -> must NOT crash
    should_fail["flag"] = True
    client.save_record(_sample_record("WARNING"))
    assert "Firebase write failed" in str(client.get_status()["database_error"])
    latest = client.get_latest()
    assert latest is not None
    assert len(client.get_history()) == 2


def test_fastapi_health_uses_firebase_client_fallback(tmp_path: Path) -> None:
    """FastAPI /api/health should surface FirebaseDrainageClient fallback status."""
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    cfg = replace(
        load_settings(),
        models_dir=empty_models,
        firebase_enabled=False,
        local_db_path=tmp_path / "local_db.json",
    )
    app = create_app(cfg=cfg)
    res = TestClient(app).get("/api/health")
    assert res.status_code == 200
    assert res.json()["database_mode"] == "LOCAL_FALLBACK"

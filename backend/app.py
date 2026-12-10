"""FastAPI backend application for the Multisensor Drainage Monitoring System.

Provides REST endpoints for ESP32 / mock sensor ingestion, real-time ML
predictions, historical data retrieval, health checks, and simulation testing.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.alerts import evaluate_alert
from backend.config import Settings, settings
from backend.predictor import DrainagePredictor, ModelNotTrainedError
from backend.schemas import (
    HealthResponse,
    SensorIngestResponse,
    SensorReadingInput,
    SimulateRequest,
)
from firebase.client import FirebaseDrainageClient

logger = logging.getLogger("drainage_backend")


def _configure_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _preset_simulated_values(req: SimulateRequest) -> Dict[str, float]:
    """Build realistic preset sensor inputs calibrated to 25 cm jugs and 0/5/10 mm/hr pumps."""
    scenario = req.scenario or "NORMAL"
    if scenario == "NORMAL":
        return {
            "rainfall_intensity": 5.0,
            "upstream_water_level": 7.5,
            "downstream_water_level": 6.2,
            "flow_rate": 8.0,
        }
    if scenario == "RAINFALL_INDUCED":
        return {
            "rainfall_intensity": 10.0,
            "upstream_water_level": 17.5,
            "downstream_water_level": 14.5,
            "flow_rate": 17.8,
        }
    # BLOCKAGE_INDUCED preset scaled to 25 cm jug height and requested blockage_level
    factor = max(0.04, 1.0 - (req.blockage_level / 100.0))
    return {
        "rainfall_intensity": 10.0 if req.blockage_level >= 75 else 5.0,
        "upstream_water_level": round(11.0 + 0.125 * req.blockage_level, 2),
        "downstream_water_level": round(max(1.2, 6.0 * factor), 2),
        "flow_rate": round(max(0.2, 11.0 * factor), 2),
    }


def create_app(
    cfg: Settings = settings,
    predictor: Optional[DrainagePredictor] = None,
    store: Optional[Any] = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    _configure_logging(cfg.log_level)

    active_predictor = predictor if predictor is not None else DrainagePredictor(cfg=cfg)
    active_store = store if store is not None else FirebaseDrainageClient(cfg=cfg)

    app = FastAPI(
        title="Multisensor Drainage Failure Diagnosis & Early Flood Prediction API",
        version="1.0.0",
        description=(
            "Receives multisensor drainage telemetry (rainfall, upstream/downstream "
            "water levels, flow rate), runs Scikit-learn ML models, and stores alerts."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose state for inspection and testing
    app.state.cfg = cfg
    app.state.predictor = active_predictor
    app.state.store = active_store

    def _process_reading(
        *,
        rainfall_intensity: float,
        upstream_water_level: float,
        downstream_water_level: float,
        flow_rate: float,
        timestamp: Optional[str],
        experiment_id: str,
        device_id: Optional[str],
        is_simulated: bool,
    ) -> Dict[str, Any]:
        """Validate, run ML inference, evaluate alert, and store record."""
        try:
            prediction = active_predictor.predict(
                rainfall_intensity=rainfall_intensity,
                upstream_water_level=upstream_water_level,
                downstream_water_level=downstream_water_level,
                flow_rate=flow_rate,
                timestamp=timestamp,
                experiment_id=experiment_id,
            )
        except ModelNotTrainedError as exc:
            logger.error("Inference rejected (models missing): %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            logger.warning("Sensor validation error: %s", exc)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        sensor_reading = {
            "timestamp": prediction["timestamp"],
            "experiment_id": prediction["experiment_id"],
            "device_id": device_id or "UNKNOWN_NODE",
            "rainfall_intensity": float(rainfall_intensity),
            "upstream_water_level": float(upstream_water_level),
            "downstream_water_level": float(downstream_water_level),
            "flow_rate": float(flow_rate),
        }
        alert = evaluate_alert(sensor_reading=sensor_reading, prediction=prediction, cfg=cfg)
        data_origin = "SIMULATED" if is_simulated else "HARDWARE"

        record = {
            "status": "ok",
            "system_mode": cfg.system_mode,
            "data_origin": data_origin,
            "is_simulated": is_simulated,
            "sensor_reading": sensor_reading,
            "prediction": prediction,
            "alert": alert,
        }
        active_store.save_record(record)
        logger.info(
            "Processed %s reading | cond=%s | blockage=%.1f%% | flood_prob=%.2f | alert=%s",
            data_origin,
            prediction["drainage_condition"],
            prediction["blockage_percentage"],
            prediction["flood_probability"],
            alert["alert_level"],
        )
        return record

    @app.get("/api/health", response_model=HealthResponse)
    def get_health() -> Dict[str, Any]:
        """Check backend health, model readiness, system mode, and database status."""
        model_status = active_predictor.get_status()
        db_status = active_store.get_status()
        return {
            "status": "ok" if model_status["models_loaded"] else "models_not_trained",
            "system_mode": cfg.system_mode,
            "data_source_mode": cfg.data_source_mode,
            **model_status,
            **db_status,
        }

    @app.post("/api/sensor-data", response_model=SensorIngestResponse)
    def ingest_sensor_data(payload: SensorReadingInput) -> Dict[str, Any]:
        """Receive sensor telemetry from ESP32 hardware (or mock sender) via HTTP POST."""
        is_sim = (
            bool(payload.is_simulated)
            if payload.is_simulated is not None
            else cfg.is_demonstration_mode
        )
        return _process_reading(
            rainfall_intensity=payload.rainfall_intensity,
            upstream_water_level=payload.upstream_water_level,
            downstream_water_level=payload.downstream_water_level,
            flow_rate=payload.flow_rate,
            timestamp=payload.timestamp,
            experiment_id=payload.experiment_id,
            device_id=payload.device_id,
            is_simulated=is_sim,
        )

    @app.post("/api/simulate", response_model=SensorIngestResponse)
    def simulate_sensor_data(payload: SimulateRequest) -> Dict[str, Any]:
        """Run a simulated sensor reading through the real ML pipeline (never fake rules)."""
        explicit_vals = (
            payload.rainfall_intensity,
            payload.upstream_water_level,
            payload.downstream_water_level,
            payload.flow_rate,
        )
        if all(val is not None for val in explicit_vals):
            vals = {
                "rainfall_intensity": float(payload.rainfall_intensity),
                "upstream_water_level": float(payload.upstream_water_level),
                "downstream_water_level": float(payload.downstream_water_level),
                "flow_rate": float(payload.flow_rate),
            }
        elif any(val is not None for val in explicit_vals):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Provide either all four sensor values (rainfall_intensity, "
                    "upstream_water_level, downstream_water_level, flow_rate) or "
                    "omit them and choose a preset 'scenario'."
                ),
            )
        else:
            vals = _preset_simulated_values(payload)

        ts = payload.timestamp or datetime.now(timezone.utc).isoformat()
        return _process_reading(
            rainfall_intensity=vals["rainfall_intensity"],
            upstream_water_level=vals["upstream_water_level"],
            downstream_water_level=vals["downstream_water_level"],
            flow_rate=vals["flow_rate"],
            timestamp=ts,
            experiment_id=payload.experiment_id,
            device_id="SIMULATOR_API",
            is_simulated=True,
        )

    @app.get("/api/latest", response_model=SensorIngestResponse)
    def get_latest() -> Dict[str, Any]:
        """Return the latest sensor reading, ML prediction, and alert."""
        latest = active_store.get_latest()
        if latest is None:
            raise HTTPException(
                status_code=404,
                detail="No sensor readings have been recorded yet.",
            )
        return latest

    @app.get("/api/history")
    def get_history(limit: int = Query(default=100, ge=1, le=1000)) -> Dict[str, Any]:
        """Return historical sensor readings, predictions, and alert history."""
        records = active_store.get_history(limit=limit)
        alerts = active_store.get_alerts(limit=50)
        return {
            "system_mode": cfg.system_mode,
            "count": len(records),
            "records": records,
            "alerts": alerts,
        }

    @app.get("/api/prediction")
    def get_current_prediction() -> Dict[str, Any]:
        """Return the latest ML prediction and alert status."""
        if not active_predictor.is_ready:
            status_info = active_predictor.get_status()
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Trained ML models are unavailable (missing: {status_info['missing_models']}). "
                    "Run 'python -m training.run_all_training' first."
                ),
            )
        latest = active_store.get_latest()
        if latest is None:
            raise HTTPException(
                status_code=404,
                detail="No sensor readings have been recorded yet.",
            )
        return {
            "system_mode": cfg.system_mode,
            "data_origin": latest["data_origin"],
            "is_simulated": latest["is_simulated"],
            "prediction": latest["prediction"],
            "alert": latest["alert"],
        }

    # Serve frontend assets when Stage 7 dashboard files exist
    frontend_dir = cfg.project_root / "frontend"
    if (frontend_dir / "index.html").is_file():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_dashboard() -> FileResponse:
            return FileResponse(str(frontend_dir / "index.html"))

    return app


app = create_app()

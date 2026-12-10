"""Pydantic schemas for FastAPI request validation and structured responses."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class SensorReadingInput(BaseModel):
    """Incoming sensor payload sent by ESP32 hardware or mock sensor mode."""

    rainfall_intensity: float = Field(..., description="Rainfall intensity (mm/hr)")
    upstream_water_level: float = Field(..., description="Upstream water level (cm)")
    downstream_water_level: float = Field(..., description="Downstream water level (cm)")
    flow_rate: float = Field(..., description="Drainage flow rate (L/min)")
    timestamp: Optional[str] = Field(
        default=None,
        description="Optional ISO-8601 UTC timestamp. Defaults to server UTC time if omitted.",
    )
    experiment_id: str = Field(
        default="LIVE_STREAM",
        min_length=1,
        max_length=64,
        description="Stream or experimental run identifier.",
    )
    device_id: Optional[str] = Field(
        default="ESP32_NODE_01",
        max_length=64,
        description="Optional sensor node identifier.",
    )
    is_simulated: Optional[bool] = Field(
        default=None,
        description="Explicit flag indicating whether this reading is simulated.",
    )

    @field_validator(
        "rainfall_intensity",
        "upstream_water_level",
        "downstream_water_level",
        "flow_rate",
    )
    @classmethod
    def check_finite(cls, value: float) -> float:
        """Ensure incoming numeric readings are finite (no NaN or Inf)."""
        if not math.isfinite(value):
            raise ValueError("Sensor measurement must be a finite number.")
        return float(value)


class SimulateRequest(BaseModel):
    """Payload for `POST /api/simulate` to test the pipeline without hardware."""

    scenario: Optional[Literal["NORMAL", "RAINFALL_INDUCED", "BLOCKAGE_INDUCED"]] = Field(
        default=None,
        description="Optional preset scenario when explicit sensor values are omitted.",
    )
    rainfall_intensity: Optional[float] = Field(default=None, description="Simulated rainfall (mm/hr)")
    upstream_water_level: Optional[float] = Field(default=None, description="Simulated upstream level (cm)")
    downstream_water_level: Optional[float] = Field(default=None, description="Simulated downstream level (cm)")
    flow_rate: Optional[float] = Field(default=None, description="Simulated flow rate (L/min)")
    blockage_level: int = Field(
        default=75,
        ge=0,
        le=100,
        description="Preset blockage severity (%) when using scenario='BLOCKAGE_INDUCED'.",
    )
    experiment_id: str = Field(default="SIM_TEST_STREAM", min_length=1, max_length=64)
    timestamp: Optional[str] = Field(default=None)


class AlertInfo(BaseModel):
    """Structured early-warning alert returned with predictions."""

    timestamp: str
    experiment_id: str
    alert_level: Literal["NORMAL", "WARNING", "CRITICAL"]
    title: str
    reasons: List[str]
    recommended_action: str
    drainage_condition: str
    blockage_percentage: float
    flood_probability: float
    time_to_critical_minutes: Optional[float]
    provenance_label: str


class PredictionInfo(BaseModel):
    """Structured ML model prediction payload."""

    timestamp: str
    experiment_id: str
    drainage_condition: str
    condition_confidence: float
    condition_probabilities: Dict[str, float]
    blockage_percentage: float
    flood_probability: float
    flood_risk_level: str
    flood_horizon_minutes: int
    anomaly_status: str
    anomaly_score: float
    anomaly_note: Optional[str] = None
    time_to_critical_minutes: Optional[float]
    time_to_critical_status: str
    upstream_rise_rate_cm_per_min: Optional[float]
    optional_ml_time_to_critical_minutes: Optional[float] = None
    critical_water_level_cm: float
    model_version: str
    provenance_label: str
    engineered_features: Dict[str, float]


class SensorIngestResponse(BaseModel):
    """Full response returned by `/api/sensor-data`, `/api/simulate`, and `/api/latest`."""

    status: str
    system_mode: str
    data_origin: Literal["SIMULATED", "HARDWARE"]
    is_simulated: bool
    sensor_reading: Dict[str, Any]
    prediction: PredictionInfo
    alert: AlertInfo


class HealthResponse(BaseModel):
    """Backend, model, and database readiness status."""

    status: str
    system_mode: str
    data_source_mode: str
    models_loaded: bool
    missing_models: List[str]
    load_error: Optional[str] = None
    model_version: str
    provenance_label: str
    is_demonstration_only: bool
    database_mode: str
    database_connected: bool
    total_records_stored: int
    database_error: Optional[str] = None

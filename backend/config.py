"""Centralized configuration loader for the Multisensor Drainage Monitoring System.

Reads settings from environment variables (and an optional `.env` file at the
project root) using `python-dotenv`. Keeping all thresholds, sensor bounds,
file paths, and operating modes in one place ensures training, preprocessing,
and real-time FastAPI inference always stay consistent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALID_SYSTEM_MODES = ("DEMONSTRATION", "HARDWARE")
VALID_DATA_SOURCE_MODES = ("synthetic", "experimental")


@dataclass(frozen=True)
class SensorBounds:
    """Physical min/max bounds used to validate incoming sensor readings."""

    rainfall_min: float
    rainfall_max: float
    water_level_min: float
    water_level_max: float
    flow_rate_min: float
    flow_rate_max: float


@dataclass(frozen=True)
class Settings:
    """Application-wide immutable configuration settings."""

    project_root: Path
    system_mode: str
    data_source_mode: str
    critical_water_level_cm: float
    warning_water_level_cm: float
    flood_horizon_minutes: int
    rolling_window_steps: int
    sampling_interval_seconds: int
    blockage_levels: Tuple[int, ...]
    sensor_bounds: SensorBounds
    models_dir: Path
    synthetic_dataset_path: Path
    experimental_dataset_path: Path
    local_db_path: Path
    api_host: str
    api_port: int
    log_level: str
    firebase_enabled: bool
    firebase_database_url: str
    firebase_credentials_path: str

    @property
    def is_demonstration_mode(self) -> bool:
        """Return True when the system is operating in DEMONSTRATION mode."""
        return self.system_mode == "DEMONSTRATION"

    @property
    def active_dataset_path(self) -> Path:
        """Return the active CSV path based on `data_source_mode`."""
        if self.data_source_mode == "experimental":
            return self.experimental_dataset_path
        return self.synthetic_dataset_path


def _resolve_path(raw_path: str, base_dir: Path) -> Path:
    """Resolve a path relative to `base_dir` unless it is already absolute."""
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path)


def _parse_bool(value: str) -> bool:
    """Convert common string representations into a boolean."""
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_blockage_levels(raw_levels: str) -> Tuple[int, ...]:
    """Parse comma-separated blockage percentages and validate range 0..100."""
    parts = [item.strip() for item in raw_levels.split(",") if item.strip()]
    if not parts:
        raise ValueError("BLOCKAGE_LEVELS must contain at least one integer value.")
    levels = tuple(int(item) for item in parts)
    for level in levels:
        if level < 0 or level > 100:
            raise ValueError(
                f"Invalid blockage level {level}. Must be between 0 and 100."
            )
    return levels


def load_settings(env_file: Path | None = None) -> Settings:
    """Load and validate configuration settings from `.env` and environment vars.

    Args:
        env_file: Optional custom path to a `.env` file. Defaults to
            `<PROJECT_ROOT>/.env` if present.

    Returns:
        A validated `Settings` instance.

    Raises:
        ValueError: If any mode, threshold, or sensor bound is invalid.
    """
    target_env = env_file if env_file is not None else (PROJECT_ROOT / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    system_mode = os.getenv("SYSTEM_MODE", "DEMONSTRATION").strip().upper()
    if system_mode not in VALID_SYSTEM_MODES:
        raise ValueError(
            f"SYSTEM_MODE must be one of {VALID_SYSTEM_MODES}, got '{system_mode}'."
        )

    data_source_mode = os.getenv("DATA_SOURCE_MODE", "synthetic").strip().lower()
    if data_source_mode not in VALID_DATA_SOURCE_MODES:
        raise ValueError(
            f"DATA_SOURCE_MODE must be one of {VALID_DATA_SOURCE_MODES}, "
            f"got '{data_source_mode}'."
        )

    critical_level = float(os.getenv("CRITICAL_WATER_LEVEL_CM", "20.0"))
    warning_level = float(os.getenv("WARNING_WATER_LEVEL_CM", "15.0"))
    if warning_level >= critical_level:
        raise ValueError(
            f"WARNING_WATER_LEVEL_CM ({warning_level}) must be strictly less than "
            f"CRITICAL_WATER_LEVEL_CM ({critical_level})."
        )

    flood_horizon_minutes = int(os.getenv("FLOOD_HORIZON_MINUTES", "15"))
    rolling_window_steps = int(os.getenv("ROLLING_WINDOW_STEPS", "5"))
    sampling_interval_seconds = int(os.getenv("SAMPLING_INTERVAL_SECONDS", "10"))
    if flood_horizon_minutes <= 0 or rolling_window_steps <= 0 or sampling_interval_seconds <= 0:
        raise ValueError(
            "FLOOD_HORIZON_MINUTES, ROLLING_WINDOW_STEPS, and "
            "SAMPLING_INTERVAL_SECONDS must all be positive integers."
        )

    bounds = SensorBounds(
        rainfall_min=float(os.getenv("RAINFALL_INTENSITY_MIN", "0.0")),
        rainfall_max=float(os.getenv("RAINFALL_INTENSITY_MAX", "300.0")),
        water_level_min=float(os.getenv("WATER_LEVEL_MIN", "0.0")),
        water_level_max=float(os.getenv("WATER_LEVEL_MAX", "300.0")),
        flow_rate_min=float(os.getenv("FLOW_RATE_MIN", "0.0")),
        flow_rate_max=float(os.getenv("FLOW_RATE_MAX", "500.0")),
    )
    if (
        bounds.rainfall_min >= bounds.rainfall_max
        or bounds.water_level_min >= bounds.water_level_max
        or bounds.flow_rate_min >= bounds.flow_rate_max
    ):
        raise ValueError("All sensor minimum bounds must be less than maximum bounds.")

    blockage_levels = _parse_blockage_levels(
        os.getenv("BLOCKAGE_LEVELS", "0,25,50,75,100")
    )

    models_dir = _resolve_path(os.getenv("MODELS_DIR", "models"), PROJECT_ROOT)
    synthetic_path = _resolve_path(
        os.getenv("SYNTHETIC_DATASET_PATH", "dataset/synthetic/synthetic_drainage_data.csv"),
        PROJECT_ROOT,
    )
    experimental_path = _resolve_path(
        os.getenv(
            "EXPERIMENTAL_DATASET_PATH",
            "dataset/experimental/experimental_drainage_data.csv",
        ),
        PROJECT_ROOT,
    )
    local_db_path = _resolve_path(os.getenv("LOCAL_DB_PATH", "local_db.json"), PROJECT_ROOT)

    return Settings(
        project_root=PROJECT_ROOT,
        system_mode=system_mode,
        data_source_mode=data_source_mode,
        critical_water_level_cm=critical_level,
        warning_water_level_cm=warning_level,
        flood_horizon_minutes=flood_horizon_minutes,
        rolling_window_steps=rolling_window_steps,
        sampling_interval_seconds=sampling_interval_seconds,
        blockage_levels=blockage_levels,
        sensor_bounds=bounds,
        models_dir=models_dir,
        synthetic_dataset_path=synthetic_path,
        experimental_dataset_path=experimental_path,
        local_db_path=local_db_path,
        api_host=os.getenv("API_HOST", "127.0.0.1").strip(),
        api_port=int(os.getenv("API_PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        firebase_enabled=_parse_bool(os.getenv("FIREBASE_ENABLED", "false")),
        firebase_database_url=os.getenv("FIREBASE_DATABASE_URL", "").strip(),
        firebase_credentials_path=os.getenv("FIREBASE_CREDENTIALS_PATH", "").strip(),
    )


settings = load_settings()

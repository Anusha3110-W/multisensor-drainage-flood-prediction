"""Firebase Realtime Database client with automatic Local Database fallback.

Uses `firebase-admin` strictly inside the Python backend (credentials are read
from `.env` / protected service-account JSON and NEVER exposed to frontend JS
or ESP32 firmware).

If Firebase is disabled, unconfigured, or encounters a connection failure, the
client seamlessly falls back to `LocalDrainageStore` (`local_db.json`) so the
system remains fully operational for local development and testing.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from backend.config import Settings, settings
from backend.storage import LocalDrainageStore

logger = logging.getLogger("drainage_firebase")

try:
    import firebase_admin
    from firebase_admin import credentials, db as firebase_db
except ImportError:  # pragma: no cover - covered via fallback logic
    firebase_admin = None
    credentials = None
    firebase_db = None


class FirebaseDrainageClient:
    """Storage backend supporting Firebase Realtime Database + Local JSON fallback."""

    ROOT_NODE = "drainage_monitoring"

    def __init__(
        self,
        cfg: Settings = settings,
        local_store: Optional[LocalDrainageStore] = None,
        app_name: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.local_store = (
            local_store
            if local_store is not None
            else LocalDrainageStore(db_path=cfg.local_db_path)
        )
        self.app_name = app_name or f"drainage_app_{uuid4().hex[:8]}"
        self.firebase_app = None
        self.firebase_connected = False
        self.database_mode = "LOCAL_FALLBACK"
        self.last_error: Optional[str] = None

        self._initialize_firebase()

    def _initialize_firebase(self) -> None:
        """Initialize Firebase Admin SDK if enabled and properly configured."""
        if not self.cfg.firebase_enabled:
            self.database_mode = "LOCAL_FALLBACK"
            self.firebase_connected = False
            logger.info("FIREBASE_ENABLED=false -> running in LOCAL DATABASE / MOCK MODE.")
            return

        if firebase_admin is None or credentials is None or firebase_db is None:
            self.last_error = "firebase-admin package is not installed."
            logger.warning("%s Falling back to local storage.", self.last_error)
            return

        if not self.cfg.firebase_database_url:
            self.last_error = "FIREBASE_DATABASE_URL is not configured."
            logger.warning("%s Falling back to local storage.", self.last_error)
            return

        if not self.cfg.firebase_credentials_path:
            self.last_error = "FIREBASE_CREDENTIALS_PATH is not configured."
            logger.warning("%s Falling back to local storage.", self.last_error)
            return

        cred_path = Path(self.cfg.firebase_credentials_path)
        if not cred_path.is_absolute():
            cred_path = self.cfg.project_root / cred_path

        if not cred_path.is_file():
            self.last_error = f"Firebase credentials file not found at '{cred_path}'."
            logger.warning("%s Falling back to local storage.", self.last_error)
            return

        try:
            cred = credentials.Certificate(str(cred_path))
            self.firebase_app = firebase_admin.initialize_app(
                cred,
                {"databaseURL": self.cfg.firebase_database_url},
                name=self.app_name,
            )
            self.firebase_connected = True
            self.database_mode = "FIREBASE_RTDB"
            self.last_error = None
            logger.info("Connected to Firebase Realtime Database (%s).", self.cfg.firebase_database_url)
        except Exception as exc:
            self.firebase_app = None
            self.firebase_connected = False
            self.database_mode = "LOCAL_FALLBACK"
            self.last_error = f"Firebase initialization failed: {exc}"
            logger.error("%s Falling back to local storage.", self.last_error)

    def _ref(self, subpath: str):
        """Return a Firebase RTDB reference bound to this client's app."""
        full_path = f"{self.ROOT_NODE}/{subpath}".strip("/")
        return firebase_db.reference(full_path, app=self.firebase_app)

    def save_record(self, record: Dict[str, Any]) -> None:
        """Save combined record locally and push structured nodes to Firebase RTDB."""
        # Always maintain local mirror/fallback
        self.local_store.save_record(record)

        if not self.firebase_connected or self.firebase_app is None:
            return

        try:
            sensor_payload = {
                **record["sensor_reading"],
                "system_mode": record["system_mode"],
                "data_origin": record["data_origin"],
                "is_simulated": record["is_simulated"],
            }
            pred = record["prediction"]
            prediction_payload = {
                "timestamp": pred["timestamp"],
                "experiment_id": pred["experiment_id"],
                "drainage_condition": pred["drainage_condition"],
                "condition_confidence": pred["condition_confidence"],
                "blockage_percentage": pred["blockage_percentage"],
                "flood_probability": pred["flood_probability"],
                "flood_risk_level": pred["flood_risk_level"],
                "anomaly_status": pred["anomaly_status"],
                "time_to_critical_minutes": pred["time_to_critical_minutes"],
                "time_to_critical_status": pred["time_to_critical_status"],
                "provenance_label": pred["provenance_label"],
                "is_simulated": record["is_simulated"],
            }

            self._ref("latest").set(record)
            self._ref("readings").push(sensor_payload)
            self._ref("predictions").push(prediction_payload)

            alert = record.get("alert")
            if isinstance(alert, dict) and alert.get("alert_level") in {"WARNING", "CRITICAL"}:
                self._ref("alerts").push(alert)

            self._ref("history_records").push(record)
            self.last_error = None
        except Exception as exc:
            self.last_error = f"Firebase write failed (using local fallback): {exc}"
            logger.error(self.last_error)

    def get_latest(self) -> Optional[Dict[str, Any]]:
        """Retrieve latest record from Firebase RTDB, falling back to local store on error."""
        if self.firebase_connected and self.firebase_app is not None:
            try:
                remote_latest = self._ref("latest").get()
                if isinstance(remote_latest, dict):
                    return remote_latest
            except Exception as exc:
                self.last_error = f"Firebase read failed (using local fallback): {exc}"
                logger.warning(self.last_error)
        return self.local_store.get_latest()

    def get_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve recent combined records from Firebase RTDB or local fallback."""
        if self.firebase_connected and self.firebase_app is not None:
            try:
                snapshot = (
                    self._ref("history_records")
                    .order_by_key()
                    .limit_to_last(max(1, limit))
                    .get()
                )
                if isinstance(snapshot, dict):
                    return [snapshot[k] for k in sorted(snapshot.keys())]
            except Exception as exc:
                self.last_error = f"Firebase history read failed (using local fallback): {exc}"
                logger.warning(self.last_error)
        return self.local_store.get_history(limit=limit)

    def get_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent WARNING/CRITICAL alerts from Firebase RTDB or local fallback."""
        if self.firebase_connected and self.firebase_app is not None:
            try:
                snapshot = (
                    self._ref("alerts")
                    .order_by_key()
                    .limit_to_last(max(1, limit))
                    .get()
                )
                if isinstance(snapshot, dict):
                    return [snapshot[k] for k in sorted(snapshot.keys())]
            except Exception as exc:
                self.last_error = f"Firebase alerts read failed (using local fallback): {exc}"
                logger.warning(self.last_error)
        return self.local_store.get_alerts(limit=limit)

    def get_status(self) -> Dict[str, Any]:
        """Return database connection mode and record count for `/api/health`."""
        local_status = self.local_store.get_status()
        return {
            "database_mode": self.database_mode,
            "database_connected": (
                self.firebase_connected
                if self.cfg.firebase_enabled and self.database_mode == "FIREBASE_RTDB"
                else local_status["database_connected"]
            ),
            "total_records_stored": local_status["total_records_stored"],
            "database_error": self.last_error,
        }

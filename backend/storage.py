"""Local JSON persistence store for sensor readings, predictions, and alerts.

Provides a clean storage interface for Stage 5 (`LOCAL_JSON`) that Stage 6 will
wrap/extend with Firebase Realtime Database while preserving identical methods
and local fallback behavior.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional


class LocalDrainageStore:
    """Thread-safe local JSON + in-memory storage for drainage records and alerts."""

    def __init__(self, db_path: Path, max_records: int = 1000) -> None:
        self.db_path = Path(db_path)
        self.max_records = max_records
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {
            "latest": None,
            "readings": [],
            "alerts": [],
        }
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self.db_path.is_file():
            return
        try:
            loaded = json.loads(self.db_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._data["latest"] = loaded.get("latest")
                self._data["readings"] = list(loaded.get("readings", []))[-self.max_records :]
                self._data["alerts"] = list(loaded.get("alerts", []))[-self.max_records :]
        except Exception:
            # Start cleanly if local file was corrupted or empty
            self._data = {"latest": None, "readings": [], "alerts": []}

    def _save_to_disk(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def save_record(self, record: Dict[str, Any]) -> None:
        """Persist a combined sensor + prediction + alert record."""
        with self._lock:
            self._data["latest"] = record
            self._data["readings"].append(record)
            if len(self._data["readings"]) > self.max_records:
                self._data["readings"] = self._data["readings"][-self.max_records :]

            alert = record.get("alert")
            if isinstance(alert, dict) and alert.get("alert_level") in {"WARNING", "CRITICAL"}:
                self._data["alerts"].append(alert)
                if len(self._data["alerts"]) > self.max_records:
                    self._data["alerts"] = self._data["alerts"][-self.max_records :]

            self._save_to_disk()

    def get_latest(self) -> Optional[Dict[str, Any]]:
        """Return the most recent combined record, or None if empty."""
        with self._lock:
            return self._data.get("latest")

    def get_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return up to `limit` most recent records in chronological order."""
        with self._lock:
            readings = self._data.get("readings", [])
            return list(readings[-max(1, limit) :])

    def get_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent WARNING/CRITICAL alert history."""
        with self._lock:
            alerts = self._data.get("alerts", [])
            return list(alerts[-max(1, limit) :])

    def get_status(self) -> Dict[str, Any]:
        """Return storage mode and record counts."""
        with self._lock:
            return {
                "database_mode": "LOCAL_FALLBACK",
                "database_connected": True,
                "total_records_stored": len(self._data.get("readings", [])),
            }

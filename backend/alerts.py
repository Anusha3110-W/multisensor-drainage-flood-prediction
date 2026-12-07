"""Early-warning alert generation based on ML predictions and trend analysis.

Produces structured NORMAL, WARNING, and CRITICAL alerts with clear reasons and
recommended actions for the FastAPI backend, database log, and UI dashboard.
"""

from __future__ import annotations

from typing import Dict, List

from backend.config import Settings, settings


def evaluate_alert(
    sensor_reading: Dict[str, object],
    prediction: Dict[str, object],
    cfg: Settings = settings,
) -> Dict[str, object]:
    """Classify overall operational alert severity (`NORMAL` / `WARNING` / `CRITICAL`).

    Combines ML diagnosis (`drainage_condition`, `blockage_percentage`,
    `flood_probability`, `anomaly_status`) with trend-based time-to-critical and
    configured safety thresholds.
    """
    upstream = float(sensor_reading["upstream_water_level"])
    condition = str(prediction["drainage_condition"])
    blockage_pct = float(prediction["blockage_percentage"])
    flood_prob = float(prediction["flood_probability"])
    anomaly_status = str(prediction["anomaly_status"])
    ttc_min = prediction.get("time_to_critical_minutes")
    ttc_status = str(prediction.get("time_to_critical_status", ""))

    critical_reasons: List[str] = []
    warning_reasons: List[str] = []

    if upstream >= cfg.critical_water_level_cm:
        critical_reasons.append(
            f"Upstream water level ({upstream:.1f} cm) reached or exceeded critical limit "
            f"({cfg.critical_water_level_cm:.1f} cm)."
        )
    elif upstream >= cfg.warning_water_level_cm:
        warning_reasons.append(
            f"Upstream water level ({upstream:.1f} cm) exceeded warning limit "
            f"({cfg.warning_water_level_cm:.1f} cm)."
        )

    if flood_prob >= 0.70:
        critical_reasons.append(
            f"High short-term flood probability ({flood_prob * 100:.1f}%) within "
            f"{cfg.flood_horizon_minutes} min."
        )
    elif flood_prob >= 0.35:
        warning_reasons.append(
            f"Elevated short-term flood probability ({flood_prob * 100:.1f}%) within "
            f"{cfg.flood_horizon_minutes} min."
        )

    if condition == "BLOCKAGE_INDUCED":
        if blockage_pct >= 70.0:
            critical_reasons.append(
                f"Severe blockage-induced drainage failure detected ({blockage_pct:.1f}% estimated blockage)."
            )
        else:
            warning_reasons.append(
                f"Blockage-induced drainage restriction detected ({blockage_pct:.1f}% estimated blockage)."
            )
    elif condition == "RAINFALL_INDUCED":
        warning_reasons.append(
            "Heavy rainfall-induced water accumulation detected (drainage flow active)."
        )

    if (
        ttc_min is not None
        and ttc_status == "RISING_TOWARD_CRITICAL"
        and float(ttc_min) <= float(cfg.flood_horizon_minutes)
    ):
        critical_reasons.append(
            f"Rising water trend projected to reach critical level in {float(ttc_min):.1f} min."
        )

    if anomaly_status == "ANOMALY":
        warning_reasons.append(
            "Unusual sensor/hydraulic pattern flagged by Isolation Forest (verify sensors or site)."
        )

    if critical_reasons:
        alert_level = "CRITICAL"
        reasons = critical_reasons + warning_reasons
        title = "CRITICAL FLOOD / DRAINAGE FAILURE ALERT"
        action = "Immediate inspection and drainage clearance / flood response required."
    elif warning_reasons:
        alert_level = "WARNING"
        reasons = warning_reasons
        title = "DRAINAGE WARNING"
        action = "Monitor upstream rise rate, rainfall intensity, and drainage flow closely."
    else:
        alert_level = "NORMAL"
        reasons = ["All multisensor hydraulic indicators are within normal operating behavior."]
        title = "NORMAL DRAINAGE"
        action = "No intervention required."

    return {
        "timestamp": prediction["timestamp"],
        "experiment_id": prediction["experiment_id"],
        "alert_level": alert_level,
        "title": title,
        "reasons": reasons,
        "recommended_action": action,
        "drainage_condition": condition,
        "blockage_percentage": blockage_pct,
        "flood_probability": flood_prob,
        "time_to_critical_minutes": ttc_min,
        "provenance_label": prediction["provenance_label"],
    }

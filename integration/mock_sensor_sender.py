"""MOCK SENSOR MODE: Streams simulated multisensor readings to FastAPI over HTTP POST.

Allows complete end-to-end testing of FastAPI ingestion, shared causal
preprocessing, ML predictions, alert generation, Firebase/local persistence,
and live Chart.js dashboard updates WITHOUT requiring physical ESP32 hardware.

All payloads explicitly set `is_simulated=True` so simulated readings are NEVER
presented as real hardware telemetry.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import requests

from backend.config import settings


def generate_mock_stream_payloads(
    scenario: str = "FULL_DEMO",
    steps: int = 18,
    blockage_level: int = 75,
    experiment_id: str = "MOCK_SENSOR_STREAM",
    interval_seconds: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Build a chronological list of realistic simulated sensor HTTP payloads."""
    if steps <= 0:
        raise ValueError("steps must be a positive integer.")

    rng = np.random.default_rng(seed)
    now_start = datetime.now(timezone.utc)
    payloads: List[Dict[str, Any]] = []

    upstream = 18.0
    downstream = 14.0

    for idx in range(steps):
        if scenario == "FULL_DEMO":
            # Smoothly transitions: Normal -> Heavy Rainfall -> Severe Blockage
            phase_ratio = idx / max(1, steps - 1)
            if phase_ratio < 0.33:
                step_mode = "NORMAL"
                step_blockage = 0.0
            elif phase_ratio < 0.66:
                step_mode = "RAINFALL_INDUCED"
                step_blockage = 0.0
            else:
                step_mode = "BLOCKAGE_INDUCED"
                step_blockage = float(blockage_level)
        else:
            step_mode = scenario.upper()
            step_blockage = float(blockage_level) if step_mode == "BLOCKAGE_INDUCED" else 0.0

        if step_mode == "NORMAL":
            rain = float(np.clip(6.0 + rng.normal(0.0, 1.5), 0.0, 290.0))
            target_up = 20.0 + 0.3 * rain
            target_down = target_up - 3.5
            upstream += (target_up - upstream) * 0.35
            downstream += (target_down - downstream) * 0.35
            flow = float(np.clip(45.0 + 1.2 * upstream + rng.normal(0.0, 2.0), 0.0, 490.0))
        elif step_mode == "RAINFALL_INDUCED":
            rain = float(np.clip(110.0 + rng.normal(0.0, 8.0), 0.0, 290.0))
            upstream = float(np.clip(upstream + 4.2, 10.0, 88.0))
            downstream = float(np.clip(upstream - 9.0 + rng.normal(0.0, 0.8), 5.0, 78.0))
            flow = float(np.clip(140.0 + 1.5 * upstream + rng.normal(0.0, 4.0), 0.0, 490.0))
        elif step_mode == "BLOCKAGE_INDUCED":
            rain = float(np.clip(38.0 + rng.normal(0.0, 4.0), 0.0, 290.0))
            capacity = max(0.03, 1.0 - (step_blockage / 100.0))
            upstream = float(np.clip(upstream + (5.5 * (1.0 - capacity * 0.5)), 15.0, 115.0))
            downstream = float(np.clip(downstream + (12.0 * capacity - downstream) * 0.35, 4.0, 40.0))
            flow = float(np.clip((85.0 * capacity) + rng.normal(0.0, 1.2), 0.0, 490.0))
            if step_blockage >= 95.0:
                flow = float(np.clip(rng.uniform(0.0, 3.5), 0.0, 490.0))
        else:
            raise ValueError(
                f"Unsupported scenario '{scenario}'. Use NORMAL, RAINFALL_INDUCED, "
                "BLOCKAGE_INDUCED, or FULL_DEMO."
            )

        ts = now_start + timedelta(seconds=idx * interval_seconds)
        payloads.append(
            {
                "timestamp": ts.isoformat(),
                "experiment_id": experiment_id,
                "device_id": "MOCK_SENSOR_NODE",
                "rainfall_intensity": round(rain, 2),
                "upstream_water_level": round(float(upstream), 2),
                "downstream_water_level": round(float(downstream), 2),
                "flow_rate": round(flow, 2),
                "is_simulated": True,
            }
        )

    return payloads


def send_reading(
    endpoint_url: str,
    payload: Dict[str, Any],
    timeout_seconds: float = 5.0,
    session: Optional[Any] = None,
) -> Dict[str, Any]:
    """Send a single sensor JSON payload via HTTP POST and handle errors safely."""
    requester = session if session is not None else requests
    try:
        response = requester.post(endpoint_url, json=payload, timeout=timeout_seconds)
    except requests.RequestException as exc:
        return {"ok": False, "status_code": None, "error": f"Connection error: {exc}"}

    if response.status_code >= 400:
        return {
            "ok": False,
            "status_code": response.status_code,
            "error": response.text,
        }

    return {
        "ok": True,
        "status_code": response.status_code,
        "data": response.json(),
    }


def run_mock_sensor_stream(
    endpoint_url: str,
    scenario: str = "FULL_DEMO",
    steps: int = 18,
    blockage_level: int = 75,
    delay_seconds: float = 2.0,
    experiment_id: str = "MOCK_SENSOR_STREAM",
) -> List[Dict[str, Any]]:
    """Stream simulated readings sequentially to FastAPI and return results."""
    payloads = generate_mock_stream_payloads(
        scenario=scenario,
        steps=steps,
        blockage_level=blockage_level,
        experiment_id=experiment_id,
    )
    results: List[Dict[str, Any]] = []

    print(f"[MOCK SENSOR MODE] Streaming {len(payloads)} SIMULATED readings to {endpoint_url}")
    for idx, payload in enumerate(payloads, start=1):
        res = send_reading(endpoint_url=endpoint_url, payload=payload)
        results.append(res)

        if res["ok"]:
            data = res["data"]
            pred = data["prediction"]
            alert = data["alert"]
            print(
                f"  [{idx}/{len(payloads)}] SIMULATED | Up={payload['upstream_water_level']}cm "
                f"Down={payload['downstream_water_level']}cm Flow={payload['flow_rate']}L/m -> "
                f"Cond={pred['drainage_condition']} Blockage={pred['blockage_percentage']}% "
                f"FloodProb={pred['flood_probability']:.2f} Alert={alert['alert_level']}"
            )
        else:
            print(
                f"  [{idx}/{len(payloads)}] FAILED (status={res['status_code']}): {res['error']}"
            )

        if idx < len(payloads) and delay_seconds > 0:
            time.sleep(delay_seconds)

    return results


def main() -> None:
    default_url = f"http://{settings.api_host}:{settings.api_port}/api/sensor-data"
    parser = argparse.ArgumentParser(
        description="MOCK SENSOR MODE: Send simulated readings to FastAPI without ESP32 hardware."
    )
    parser.add_argument("--url", default=default_url, help="FastAPI POST /api/sensor-data URL.")
    parser.add_argument(
        "--scenario",
        choices=["NORMAL", "RAINFALL_INDUCED", "BLOCKAGE_INDUCED", "FULL_DEMO"],
        default="FULL_DEMO",
        help="Simulated drainage scenario.",
    )
    parser.add_argument("--steps", type=int, default=18, help="Number of readings to send.")
    parser.add_argument(
        "--blockage",
        type=int,
        default=75,
        help="Blockage percentage (0-100) for BLOCKAGE_INDUCED.",
    )
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between HTTP POST requests.")
    parser.add_argument("--experiment-id", default="MOCK_SENSOR_STREAM", help="Stream ID.")
    args = parser.parse_args()

    run_mock_sensor_stream(
        endpoint_url=args.url,
        scenario=args.scenario,
        steps=args.steps,
        blockage_level=args.blockage,
        delay_seconds=args.delay,
        experiment_id=args.experiment_id,
    )


if __name__ == "__main__":
    main()

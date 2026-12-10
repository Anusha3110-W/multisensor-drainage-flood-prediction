# ESP32 Hardware Integration Guide (Template)

This folder contains the Arduino-compatible firmware template (`esp32_drainage_node.ino`) for connecting a physical ESP32 microcontroller to the FastAPI backend.

## Important Pre-Hardware Notice
- All GPIO pin numbers (`-1`), Wi-Fi credentials, server IP addresses, and sensor calibration formulas are marked **`[PLACEHOLDER]`** because the physical sensor models and wiring have not yet been finalized.
- **Do not** put Firebase credentials in ESP32 firmware. The ESP32 posts JSON telemetry **only** to FastAPI (`POST /api/sensor-data`).
- **Do not** commit real Wi-Fi passwords to a public GitHub repository.

## Required Setup Before Physical Deployment
1. Install **ESP32 board support** in Arduino IDE (or PlatformIO).
2. Run FastAPI bound to your LAN interface so the ESP32 on the same Wi-Fi network can reach it:
   ```powershell
   python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
   ```
3. Set `SYSTEM_MODE=HARDWARE` in `.env` when sending real sensor telemetry (so the dashboard switches out of `DEMO MODE`).
4. Replace every `[PLACEHOLDER]` in `esp32_drainage_node.ino`:
   - `WIFI_SSID` and `WIFI_PASSWORD`
   - `API_ENDPOINT` (`http://<YOUR_PC_LAN_IP>:8000/api/sensor-data`)
   - Sensor GPIO pins and calibration conversion functions (`readRainfallIntensityMmHr`, `readUpstreamWaterLevelCm`, `readDownstreamWaterLevelCm`, `readFlowRateLpm`)
5. Bench-test each calibrated sensor against known measurements before collecting your experimental CSV dataset.

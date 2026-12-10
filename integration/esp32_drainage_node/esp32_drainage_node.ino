/*
 * ============================================================================
 * Multisensor Drainage Failure Diagnosis & Early Flood Prediction System
 * ESP32 Firmware Template (Arduino-Compatible)
 * ============================================================================
 *
 * PURPOSE:
 *   1. Connects ESP32 to Wi-Fi with automatic reconnection.
 *   2. Reads 4 drainage sensors (rainfall, upstream level, downstream level, flow rate).
 *   3. Converts raw readings into calibrated engineering units.
 *   4. Builds a JSON payload matching FastAPI `POST /api/sensor-data`.
 *   5. Sends telemetry over HTTP POST at a configurable interval.
 *
 * IMPORTANT HARDWARE NOTICE:
 *   Actual sensor models, GPIO wiring pins, and calibration formulas have NOT
 *   been finalized yet. All pins and calibration functions below are marked
 *   [PLACEHOLDER] — replace them ONLY after finalizing and bench-testing your
 *   physical hardware.
 *
 * SECURITY NOTICE:
 *   NEVER store Firebase credentials or service-account keys in ESP32 firmware.
 *   The ESP32 communicates ONLY with your Python FastAPI backend.
 */

#include <WiFi.h>
#include <HTTPClient.h>

// ----------------------------------------------------------------------------
// 1. NETWORK & BACKEND CONFIGURATION ([PLACEHOLDER] VALUES)
// ----------------------------------------------------------------------------
// [PLACEHOLDER] Replace with your Wi-Fi credentials before flashing (do NOT commit real secrets to public GitHub)
const char* WIFI_SSID = "YOUR_WIFI_SSID_PLACEHOLDER";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD_PLACEHOLDER";

// [PLACEHOLDER] Replace <SERVER_IP> with the LAN IP of the PC running FastAPI (e.g., 192.168.1.50)
const char* API_ENDPOINT = "http://<SERVER_IP>:8000/api/sensor-data";

// Device and experiment identifiers
const char* DEVICE_ID = "ESP32_DRAINAGE_NODE_01";
const char* EXPERIMENT_ID = "HARDWARE_RUN_01";

// Configurable transmission interval (milliseconds) — default 10 seconds
const unsigned long TRANSMISSION_INTERVAL_MS = 10000;
const unsigned long WIFI_RETRY_DELAY_MS = 3000;
const int HTTP_TIMEOUT_MS = 5000;

// ----------------------------------------------------------------------------
// 2. SENSOR PIN DEFINITIONS ([PLACEHOLDER] — NOT FINALIZED)
// ----------------------------------------------------------------------------
// [PLACEHOLDER] Assign actual ESP32 GPIO pins once sensor models and wiring are finalized
const int PIN_PUMP_1_BUTTON = -1;            // [PLACEHOLDER] Digital input pin reading Pump 1 active state
const int PIN_PUMP_2_BUTTON = -1;            // [PLACEHOLDER] Digital input pin reading Pump 2 active state
const int PIN_UPSTREAM_LEVEL_SENSOR = -1;    // [PLACEHOLDER] e.g., ultrasonic TRIG/ECHO or pressure ADC GPIO
const int PIN_DOWNSTREAM_LEVEL_SENSOR = -1;  // [PLACEHOLDER] e.g., ultrasonic TRIG/ECHO or pressure ADC GPIO
const int PIN_FLOW_RATE_SENSOR = -1;         // [PLACEHOLDER] e.g., Hall-effect pulse interrupt GPIO

unsigned long lastTransmissionMs = 0;

// ----------------------------------------------------------------------------
// 3. WI-FI CONNECTION HELPERS
// ----------------------------------------------------------------------------
void connectToWiFi() {
  if (WiFi.status() == WL_CONNECTED) {
    return;
  }

  Serial.print("[WiFi] Connecting to ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  unsigned long startAttempt = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - startAttempt) < 15000) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();

  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("[WiFi] Connected! IP Address: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("[WiFi] Connection failed. Will retry before next transmission.");
  }
}

// ----------------------------------------------------------------------------
// 4. SENSOR READING & CALIBRATION ([PLACEHOLDER] IMPLEMENTATIONS)
// ----------------------------------------------------------------------------
// Replace each function body with your verified sensor driver & calibration curve.

float readRainfallIntensityMmHr() {
  // Testbed pump-controlled inflow representation (not an atmospheric rain gauge):
  // - Both pumps OFF  -> 0.0 mm/hr
  // - One pump active -> 5.0 mm/hr
  // - Both pumps ON   -> 10.0 mm/hr
  // [PLACEHOLDER] Replace digitalRead / state logic with your actual pump button/relay state pins
  bool pump1On = (PIN_PUMP_1_BUTTON >= 0) ? (digitalRead(PIN_PUMP_1_BUTTON) == HIGH) : false;
  bool pump2On = (PIN_PUMP_2_BUTTON >= 0) ? (digitalRead(PIN_PUMP_2_BUTTON) == HIGH) : false;

  if (pump1On && pump2On) {
    return 10.0f;
  } else if (pump1On || pump2On) {
    return 5.0f;
  }
  return 0.0f;
}

float readUpstreamWaterLevelCm() {
  // [PLACEHOLDER] Read upstream level sensor (e.g., ultrasonic distance subtracted from channel depth)
  // Return calibrated water depth in cm (valid range: 0.0 to 300.0).
  (void)PIN_UPSTREAM_LEVEL_SENSOR;
  return 0.0f;
}

float readDownstreamWaterLevelCm() {
  // [PLACEHOLDER] Read downstream level sensor (e.g., ultrasonic distance subtracted from channel depth)
  // Return calibrated water depth in cm (valid range: 0.0 to 300.0).
  (void)PIN_DOWNSTREAM_LEVEL_SENSOR;
  return 0.0f;
}

float readFlowRateLpm() {
  // [PLACEHOLDER] Read flow sensor pulses over measurement window and apply K-factor calibration
  // Return calibrated drainage flow rate in L/min (valid range: 0.0 to 500.0).
  (void)PIN_FLOW_RATE_SENSOR;
  return 0.0f;
}

// ----------------------------------------------------------------------------
// 5. PAYLOAD CONSTRUCTION & HTTP POST TRANSMISSION
// ----------------------------------------------------------------------------
String buildJsonPayload(
  float rainfallMmHr,
  float upstreamCm,
  float downstreamCm,
  float flowRateLpm
) {
  String payload = "{";
  payload += "\"rainfall_intensity\":" + String(rainfallMmHr, 2) + ",";
  payload += "\"upstream_water_level\":" + String(upstreamCm, 2) + ",";
  payload += "\"downstream_water_level\":" + String(downstreamCm, 2) + ",";
  payload += "\"flow_rate\":" + String(flowRateLpm, 2) + ",";
  payload += "\"experiment_id\":\"" + String(EXPERIMENT_ID) + "\",";
  payload += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
  payload += "\"is_simulated\":false";
  payload += "}";
  return payload;
}

bool sendSensorPayload(const String& jsonPayload) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("[HTTP] Skipped POST: Wi-Fi disconnected.");
    return false;
  }

  HTTPClient http;
  http.setTimeout(HTTP_TIMEOUT_MS);

  if (!http.begin(API_ENDPOINT)) {
    Serial.println("[HTTP] Failed to initialize HTTPClient.");
    return false;
  }

  http.addHeader("Content-Type", "application/json");
  int httpCode = http.POST(jsonPayload);

  if (httpCode > 0) {
    Serial.print("[HTTP] Response code: ");
    Serial.println(httpCode);
    String response = http.getString();
    Serial.println("[HTTP] Body: " + response);
    http.end();
    return (httpCode >= 200 && httpCode < 300);
  } else {
    Serial.print("[HTTP] POST failed, error: ");
    Serial.println(http.errorToString(httpCode));
    http.end();
    return false;
  }
}

// ----------------------------------------------------------------------------
// 6. ARDUINO SETUP & MAIN LOOP
// ----------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n=== ESP32 Drainage Monitoring Node Starting ===");
  Serial.println("[NOTICE] Verify [PLACEHOLDER] pins & calibration before field use.");

  // [PLACEHOLDER] Initialize sensor pins (pinMode / attachInterrupt / Wire.begin) here.
  connectToWiFi();
}

void loop() {
  unsigned long now = millis();
  if ((now - lastTransmissionMs) < TRANSMISSION_INTERVAL_MS) {
    delay(50);
    return;
  }
  lastTransmissionMs = now;

  if (WiFi.status() != WL_CONNECTED) {
    connectToWiFi();
    if (WiFi.status() != WL_CONNECTED) {
      delay(WIFI_RETRY_DELAY_MS);
      return;
    }
  }

  float rainfall = readRainfallIntensityMmHr();
  float upstream = readUpstreamWaterLevelCm();
  float downstream = readDownstreamWaterLevelCm();
  float flowRate = readFlowRateLpm();

  String payload = buildJsonPayload(rainfall, upstream, downstream, flowRate);
  Serial.println("[Telemetry] Sending: " + payload);

  bool ok = sendSensorPayload(payload);
  if (!ok) {
    Serial.println("[Telemetry] Transmission failed; will retry on next interval.");
  }
}

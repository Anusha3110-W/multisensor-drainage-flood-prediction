/*
 * ============================================================================
 * Multisensor Drainage Failure Diagnosis & Early Flood Prediction System
 * ESP32 Firmware Template (Arduino-Compatible)
 * ============================================================================
 *
 * HARDWARE CONFIGURATION:
 *   - Upstream Ultrasonic   : TRIG1 = 19, ECHO1 = 21 (25.0 cm jug height)
 *   - Downstream Ultrasonic : TRIG2 = 5,  ECHO2 = 18 (25.0 cm jug height)
 *   - Flow Rate Sensor      : FLOW_PIN = 27 (450.0 pulses/litre)
 *   - Pump Toggle Buttons   : BUTTON1 = 32, BUTTON2 = 33
 *     (0 pumps = 0.0 mm/hr, 1 pump = 5.0 mm/hr, 2 pumps = 10.0 mm/hr)
 *
 * SECURITY NOTICE:
 *   Replace [PLACEHOLDER] Wi-Fi credentials and server IP locally before
 *   flashing. NEVER commit real Wi-Fi passwords or Firebase keys to GitHub.
 */

#include <WiFi.h>
#include <HTTPClient.h>

// ----------------------------------------------------------------------------
// 1. NETWORK & BACKEND CONFIGURATION ([PLACEHOLDER] CREDENTIALS)
// ----------------------------------------------------------------------------
const char* WIFI_SSID = "YOUR_WIFI_SSID_PLACEHOLDER";         // [PLACEHOLDER]
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD_PLACEHOLDER"; // [PLACEHOLDER]
const char* SERVER_URL = "http://<SERVER_IP>:8000/api/sensor-data"; // [PLACEHOLDER]

// Device and experiment identifiers
const char* DEVICE_ID = "ESP32_NODE_01";
const char* EXPERIMENT_ID = "HARDWARE_RUN_01";

// ----------------------------------------------------------------------------
// 2. FINALIZED TESTBED PIN DEFINITIONS & CALIBRATION CONSTANTS
// ----------------------------------------------------------------------------
#define TRIG1 19
#define ECHO1 21

#define TRIG2 5
#define ECHO2 18

#define FLOW_PIN 27
#define BUTTON1 32
#define BUTTON2 33

const float JUG1_HEIGHT_CM = 25.0;
const float JUG2_HEIGHT_CM = 25.0;
const float PULSES_PER_LITRE = 450.0;

const unsigned long DEBOUNCE_MS = 50;
const unsigned long TRANSMISSION_INTERVAL_MS = 10000;
const int HTTP_TIMEOUT_MS = 5000;

// ----------------------------------------------------------------------------
// 3. STATE VARIABLES
// ----------------------------------------------------------------------------
bool pump1On = false;
bool pump2On = false;
bool lastButton1Reading = HIGH;
bool lastButton2Reading = HIGH;
unsigned long lastButton1Change = 0;
unsigned long lastButton2Change = 0;

volatile unsigned long pulseCount = 0;
unsigned long previousFlowTime = 0;
unsigned long lastPrintTime = 0;
unsigned long lastSendTime = 0;

float flowRate = 0.0;
float totalLitres = 0.0;
float rainfallIntensity = 0.0;
float upstreamLevel = -1.0;
float downstreamLevel = -1.0;

void IRAM_ATTR countPulse() {
  pulseCount++;
}

float readDistance(int trigPin, int echoPin) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(3);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  unsigned long duration = pulseIn(echoPin, HIGH, 30000);
  if (duration == 0) {
    return -1.0;
  }
  return duration * 0.0343f / 2.0f;
}

void updateButtons() {
  unsigned long now = millis();
  bool button1Reading = digitalRead(BUTTON1);
  bool button2Reading = digitalRead(BUTTON2);

  if (button1Reading != lastButton1Reading) {
    lastButton1Change = now;
  }
  if ((now - lastButton1Change) > DEBOUNCE_MS) {
    static bool button1StableState = HIGH;
    if (button1Reading != button1StableState) {
      button1StableState = button1Reading;
      if (button1StableState == LOW) {
        pump1On = !pump1On;
      }
    }
  }
  lastButton1Reading = button1Reading;

  if (button2Reading != lastButton2Reading) {
    lastButton2Change = now;
  }
  if ((now - lastButton2Change) > DEBOUNCE_MS) {
    static bool button2StableState = HIGH;
    if (button2Reading != button2StableState) {
      button2StableState = button2Reading;
      if (button2StableState == LOW) {
        pump2On = !pump2On;
      }
    }
  }
  lastButton2Reading = button2Reading;
}

void sendToPython() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("Wi-Fi disconnected. Data not sent.");
    return;
  }
  if (upstreamLevel < 0 || downstreamLevel < 0) {
    Serial.println("Invalid water level reading. POST skipped.");
    return;
  }

  HTTPClient http;
  http.setTimeout(HTTP_TIMEOUT_MS);
  if (!http.begin(SERVER_URL)) {
    Serial.println("HTTP connection initialization failed.");
    return;
  }

  http.addHeader("Content-Type", "application/json");
  String json = "{";
  json += "\"rainfall_intensity\":" + String(rainfallIntensity, 2) + ",";
  json += "\"upstream_water_level\":" + String(upstreamLevel, 2) + ",";
  json += "\"downstream_water_level\":" + String(downstreamLevel, 2) + ",";
  json += "\"flow_rate\":" + String(flowRate, 2) + ",";
  json += "\"experiment_id\":\"" + String(EXPERIMENT_ID) + "\",";
  json += "\"device_id\":\"" + String(DEVICE_ID) + "\",";
  json += "\"is_simulated\":false";
  json += "}";

  int response = http.POST(json);
  Serial.print("FastAPI response code: ");
  Serial.println(response);
  if (response > 0) {
    Serial.println(http.getString());
  } else {
    Serial.print("HTTP error: ");
    Serial.println(http.errorToString(response));
  }
  http.end();
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  pinMode(TRIG1, OUTPUT);
  pinMode(ECHO1, INPUT);
  pinMode(TRIG2, OUTPUT);
  pinMode(ECHO2, INPUT);
  pinMode(BUTTON1, INPUT_PULLUP);
  pinMode(BUTTON2, INPUT_PULLUP);
  pinMode(FLOW_PIN, INPUT);
  attachInterrupt(digitalPinToInterrupt(FLOW_PIN), countPulse, FALLING);

  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWi-Fi connected!");
  Serial.println(WiFi.localIP());

  previousFlowTime = millis();
  lastPrintTime = millis();
}

void loop() {
  updateButtons();

  if (pump1On && pump2On) {
    rainfallIntensity = 10.0;
  } else if (pump1On || pump2On) {
    rainfallIntensity = 5.0;
  } else {
    rainfallIntensity = 0.0;
  }

  float distance1 = readDistance(TRIG1, ECHO1);
  delay(60);
  float distance2 = readDistance(TRIG2, ECHO2);

  upstreamLevel = (distance1 >= 0) ? max(0.0f, JUG1_HEIGHT_CM - distance1) : -1.0f;
  downstreamLevel = (distance2 >= 0) ? max(0.0f, JUG2_HEIGHT_CM - distance2) : -1.0f;

  unsigned long currentTime = millis();
  if (currentTime - lastPrintTime >= 1000) {
    noInterrupts();
    unsigned long pulses = pulseCount;
    pulseCount = 0;
    interrupts();

    float elapsedSeconds = (currentTime - previousFlowTime) / 1000.0f;
    float volume = pulses / PULSES_PER_LITRE;
    if (elapsedSeconds > 0) {
      totalLitres += volume;
      flowRate = (volume / elapsedSeconds) * 60.0f;
    }
    previousFlowTime = currentTime;
    lastPrintTime = currentTime;
  }

  if (millis() - lastSendTime >= TRANSMISSION_INTERVAL_MS) {
    lastSendTime = millis();
    sendToPython();
  }
}

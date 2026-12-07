# Model Training & Evaluation Report

> **WARNING — DEMONSTRATION ONLY:** Trained on SYNTHETIC / SIMULATED data for initial software verification. NOT validated on real physical hardware.

- **Generated (UTC):** `2026-12-07T10:30:01.116487+00:00`
- **Model Version:** `1.0.0`
- **Data Source:** `synthetic` (`DEMONSTRATION_ONLY`)
- **Split Counts (Experiments):** Train=16, Val=4, Test=4
- **Split Counts (Rows):** Train=2880, Val=720, Test=720

## Test Set Summary

### 1. Drainage Condition Classifier (`RandomForestClassifier`)
- Accuracy: `0.9847`
- Precision (macro): `0.9817`
- Recall (macro): `0.9896`
- F1 (macro): `0.9853`
- Normal False-Alarm Rate: `0.0`
- Blockage False-Alarm Rate: `0.0`

### 2. Blockage Severity Regressor (`RandomForestRegressor`)
- MAE: `0.8688` %
- RMSE: `2.2767` %
- R2: `0.9968`

### 3. Short-Term Flood Probability Classifier (`RandomForestClassifier`)
- Accuracy: `0.9764`
- Precision (macro): `0.9721`
- Recall (macro): `0.9625`
- F1 (macro): `0.9672`
- False-Alarm Rate: `0.0109`
- Mean Flood Lead Time: `13.5` min (detected early in 1/1 critical runs)

### 4. Anomaly Detector (`IsolationForest`, trained strictly on NORMAL rows)
- Normal False-Alarm Rate: `0.0053`
- Non-Normal Anomaly Rate: `0.9529`
- *Note: Anomaly flags indicate deviation from normal baseline, not necessarily blockage.*

### 5. Time-to-Critical Regressor (Optional)
- MAE: `0.8383` min
- RMSE: `1.4691` min
- R2: `0.9255`

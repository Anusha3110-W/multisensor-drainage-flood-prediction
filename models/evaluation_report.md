# Model Training & Evaluation Report

> **WARNING — DEMONSTRATION ONLY:** Trained on SYNTHETIC / SIMULATED data for initial software verification. NOT validated on real physical hardware.

- **Generated (UTC):** `2026-12-10T15:56:32.909428+00:00`
- **Model Version:** `1.0.0`
- **Data Source:** `synthetic` (`DEMONSTRATION_ONLY`)
- **Split Counts (Experiments):** Train=16, Val=4, Test=4
- **Split Counts (Rows):** Train=2880, Val=720, Test=720

## Test Set Summary

### 1. Drainage Condition Classifier (`RandomForestClassifier`)
- Accuracy: `0.7806`
- Precision (macro): `0.8307`
- Recall (macro): `0.8354`
- F1 (macro): `0.7967`
- Normal False-Alarm Rate: `0.0476`
- Blockage False-Alarm Rate: `0.0027`

### 2. Blockage Severity Regressor (`RandomForestRegressor`)
- MAE: `0.8478` %
- RMSE: `3.0558` %
- R2: `0.9942`

### 3. Short-Term Flood Probability Classifier (`RandomForestClassifier`)
- Accuracy: `0.8903`
- Precision (macro): `0.91`
- Recall (macro): `0.8903`
- F1 (macro): `0.8889`
- False-Alarm Rate: `0.0`
- Mean Flood Lead Time: `2.33` min (detected early in 2/2 critical runs)

### 4. Anomaly Detector (`IsolationForest`, trained strictly on NORMAL rows)
- Normal False-Alarm Rate: `0.0317`
- Non-Normal Anomaly Rate: `0.8286`
- *Note: Anomaly flags indicate deviation from normal baseline, not necessarily blockage.*

### 5. Time-to-Critical Regressor (Optional)
- MAE: `1.3756` min
- RMSE: `2.8844` min
- R2: `0.0694`

# Model Training & Evaluation Report

> **WARNING — DEMONSTRATION ONLY:** Trained on SYNTHETIC / SIMULATED data for initial software verification. NOT validated on real physical hardware.

- **Generated (UTC):** `2026-12-10T14:13:33.898426+00:00`
- **Model Version:** `1.0.0`
- **Data Source:** `synthetic` (`DEMONSTRATION_ONLY`)
- **Split Counts (Experiments):** Train=16, Val=4, Test=4
- **Split Counts (Rows):** Train=2880, Val=720, Test=720

## Test Set Summary

### 1. Drainage Condition Classifier (`RandomForestClassifier`)
- Accuracy: `0.7986`
- Precision (macro): `0.8397`
- Recall (macro): `0.8495`
- F1 (macro): `0.8125`
- Normal False-Alarm Rate: `0.0423`
- Blockage False-Alarm Rate: `0.0`

### 2. Blockage Severity Regressor (`RandomForestRegressor`)
- MAE: `0.7825` %
- RMSE: `3.099` %
- R2: `0.994`

### 3. Short-Term Flood Probability Classifier (`RandomForestClassifier`)
- Accuracy: `0.7778`
- Precision (macro): `0.803`
- Recall (macro): `0.8166`
- F1 (macro): `0.7772`
- False-Alarm Rate: `0.0297`
- Mean Flood Lead Time: `10.33` min (detected early in 3/3 critical runs)

### 4. Anomaly Detector (`IsolationForest`, trained strictly on NORMAL rows)
- Normal False-Alarm Rate: `0.0212`
- Non-Normal Anomaly Rate: `0.838`
- *Note: Anomaly flags indicate deviation from normal baseline, not necessarily blockage.*

### 5. Time-to-Critical Regressor (Optional)
- MAE: `2.5858` min
- RMSE: `4.3222` min
- R2: `0.6127`

# Multisensor Drainage Failure Diagnosis and Early Flood Prediction System

An academic IoT and classical Machine Learning project that monitors **rainfall intensity**, **upstream water level**, **downstream water level**, and **drainage flow rate** to distinguish normal drainage from **rainfall-induced accumulation** and **blockage-induced drainage failure**, estimate blockage severity, predict short-term flood probability, and issue early warnings.

> **Important Notice:** This project is built incrementally in 9 stages. During initial software development, synthetic data is used strictly for software testing and demonstration (**DEMONSTRATION MODE**), never as a substitute for real experimental sensor validation. Models trained on synthetic data are labeled `DEMONSTRATION_ONLY`.

---

## Project Progress

### Stage 1 — Project Architecture & Configuration
- `backend/config.py` — Centralized configuration loader powered by `python-dotenv`.
- `requirements.txt` — Python packages required across data processing, ML, FastAPI, Firebase, and testing (`pandas>=2.3.3,<3.0` pinned for stability on Windows).
- `.env.example` — Template of configurable thresholds, sensor bounds, file paths, and system modes.
- `.gitignore` — Excludes `.env`, Firebase service-account keys, ESP32 `secrets.h`, virtual environments, and generated datasets/models.

### Stage 2 — Dataset Generation & Shared Preprocessing
- `dataset/schema.py` — Defines the CSV contract (`timestamp`, `experiment_id`, `rainfall_intensity`, `upstream_water_level`, `downstream_water_level`, `flow_rate`, `drainage_condition`, `blockage_percentage`, `flood_within_horizon`, `time_to_critical`), schema validation, and offline future-outcome flood labeling.
- `dataset/generate_synthetic.py` — Physics-inspired simulator generating `NORMAL`, `RAINFALL_INDUCED`, and `BLOCKAGE_INDUCED` (`25%`, `50%`, `75%`, `100%`) runs, explicitly tagged `SIMULATED_DATA_NOT_REAL` with a `.metadata.json` warning file.
- `dataset/experimental/experimental_template.csv` — Reference header for your real laboratory/testbed CSV dataset.
- `dataset/loader.py` — Loads **either** `synthetic` or `experimental` data (never mixing them), and blocks simulated rows from being loaded in experimental mode.
- `backend/preprocessing.py` — Shared cleaning, range checks, duplicate removal, IQR outlier reporting, and **strictly causal** hydraulic feature engineering.

### Stage 3 — ML Model Training & Evaluation
- `training/split_utils.py` — Grouped train/validation/test splitting by `experiment_id` so readings from one experimental run never leak across splits.
- `training/evaluate.py` — Computes Accuracy, Precision, Recall, F1-score, Confusion Matrix, False-Alarm Rate, Regression MAE/RMSE/R², Flood Prediction Lead Time, and matplotlib plots (`models/plots/`).
- Separate model training scripts:
  - `training/train_condition_classifier.py` — `RandomForestClassifier` (`NORMAL` / `RAINFALL_INDUCED` / `BLOCKAGE_INDUCED`)
  - `training/train_blockage_regressor.py` — `RandomForestRegressor` (`0–100%` blockage severity)
  - `training/train_flood_classifier.py` — `RandomForestClassifier` (flood probability within configured horizon)
  - `training/train_anomaly_detector.py` — `IsolationForest` + `StandardScaler` trained strictly on `NORMAL` data (`NORMAL` / `ANOMALY`)
  - `training/train_time_to_critical.py` — Optional `RandomForestRegressor` trained only when sufficient finite `time_to_critical` labels exist
- `training/run_all_training.py` — Trains all models, saves Joblib bundles + `models/model_metadata.json`, and writes `models/evaluation_report.json` and `models/evaluation_report.md`.

### Stage 4 — Real-Time Prediction & Alert Engine
- `backend/predictor.py` — Thread-safe `DrainagePredictor` that loads Joblib models without crashing if absent (raises `ModelNotTrainedError` instead of faking ML with rules), maintains a causal rolling buffer per stream, computes identical features via `backend/preprocessing.py`, runs all ML models, and computes a safe trend-based `estimate_time_to_critical()` (handling falling/stable levels, insufficient history, and beyond-horizon values).
- `backend/alerts.py` — Combines ML predictions, trend estimates, and configured thresholds into `NORMAL`, `WARNING`, or `CRITICAL` alerts with human-readable reasons and actions.

---

## Setup & Execution (Windows PowerShell)

> **Windows Note:** Always invoke tools via `python -m ...` inside `(venv)` (e.g. `python -m pip`, `python -m pytest`) to avoid Windows Application Control blocking generated `.exe` wrappers in `venv\Scripts\`.

### 1. Enter Project & Activate Virtual Environment
```powershell
cd "D:\ACADS\SEM-3 EDI\multisensor-drainage-flood-prediction"
.\venv\Scripts\Activate.ps1
```

### 2. Generate Synthetic Data & Train Models (DEMONSTRATION ONLY)
```powershell
python -m dataset.generate_synthetic
python -m training.run_all_training
```
View the generated evaluation summary in `models/evaluation_report.md` and plots in `models/plots/`.

### 3. Run All Automated Tests (Stages 1–4)
```powershell
python -m pytest -v
```

### 4. Switching to Your Real Experimental Dataset Later
1. Record your physical testbed runs into a CSV matching `dataset/experimental/experimental_template.csv`.
2. Save it to `dataset/experimental/experimental_drainage_data.csv` (or update `EXPERIMENTAL_DATASET_PATH` in `.env`).
3. Set `DATA_SOURCE_MODE=experimental` in `.env` and re-run `python -m training.run_all_training --source experimental`.

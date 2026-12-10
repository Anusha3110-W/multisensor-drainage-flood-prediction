# Multisensor Drainage Failure Diagnosis and Early Flood Prediction System

An academic IoT and classical Machine Learning project that monitors **rainfall intensity**, **upstream water level**, **downstream water level**, and **drainage flow rate** to distinguish normal drainage from **rainfall-induced accumulation** and **blockage-induced drainage failure**, estimate blockage severity, predict short-term flood probability, and issue early warnings.

> **Important Notice:** This project is built incrementally in 9 stages. During initial software development, synthetic data is used strictly for software testing and demonstration (**DEMONSTRATION MODE**), never as a substitute for real experimental sensor validation. Models trained on synthetic data are labeled `DEMONSTRATION_ONLY`.

---

## Project Progress

### Stage 1 — Project Architecture & Configuration
- `backend/config.py`, `requirements.txt`, `.env.example`, `.gitignore`.

### Stage 2 — Dataset Generation & Shared Preprocessing
- `dataset/schema.py`, `dataset/generate_synthetic.py`, `dataset/loader.py`, `dataset/experimental/experimental_template.csv`.
- `backend/preprocessing.py` — Shared cleaning, range checks, duplicate removal, IQR outlier reporting, and **strictly causal** hydraulic feature engineering.

### Stage 3 — ML Model Training & Evaluation
- `training/split_utils.py`, `training/evaluate.py`, `training/train_*.py`, `training/run_all_training.py`.

### Stage 4 — Real-Time Prediction & Alert Engine
- `backend/predictor.py`, `backend/alerts.py`.

### Stage 5 — FastAPI Backend
- `backend/schemas.py`, `backend/storage.py`, `backend/app.py`.

### Stage 6 — Firebase Realtime Database Integration
- `firebase/client.py`, `firebase/database_schema.json`, `firebase/FIREBASE_SETUP.md`.

### Stage 7 — Frontend Monitoring Dashboard
- `frontend/index.html`, `frontend/styles.css`, `frontend/app.js` — Responsive Smart Drainage Monitoring Dashboard with:
  - Explicit `DEMO MODE` vs `HARDWARE MODE` top banner and backend/DB/model status chips
  - `NORMAL` / `WARNING` / `CRITICAL` alert hero panel and notification feed
  - Live telemetry cards, ML diagnosis, blockage severity gauge, flood probability, anomaly flag, and time-to-critical display
  - Three Chart.js live/historical graphs (Water Levels vs. Critical, Rainfall & Flow Rate, Blockage & Flood Probability)
  - Interactive `/api/simulate` demo controls and automatic 3-second polling

---

## Setup & Execution (Windows PowerShell)

> **Windows Note:** Always invoke tools via `python -m ...` inside `(venv)` (e.g. `python -m pip`, `python -m pytest`, `python -m uvicorn`) to avoid Windows Application Control blocking generated `.exe` wrappers in `venv\Scripts\`.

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

### 3. Run the FastAPI Server & Open the Dashboard
```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```
- **Dashboard:** `http://127.0.0.1:8000/`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`

### 4. Run All Automated Tests (Stages 1–7)
```powershell
python -m pytest -v
```

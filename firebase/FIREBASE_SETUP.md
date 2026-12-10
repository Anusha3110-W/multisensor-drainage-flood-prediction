# Firebase Realtime Database Setup & Security Guide

This guide explains how to connect the **Python FastAPI backend** to **Firebase Realtime Database (RTDB)**, or run safely in **Local Database / Mock Mode** without Firebase.

---

## 1. Local Database / Mock Mode (Zero Cloud Setup Required)

By default in `.env.example`:

```env
FIREBASE_ENABLED=false
FIREBASE_DATABASE_URL=
FIREBASE_CREDENTIALS_PATH=
```

When `FIREBASE_ENABLED=false` (or if Firebase credentials are missing or unreachable), `firebase/client.py` automatically operates in **LOCAL_FALLBACK** mode using `local_db.json`. You can test the entire project locally without creating a Firebase account first.

---

## 2. Setting Up Firebase Realtime Database (Optional Cloud Persistence)

1. Open the [Firebase Console](https://console.firebase.google.com/) and create a project (e.g., `smart-drainage-monitoring`).
2. In the left sidebar, go to **Build → Realtime Database** and click **Create Database**.
3. Choose a region and start in **Locked mode** (recommended—see Security Rules below).
4. Copy your **Database URL**, which looks like:
   `https://<your-project-id>-default-rtdb.firebaseio.com`
5. Generate a **Service Account Private Key** for the Python backend:
   - Go to **Project Settings (gear icon) → Service accounts**.
   - Click **Generate new private key** and download the `.json` file.
   - Save it locally as `firebase/serviceAccountKey.json` (this filename is already ignored by `.gitignore` so it will **not** be pushed to GitHub).
6. Update your local `.env` file:
   ```env
   FIREBASE_ENABLED=true
   FIREBASE_DATABASE_URL=https://<your-project-id>-default-rtdb.firebaseio.com
   FIREBASE_CREDENTIALS_PATH=firebase/serviceAccountKey.json
   ```

---

## 3. Database Structure

See `firebase/database_schema.json` for the complete node structure stored under `/drainage_monitoring`:
- `/drainage_monitoring/latest` — Latest reading, ML prediction, and alert snapshot.
- `/drainage_monitoring/readings` — Timestamped raw sensor readings + `SIMULATED`/`HARDWARE` origin tag.
- `/drainage_monitoring/predictions` — Condition, blockage %, flood probability, anomaly flag, and time-to-critical estimates.
- `/drainage_monitoring/alerts` — History of `WARNING` and `CRITICAL` alerts.
- `/drainage_monitoring/history_records` — Combined chronological records used by `/api/history`.

---

## 4. Security Rules & Credential Guidance

### Recommended Firebase RTDB Rules
Because **only the Python FastAPI backend** reads and writes to Firebase via the privileged Firebase Admin SDK, keep public client access **locked**:

```json
{
  "rules": {
    ".read": false,
    ".write": false
  }
}
```
*(Admin SDK authenticates with your service-account key and bypasses client rules safely on the server side, while blocking unauthorized browser or external access.)*

### Critical Credential Rules
1. **NEVER** place `serviceAccountKey.json`, Firebase private keys, or `.env` inside `frontend/` JavaScript or ESP32 `.ino` firmware.
2. **NEVER** commit `serviceAccountKey.json` or `.env` to GitHub. Verify `git status` never lists them before committing.
3. The ESP32 sends readings **only** to your FastAPI endpoint (`POST /api/sensor-data`), and the frontend reads data **only** from FastAPI (`GET /api/latest`, `/api/history`, `/api/prediction`, `/api/health`).

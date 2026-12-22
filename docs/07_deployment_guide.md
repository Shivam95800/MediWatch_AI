# 07 – Production Deployment Guide (Vercel + Render + MongoDB Atlas)

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use. Do NOT enter real patient data (PHI/PII) into a deployed demo.

## Architecture
- **Database:** MongoDB Atlas (Free M0 cluster) — stores patients, time-series `vitals`, predictions, anomalies, alerts, and optional users.
- **Backend API & WebSockets:** Render (Docker Web Service via [render.yaml](../render.yaml) + [backend/Dockerfile.prod](../backend/Dockerfile.prod)).
- **Frontend SPA:** Vercel (React + Vite via [frontend/vercel.json](../frontend/vercel.json)).
- **Model Artifacts (gitignored):** `ml/artifacts/` and `dl/artifacts/` remain out of Git; attach a persistent disk or fetch them from private object storage (R2/S3/Hugging Face Hub) at startup.

---

## Step 1 – Create MongoDB Atlas (Free M0)
1. Sign up / log in at https://www.mongodb.com/atlas and create a **Free M0** cluster.
2. Under **Database Access**, create a database user (e.g. `mediwatch_app`) with a strong generated password and `readWriteAnyDatabase` (or `readWrite` on `mediwatch_ai`).
3. Under **Network Access**, allow access from Render outbound IPs (or `0.0.0.0/0` strictly for an educational demo containing only fictional data).
4. Click **Connect → Drivers** and copy your `mongodb+srv://...` connection string (replace `<password>` and set DB name `mediwatch_ai`).

> **Do NOT commit `MONGO_URI` to Git.** Paste it only into Render's encrypted environment variables.

---

## Step 2 – Deploy Backend on Render
1. Log in at https://dashboard.render.com and click **New → Blueprint**.
2. Connect GitHub repository **`Shivam95800/MediWatch_AI`** (`main` branch). Render automatically detects [render.yaml](../render.yaml).
3. Set the required secret/env values when prompted:
   - `MONGO_URI` = your Atlas `mongodb+srv://...` connection string
   - `CORS_ORIGINS` = your Vercel URL (fill in after Step 3, e.g. `https://mediwatch-ai.vercel.app`, no trailing slash)
   - `ENABLE_AUTH` = `"true"` *(recommended for public internet demos!)* — Render auto-generates a strong `JWT_SECRET_KEY` via `generateValue: true`.
   - `ENABLE_SIMULATOR_API` = `"false"` *(keep disabled on public demos unless auth is enabled, to prevent spam streams)*
4. **RAM & Free-Tier Note:**
   - **Serving all 3 real models (CPU PyTorch + XGBoost + SHAP):** use a Render plan with **≥ 1 GB RAM** (`starter` or `standard`).
   - **512 MB Free Tier option:** pass Docker build arg `INSTALL_INFERENCE_DEPS=false` — the API boots cleanly and truthfully returns `503 model_not_available` for model calls until upgraded.
5. Wait for the build and confirm healthcheck passes at:
   ```text
   https://<your-render-service>.onrender.com/api/v1/health
   ```
   Expected JSON: `"status": "ok"`, `"database": "connected"`.

### Providing Gitignored Model Artifacts on Render
Option A — **Render Persistent Disk** (recommended for simplicity):
- Mount a 1 GB disk at `/artifacts` and upload `ml/artifacts/` → `/artifacts/ml/` and `dl/artifacts/` → `/artifacts/dl/` via Render Shell / SCP.
- Restart the service; confirm `GET /api/v1/models` reports `"status": "loaded"` for all 3 models.

Option B — **Private Object Storage (S3 / Cloudflare R2 / HF Hub)**:
- Store tarred versioned artifact bundles (`xgboost_outcome/v1.0.0`, `isolation_forest_vitals/v1.0.0`, `lstm_temporal/v1.0.0`) and download + verify `feature_schema.json` SHA-256 into `/artifacts` during a pre-start entrypoint script.

*(Until artifacts are placed in `/artifacts`, the backend truthfully serves `503 model_not_available` — never fake outputs.)*

---

## Step 3 – Deploy Frontend on Vercel
1. Log in at https://vercel.com and click **Add New → Project**.
2. Import **`Shivam95800/MediWatch_AI`**.
3. Configure project settings:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
4. Add Environment Variables:
   - `VITE_API_BASE_URL` = `https://<your-render-service>.onrender.com/api/v1`
   - `VITE_WS_BASE_URL` = `wss://<your-render-service>.onrender.com` *(note `wss://`, NOT `ws://`!)*
   - `VITE_ENABLE_SIMULATOR_CONTROLS` = `false` (or `true` if enabled on Render with auth)
5. Deploy! Once Vercel gives you `https://<your-app>.vercel.app`, go back to **Render → Environment** and update `CORS_ORIGINS` to that exact URL (redeploy/restart Render).

---

## Step 4 – Post-Deploy Verification Checklist
1. Check `https://<your-render-service>.onrender.com/api/v1/health` → `status: "ok"`, `database: "connected"`.
2. Check `https://<your-render-service>.onrender.com/api/v1/models` → `loaded` (if artifacts uploaded) or honest `unavailable`.
3. Open your Vercel URL:
   - Confirm persistent yellow medical disclaimer banner and `SIMULATED DATA` badge are visible.
   - Confirm `DB: connected` and `WS: connected` in the top bar.
4. Seed fictional demo patients (adjust URL if auth is enabled):
   ```powershell
   python scripts/seed_db.py --api-url https://<your-render-service>.onrender.com/api/v1
   ```
5. Stream a short simulated demo scenario:
   ```powershell
   python scripts/run_simulator.py --api-url https://<your-render-service>.onrender.com/api/v1 --patient-id <ID> --scenario gradual_deterioration --interval 2 --steps 30 --seed 42
   ```

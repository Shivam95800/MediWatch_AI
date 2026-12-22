# MediWatch AI

**Real-Time Patient Health Monitoring and Early Warning System**

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## Current Status
**All 11 Phases Complete (End-to-End Portfolio Prototype, Hardened & Documented).**
- **Phases 1–3:** Docker Compose/CI, Backend Core + Patient CRUD, Labelled Simulator (`data_source="simulated"`), Vitals API + WebSockets.
- **Phases 4–7:** Open-Access Data Pipeline (Challenge 2012 Set A + eICU-CRD Demo), Logistic Regression + XGBoost + SHAP, Isolation Forest anomaly detection, PyTorch LSTM temporal model — all strictly decoupled with SHA-256 artifact contracts and `503 model_not_available` fail-safe serving.
- **Phases 8–10:** Multi-source Alert Engine (cooldown, escalation bypass, ack/resolve, `/ws/alerts`), React + Vite + Plotly Dashboard (`SIMULATED` badge + persistent disclaimer), History & Reports with CSV/JSON exports.
- **Phase 11:** Security headers, rate limiting (`429`), tightened CORS, CSV formula-injection neutralization, fuzz/integration tests, `seed_db.py`, `train_all.py`, [Demo Walkthrough](docs/05_demo_walkthrough.md), and [Security Review](docs/06_security_review.md).

### Real Held-Out Test Results (`PhysioNet/CinC Challenge 2012 – Set A`, `n=600` Test Patients)
All three models were trained on the exact same stratified patient-level split (`Train: 2,800`, `Val: 600`, `Test: 600`, mortality prevalence `13.85%`) using **serving-aligned vitals only** (no lab-only features). Complete model cards live in [`docs/model_cards/`](docs/model_cards/).

| Model | Version | AUROC | AUPRC | Brier | F2 @ Val Threshold | CPU Latency (median) |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression (baseline) | `v1.0.0` | `0.7418` | `0.2934` | `0.2077` | `0.5285` | — |
| **XGBoost (`xgboost_outcome`)** | `v1.0.0` | **`0.7677`** | **`0.3143`** | **`0.1717`** | **`0.5373`** | `0.288 ms` |
| PyTorch LSTM (`lstm_temporal`) | `v1.0.0` | `0.7132` | `0.2931` | `0.2544` | `0.5233` | `0.347 ms` |

- **Isolation Forest (`isolation_forest_vitals`, `v1.0.0`, `contamination=0.02`):** Trained on surviving normal-range Challenge 2012 Set A hourly windows (fallback while `eICU-CRD Demo` download throttled). Test normal false-alarm rate: `0.0` (`n=66`), out-of-range detection rate: `0.1054` (`n=27,526`, largely reflecting high `SaO2`/`RR` missingness — documented honestly in the model card).
- **SHAP Explainability:** Real global SHAP summary plot saved to `ml/artifacts/xgboost_outcome/v1.0.0/reports/shap_summary.png` (top drivers recorded in the model card) and live local top-5 `shap_tree` contributors served by `XGBoostPredictor`.

### Quick Start & Deployment
- Local demo guide: [05 – Demo Walkthrough](docs/05_demo_walkthrough.md)
- Cloud deployment (Vercel + Render + MongoDB Atlas): [07 – Deployment Guide](docs/07_deployment_guide.md)

Run `docker compose up --build` once Docker Desktop is installed and running:
- Frontend setup shell: `http://localhost:5173`
- Backend health probe: `http://localhost:8000/api/v1/health`
- API docs (Swagger): `http://localhost:8000/docs`
- MongoDB: `localhost:27017` (named volume `mongo_data` outside OneDrive)

## Documentation
- [01 – Requirements Analysis](docs/01_requirements_analysis.md)
- [02 – System Architecture](docs/02_architecture.md)
- [03 – Data & ML/DL Plan](docs/03_data_and_ml_plan.md)
- [04 – Development Plan](docs/04_development_plan.md)
- [Model Card Template](docs/model_cards/TEMPLATE.md)
- [Medical & Safety Disclaimer](DISCLAIMER.md)

## Tech Stack
- **Frontend:** React.js (Vite), Plotly (`react-plotly.js`)
- **Backend:** Python FastAPI (async), Pydantic v2, native WebSockets
- **Database:** MongoDB (Motor async driver, time-series collection for vitals)
- **Classical ML & Anomaly Detection:** Scikit-learn, XGBoost, Isolation Forest, SHAP
- **Deep Learning:** PyTorch (LSTM)

## Core Principles
1. **No Fake AI:** Every prediction must come from a real trained artifact loaded from disk; missing artifacts return HTTP `503 model_not_available`.
2. **Explicit Provenance:** All simulated vitals carry `data_source="simulated"` and a visible `SIMULATED` badge in the UI and reports.
3. **Open-Access Datasets Only:** Verified public datasets (`PhysioNet/CinC Challenge 2012`, `eICU-CRD Demo`), never credentialed data unless explicitly confirmed.
4. **Strict Separation:** `backend/`, `ml/`, `dl/`, and `frontend/` maintain independent folders and dependency files.

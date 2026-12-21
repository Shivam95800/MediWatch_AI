# 05 – Demo Walkthrough Script: MediWatch AI

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Prerequisites
- Docker Desktop installed and running (with WSL 2 backend on Windows).
- Optional (for real model inference): internet access to download open-access PhysioNet datasets.

## 2. Start the Full Stack
```powershell
docker compose up --build
```
Check health endpoints:
- Backend health: http://localhost:8000/api/v1/health
- Swagger API docs: http://localhost:8000/docs
- Model registry status: http://localhost:8000/api/v1/models
- React dashboard: http://localhost:5173

*(Verify the persistent yellow disclaimer banner and purple `SIMULATED DATA` badge are visible on every page.)*

## 3. (Optional) Download Real Datasets & Train Real Models
Without training, all three models honestly display `unavailable` and return HTTP `503 model_not_available` — never fake scores.
```powershell
python ml/src/data/download.py --dataset all
python scripts/train_all.py
```
Then restart the backend container so it loads the SHA-256-verified artifact bundles read-only:
```powershell
docker compose restart backend
```
Completed model cards appear automatically in `docs/model_cards/`.

## 4. Seed Fictional Demo Patients
```powershell
python scripts/seed_db.py --api-url http://localhost:8000/api/v1
```
Copy the printed `id` values for `DEMO-0001`, `DEMO-0002`, and `DEMO-0003`.

## 5. Run Live Simulated Vitals Scenarios
Open separate terminals for each scenario (every record is tagged `data_source="simulated"`):
```powershell
# Stable patient
python scripts/run_simulator.py --patient-id <ID_1> --scenario stable --interval 2 --steps 60 --seed 1

# Gradual deterioration (triggers warning -> critical escalation!)
python scripts/run_simulator.py --patient-id <ID_2> --scenario gradual_deterioration --interval 2 --steps 60 --seed 2

# Sudden acute event at tick 20
python scripts/run_simulator.py --patient-id <ID_3> --scenario sudden_event --interval 2 --steps 60 --seed 3
```

## 6. Walkthrough Tour in the UI
1. **Dashboard:** Review active patients, DB/WS status badges, model registry cards (`loaded` vs `unavailable`), and live open-alert counter.
2. **Patients:** Search/filter, register or edit a fictional patient, and test validation (e.g., age > 130 or duplicate code → `409`).
3. **Live Monitor (`PatientDetail`):** Open `DEMO-0002`, watch real-time Plotly charts stream left-to-right, and click **XGBoost Risk**, **LSTM Temporal**, or **Check Anomaly**:
   - If artifacts exist → shows real score, version, risk band/anomaly flag.
   - If artifacts are missing → truthfully displays `503 model_not_available`.
   - If fewer than 6 readings exist for LSTM → truthfully displays `422 insufficient_window`.
4. **Alerts:** Observe cooldown deduplication (`×N` badge), `warning → critical` immediate escalation, **Acknowledge**, and **Resolve**.
5. **Reports:** Select `DEMO-0002`, click **Generate Report**, review statistics (`min`/`mean`/`p95`/`max`), Plotly charts, and download **Export CSV** / **Export JSON** (both stamped with `SIMULATED` and the disclaimer).

## 7. Run Automated Verification Inside Docker
```powershell
docker compose exec backend pytest -v
docker compose exec frontend npm test
docker compose exec frontend npm run lint
docker compose exec frontend npm run build
```

## 8. Troubleshooting (Windows / OneDrive)
- MongoDB uses the named Docker volume `mongo_data` outside OneDrive to avoid file-locking errors.
- If `VITE_*` changes in `.env`, rebuild or restart the frontend container (`docker compose restart frontend`).
- Raw/processed data in `ml/data/` and trained binaries in `ml/artifacts/` / `dl/artifacts/` remain gitignored.

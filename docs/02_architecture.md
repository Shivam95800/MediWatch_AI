# 02 – System Architecture: MediWatch AI

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. High-Level Component Architecture

MediWatch AI is split into **four decoupled top-level components** plus MongoDB:
1. **`ml/` & `dl/` (Offline Training Packages):** Read open-access datasets, build reproducible pipelines, train/evaluate models, and export versioned model artifact bundles (serialized model + preprocessing pipeline + `feature_schema.json` + `metadata.json` + model card).
2. **`backend/` (FastAPI Async Service):** Manages patients, validates incoming vitals, runs **read-only inference** against loaded artifacts, evaluates alert rules, persists records to MongoDB, and pushes real-time events over WebSockets. Also houses the standalone **labelled vitals simulator** (`app/simulator/`).
3. **MongoDB (Data & Time-Series Store):** Persists patient metadata, time-series vitals, predictions, anomaly events, alerts, optional users, and model registry records.
4. **`frontend/` (React + Vite + Plotly):** Displays patient CRUD, live multi-vital streaming charts, risk/anomaly readouts, alert panels with acknowledgement, history/reports, and persistent `SIMULATED` / disclaimer indicators.

```mermaid
flowchart TB
    subgraph Offline["Offline ML / DL Packages (strictly separate)"]
        ML["ml/ (Scikit-learn, XGBoost, Isolation Forest)"]
        DL["dl/ (PyTorch LSTM)"]
        REG[("Versioned Artifacts + Model Cards\n(model + scaler + feature_schema + metadata)")]
        ML --> REG
        DL --> REG
    end

    subgraph Runtime["Runtime System"]
        SIM["Vitals Simulator\n(data_source = 'simulated')"]
        FE["Frontend (React + Vite + Plotly)\nSIMULATED Badge & Disclaimer"]
        subgraph BE["Backend (FastAPI Async)"]
            API["REST API v1\n(Pydantic v2 Validation)"]
            WS["WebSocket Manager\n(Live Channels)"]
            SVC["Services\n(Patient, Vitals, Alert, Inference, Report)"]
            INF["Inference Layer\n(Artifact Loader + Predictors)"]
            API --> SVC
            SVC --> WS
            SVC --> INF
        end
        DB[("MongoDB\n(Motor Async Driver)")]
    end

    REG -.->|"Read-only load at startup\n(503 if missing)"| INF
    SIM -->|"POST /api/v1/vitals\n(simulated vitals)"| API
    FE <-->|"REST (JSON)"| API
    WS -->|"Live stream (JSON)"| FE
    SVC <-->|"Async queries / writes"| DB
```

---

## 2. Real-Time Data Flow

Every simulated vital tick flows through validation, persistence, multi-model inference (if artifacts are loaded), alert evaluation, and WebSocket broadcast:

```mermaid
sequenceDiagram
    autonumber
    participant Sim as Vitals Simulator
    participant API as FastAPI /api/v1/vitals
    participant Val as Pydantic v2 Validator
    participant DB as MongoDB (Motor)
    participant Inf as Inference Layer
    participant Alert as Alert Engine
    participant WS as WebSocket Manager
    participant UI as React + Plotly UI

    Sim->>API: Vital reading + data_source="simulated"
    API->>Val: Check types & physiological bounds
    alt Invalid payload
        Val-->>Sim: 422 Validation Error (uniform envelope)
    else Valid payload
        Val->>DB: Insert into vitals (time-series)
        Val->>DB: Fetch recent rolling window (for LSTM / features)
        Val->>Inf: Run loaded predictors (XGB, IsoForest, LSTM)
        Note over Inf: If artifact missing, record status="unavailable"<br/>(never emit fake/default numeric score)
        Inf->>DB: Store predictions & anomalies (with model_version)
        Inf->>Alert: Evaluate rule thresholds + anomaly + model risk
        Alert->>Alert: Apply cooldown / deduplication check
        opt New or escalated alert
            Alert->>DB: Insert alert document
        end
        Alert->>WS: Publish vitals + predictions + anomaly + alert event
        WS-->>UI: Push JSON frame to subscribed client(s)
        API-->>Sim: 201 Created (saved reading + inference status)
    end
```

---

## 3. ML / DL Training-to-Serving Pipeline

Strict boundary: **no training logic exists in `backend/`**, and **no database/FastAPI imports exist in `ml/` or `dl/`**. The contract between training and serving is a self-describing artifact bundle.

```mermaid
flowchart LR
    A["Public Dataset\n(Open Access, Verified License)"] --> B["Download & Checksum\n(ml/data/raw/)"]
    B --> C["Validate & Clean\n(ml/data/interim/)"]
    C --> D["Patient-Level Split\n(train / val / test)"]
    D --> E["Fit Scalers / Imputers\n(TRAIN split ONLY)"]
    E --> F["Train Offline\n(XGB / LogReg / IsoForest / LSTM)"]
    F --> G["Evaluate on Held-Out Test\n(AUROC, AUPRC, Calibration, SHAP)"]
    G --> H["Export Artifact Bundle\nmodel + preproc + feature_schema.json\n+ metadata.json + model_card.md"]
    H --> I["Register Version in\nmodel_registry (MongoDB / manifest)"]
    I --> J["Backend Artifact Loader\n(validates schema & hash at startup)"]
    J --> K{"Artifact Valid?"}
    K -- Yes --> L["Serve Real Predictions\n(tagged with model_version)"]
    K -- No / Missing --> M["HTTP 503 model_not_available\n(never fake outputs)"]
```

### Artifact Bundle Contract (per model version)
Each saved version directory (e.g., `ml/artifacts/xgboost/v1.0.0/` or `dl/artifacts/lstm/v1.0.0/`) contains:
- Model weights/binary (`model.joblib` or `model.pt` / `model.json`).
- Fitted preprocessor (`preprocessor.joblib` — imputer, scaler fitted strictly on train split).
- `feature_schema.json` — ordered feature names, units, expected ranges, window length/step size, and schema hash.
- `metadata.json` — `model_name`, `version`, `framework`, `training_dataset`, `dataset_version`, `git_commit` (if available), `trained_at`, `metrics` (test AUROC, AUPRC, Brier), `alert_threshold`, `is_active`.
- Matching model card copied or linked in `docs/model_cards/<model>_<version>.md`.

---

## 4. Key Architectural Decisions & Justifications

| Decision | Justification | Trade-off |
|---|---|---|
| **FastAPI (async) + Motor** | Non-blocking I/O handles simultaneous REST ingestion, MongoDB writes, and persistent WebSocket streams cleanly in one lightweight Python runtime, with Pydantic v2 schema validation and automatic OpenAPI docs. | CPU-bound inference (PyTorch/XGBoost) should run in a bounded threadpool (`anyio.to_thread` / `run_in_executor`) so the event loop is not blocked. |
| **MongoDB Time-Series Collection (`vitals`)** | Native time-series collections optimize storage compression and time-range queries (`patient_id` + `timestamp`), while flexible JSON documents naturally store per-model feature snapshots, SHAP payloads, and `data_source` tags. | Less rigid relational joins than PostgreSQL; handled cleanly by denormalizing `patient_id` and `model_version` on child records. |
| **WebSocket Channel Design** | Two focused channels avoid broadcasting unnecessary data: (1) `/ws/patients/{patient_id}` for high-frequency detail view (single patient vitals + predictions + anomalies), and (2) `/ws/alerts` (or `/ws/dashboard`) for lightweight fleet-wide status and alert push. | Clients must handle reconnection with exponential backoff and refetch missed snapshots via REST on reconnect. |
| **Rolling Window Size for LSTM** | Depends on dataset cadence. For **Challenge 2012** (hourly resampled over first 48h): **window = 12–24 hourly steps** (with masking/pad flag for early stay hours). For **eICU-CRD Demo** (5-min `vitalPeriodic`): **window = 24–36 steps (2–3 hours)** captures acute hemodynamic/respiratory drift without exceeding short-stay records or blowing up CPU latency. Final choice verified during Phase 4 EDA and Phase 7 ablation. | Longer windows capture slower trends but require longer warm-up before the first LSTM prediction is ready; UI must show *"warming up (N/W readings)"* rather than fabricating predictions. |
| **XGBoost vs. Isolation Forest vs. LSTM Roles** | Each solves a distinct problem: **XGBoost** (supervised tabular) predicts outcome/deterioration risk from engineered window summary statistics (min, max, slope, last, delta, static demographics) with SHAP explanations. **Isolation Forest** (unsupervised) flags *novel/out-of-pattern multivariate combinations* without needing rare-event labels (good for sudden weird sensor patterns or rare states). **LSTM** (supervised sequential) learns temporal *order and trajectory* directly from ordered vital sequences. | Three separate artifacts mean more versioning/validation surface; mitigated by a uniform `BasePredictor` interface and `model_registry` tracking. |
| **Strict `data_source = "simulated"` Tagging** | Prevents any viewer, recruiter, or evaluator from mistaking synthetic demo vitals for real patient telemetry. Enforced at Pydantic schema level and propagated into MongoDB, WebSocket frames, reports, and UI badges. | Slightly more verbose payloads; non-negotiable for honesty and safety. |
| **Fail-Loud `503` on Missing Artifacts** | Guarantees the "No Fake AI" rule structurally. Running the app in Phase 2–4 works cleanly for patients/vitals/streaming while explicitly showing models as `unavailable`. | Frontend must gracefully render *"Model Not Available"* states instead of empty/broken charts. |

---

## 5. REST API Contracts (Design Table Only)

All endpoints return a consistent error envelope on failure:
`{ "error": { "code": "<MACHINE_CODE>", "message": "<Human explanation>", "details": {...}, "request_id": "<uuid>" } }`

| Method | Endpoint | Purpose | Request Body / Params | Response / Notes |
|---|---|---|---|---|
| `GET` | `/api/v1/health` | Liveness & DB readiness check | None | Status of API, MongoDB ping, disclaimer text |
| `GET` | `/api/v1/models` | List registered & loaded model artifacts | None | Model name, version, status (`loaded` / `unavailable` / `error`), dataset, metrics summary |
| `POST` | `/api/v1/patients` | Register a new patient | Demographics (external/MRN code, name alias, age, sex, ward/bed, contact) | `201 Created` with created patient document |
| `GET` | `/api/v1/patients` | List patients | `?status=active&ward=...&page=1&limit=20&q=...` | Paginated patient list + total count |
| `GET` | `/api/v1/patients/{patient_id}` | Get patient details | Path: `patient_id` | Patient record + latest vital summary + active alert count |
| `PATCH` | `/api/v1/patients/{patient_id}` | Update patient metadata | Partial demographic fields | Updated patient document |
| `DELETE` | `/api/v1/patients/{patient_id}` | Soft-delete / archive patient | Path: `patient_id` | `200 OK` (archives by default to preserve history) |
| `POST` | `/api/v1/vitals` | Ingest a single vital reading | `patient_id`, `timestamp`, vitals (`hr`, `spo2`, `temp_c`, `rr`, `sys_bp`, `dias_bp`), `data_source` (`"simulated"` / `"manual"`) | `201 Created`; validates physiological bounds; triggers inference + alert evaluation |
| `POST` | `/api/v1/vitals/batch` | Ingest multiple readings (backfill/replay) | List of validated vital readings (max batch size) | `201 Created` summary (`accepted`, `rejected`) |
| `GET` | `/api/v1/patients/{patient_id}/vitals` | Query historical vitals | `?from=...&to=...&limit=500&downsample=...` | Ordered time-series list with `data_source` |
| `GET` | `/api/v1/patients/{patient_id}/predictions` | Historical ML/DL predictions | `?model=xgboost|lstm&from=...&to=...&limit=100` | `200 OK` predictions, or `503 model_not_available` if requested model unloaded |
| `POST` | `/api/v1/patients/{patient_id}/predict` | Trigger on-demand inference from latest window | Optional `?models=xgboost,lstm,isolation_forest` | Returns per-model result or explicit `unavailable` / `insufficient_window` status |
| `GET` | `/api/v1/patients/{patient_id}/anomalies` | Historical anomaly scores & flags | `?from=...&to=...&only_flagged=false` | `200 OK` or `503 model_not_available` |
| `GET` | `/api/v1/alerts` | List alerts across patients | `?patient_id=...&severity=...&status=open|acked|resolved&limit=100` | Paginated alert records |
| `POST` | `/api/v1/alerts/{alert_id}/acknowledge` | Acknowledge an open alert | `acknowledged_by`, optional `note` | `200 OK` updated alert with `acked_at` |
| `POST` | `/api/v1/alerts/{alert_id}/resolve` | Manually resolve an alert | `resolved_by`, optional `note` | `200 OK` updated alert with `resolved_at` |
| `GET` | `/api/v1/reports/patients/{patient_id}/summary` | Aggregated patient report (JSON) | `?from=...&to=...` | Vital stats (min/mean/max/p95), risk trend, anomalies, alerts, `SIMULATED` banner + disclaimer |
| `GET` | `/api/v1/reports/patients/{patient_id}/export` | Downloadable report | `?from=...&to=...&format=csv|json` | Streaming file download with disclaimer header |
| `POST` | `/api/v1/simulator/control` *(optional)* | Start/stop/switch scenario for demo UI | `patient_id`, `scenario` (`stable`/`gradual`/`sudden`), `action` | Strictly disabled unless `ENABLE_SIMULATOR_API=true` |

---

## 6. WebSocket Message Contracts (Design Table Only)

All WebSocket frames share a common JSON envelope:
`{ "event": "<event_type>", "timestamp": "<ISO-8601 UTC>", "data_source": "simulated", "disclaimer": "Educational/research prototype...", "payload": { ... } }`

| Channel | Direction | Event Type | Payload Summary |
|---|---|---|---|
| `/ws/patients/{patient_id}` | Server → Client | `snapshot` | Initial state on connect: latest N vitals, latest predictions/model statuses, open alerts |
| `/ws/patients/{patient_id}` | Server → Client | `vital_reading` | Single validated vital reading + physiological flags |
| `/ws/patients/{patient_id}` | Server → Client | `prediction_update` | Model name, version, risk score, label/tier, SHAP top features — or `status: "unavailable" | "insufficient_window"` |
| `/ws/patients/{patient_id}` | Server → Client | `anomaly_update` | Anomaly score, `is_anomaly` bool, threshold, model version — or `status: "unavailable"` |
| `/ws/patients/{patient_id}` | Server → Client | `alert_created` / `alert_updated` | Alert document (id, severity, source, message, status) |
| `/ws/patients/{patient_id}` | Bidirectional | `ping` / `pong` | Heartbeat keep-alive (e.g., every 20–30 s) |
| `/ws/alerts` | Server → Client | `alert_created` / `alert_updated` | Fleet-wide alert notifications & acknowledgements |
| `/ws/dashboard` | Server → Client | `patient_heartbeat` | Lightweight latest vital summary + risk tier + open alert count per active patient |

---

## 7. MongoDB Collections, Indexes & Sample Documents

### 7.1 `patients`
- **Indexes:**
  - Unique: `{ patient_code: 1 }`
  - Query: `{ status: 1, ward: 1, created_at: -1 }`
- **Sample Document:**
```json
{
  "_id": "ObjectId('...')",
  "patient_code": "DEMO-0001",
  "full_name": "Alex Morgan (Fictional)",
  "age": 64,
  "sex": "F",
  "ward": "Demo-ICU-A",
  "bed": "Bed-04",
  "contact": { "name": "Demo Contact", "phone": "000-000-0000" },
  "baseline_notes": "Synthetic demo patient record",
  "status": "active",
  "is_synthetic": true,
  "created_at": "2026-12-20T18:00:00Z",
  "updated_at": "2026-12-20T18:00:00Z"
}
```

### 7.2 `vitals` *(MongoDB Time-Series Collection)*
- **Collection Options:** `timeField: "timestamp"`, `metaField: "metadata"`, `granularity: "seconds"`
- **Indexes:**
  - `{ "metadata.patient_id": 1, timestamp: -1 }`
  - Optional TTL index (configurable for demo retention, e.g., 30 days)
- **Sample Document:**
```json
{
  "timestamp": "2026-12-20T18:05:10Z",
  "metadata": {
    "patient_id": "6765ab...",
    "patient_code": "DEMO-0001",
    "data_source": "simulated",
    "scenario": "gradual_deterioration"
  },
  "hr": 108.0,
  "spo2": 93.2,
  "temp_c": 38.4,
  "rr": 24.0,
  "sys_bp": 94.0,
  "dias_bp": 58.0,
  "map_mmhg": 70.0,
  "missing_fields": []
}
```

### 7.3 `predictions`
- **Indexes:**
  - `{ patient_id: 1, model_name: 1, timestamp: -1 }`
  - `{ model_name: 1, model_version: 1, timestamp: -1 }`
- **Sample Document:**
```json
{
  "_id": "ObjectId('...')",
  "patient_id": "6765ab...",
  "timestamp": "2026-12-20T18:05:10Z",
  "data_source": "simulated",
  "model_name": "xgboost_outcome",
  "model_version": "v1.0.0",
  "window_start": "2026-12-20T17:05:10Z",
  "window_end": "2026-12-20T18:05:10Z",
  "risk_score": 0.68,
  "risk_band": "elevated",
  "threshold_used": 0.45,
  "explanation": {
    "method": "shap_tree",
    "top_contributors": [
      { "feature": "spo2_min_window", "value": 93.2, "impact": 0.21 },
      { "feature": "rr_last", "value": 24.0, "impact": 0.14 }
    ]
  },
  "disclaimer": "Educational/research prototype. Not a medical device. Not for clinical use."
}
```
*(Note: sample numeric values above illustrate schema structure only, not real model output.)*

### 7.4 `anomalies`
- **Indexes:**
  - `{ patient_id: 1, timestamp: -1 }`
  - `{ is_anomaly: 1, timestamp: -1 }`
- **Sample Document:**
```json
{
  "_id": "ObjectId('...')",
  "patient_id": "6765ab...",
  "timestamp": "2026-12-20T18:05:10Z",
  "data_source": "simulated",
  "model_name": "isolation_forest_vitals",
  "model_version": "v1.0.0",
  "anomaly_score": -0.18,
  "is_anomaly": true,
  "decision_threshold": -0.05,
  "contributing_vitals": ["spo2", "rr", "hr"]
}
```

### 7.5 `alerts`
- **Indexes:**
  - `{ status: 1, severity: 1, triggered_at: -1 }`
  - `{ patient_id: 1, dedupe_key: 1, triggered_at: -1 }` (supports fast cooldown lookup)
- **Sample Document:**
```json
{
  "_id": "ObjectId('...')",
  "patient_id": "6765ab...",
  "patient_code": "DEMO-0001",
  "data_source": "simulated",
  "dedupe_key": "DEMO-0001:rule:spo2_low:warning",
  "source_type": "rule",
  "rule_or_model": "spo2_warning_threshold",
  "severity": "warning",
  "message": "Simulated SpO2 dropped to 93.2% (warning threshold < 94%).",
  "trigger_value": 93.2,
  "threshold": 94.0,
  "status": "open",
  "occurrence_count": 1,
  "triggered_at": "2026-12-20T18:05:10Z",
  "last_seen_at": "2026-12-20T18:05:10Z",
  "acknowledged_by": null,
  "acknowledged_at": null,
  "resolved_at": null
}
```

### 7.6 `users` *(Optional – if auth enabled)*
- **Indexes:** Unique `{ email: 1 }`; `{ role: 1 }`
- **Sample Document:**
```json
{
  "_id": "ObjectId('...')",
  "email": "demo.viewer@example.local",
  "password_hash": "<argon2/bcrypt hash>",
  "role": "viewer",
  "is_active": true,
  "created_at": "2026-12-20T18:00:00Z"
}
```

### 7.7 `model_registry`
- **Indexes:**
  - Unique: `{ model_name: 1, version: 1 }`
  - Query: `{ model_name: 1, is_active: 1 }`
- **Sample Document:**
```json
{
  "_id": "ObjectId('...')",
  "model_name": "xgboost_outcome",
  "version": "v1.0.0",
  "task": "mortality_risk_proxy",
  "framework": "xgboost",
  "artifact_path": "ml/artifacts/xgboost/v1.0.0",
  "feature_schema_sha256": "<sha256>",
  "training_dataset": "PhysioNet/CinC Challenge 2012 (Set A)",
  "metrics": { "auroc": null, "auprc": null, "brier": null },
  "alert_threshold": null,
  "is_active": false,
  "registered_at": "2026-12-20T18:00:00Z"
}
```
*(Note: metrics remain `null` until Phase 5 actually trains and evaluates the real artifact.)*

---

## 8. Alert Logic Design

### 8.1 Multi-Source Alert Triggers
Alerts can originate from **three transparent, distinguishable sources** (`source_type`):

1. **Rule-Based Thresholds (`rule`)** *(educational reference ranges loosely inspired by NEWS2-style physiological bands; NOT clinical advice)*:
   | Vital | Warning Band | Critical Band |
   |---|---|---|
   | Heart Rate (bpm) | `< 50` or `100–130` | `< 40` or `> 130` |
   | SpO₂ (%) | `92–94` | `< 92` |
   | Temperature (°C) | `35.1–36.0` or `38.1–39.0` | `≤ 35.0` or `> 39.0` |
   | Respiratory Rate (/min) | `9–11` or `21–24` | `≤ 8` or `≥ 25` |
   | Systolic BP (mmHg) | `91–100` or `180–219` | `≤ 90` or `≥ 220` |
   | Diastolic BP (mmHg) | `< 50` or `105–119` | `< 40` or `≥ 120` |

2. **Anomaly-Based Triggers (`anomaly`)** *(only active when Isolation Forest artifact is loaded)*:
   - `warning`: `anomaly_score < threshold_warn` (single window flagged).
   - `critical`: sustained anomaly (`≥ 2` consecutive flagged windows) OR extreme tail score `< threshold_crit`.

3. **Model Risk Triggers (`model_risk`)** *(only active when XGBoost / LSTM artifact is loaded)*:
   - `info`: risk score crosses lower watch threshold (selected from validation precision/recall curve).
   - `warning`: risk score crosses medium alert threshold.
   - `critical`: risk score crosses high threshold **or** jumps sharply (`Δrisk ≥ +0.20`) across consecutive windows.

### 8.2 Deduplication, Cooldown & Escalation
- Every candidate alert computes a `dedupe_key = "{patient_code}:{source_type}:{rule_or_model}:{severity}"`.
- **Cooldown Window:** Configurable (default `120 s` for `warning`, `60 s` for `critical`, `300 s` for `info`). Repeated triggers sharing the same open `dedupe_key` within cooldown increment `occurrence_count` and update `last_seen_at` instead of creating duplicate rows/toasts.
- **Escalation Bypass:** If a condition escalates from `warning` → `critical`, cooldown is **bypassed immediately** and a new `critical` alert is emitted.

### 8.3 Acknowledgement & Resolution Lifecycle
```text
open  ──(acknowledge)──►  acknowledged  ──(vitals normalize / manual resolve)──►  resolved
  │                                                                                  ▲
  └────────────(auto-resolve after N normal readings or manual resolve)──────────────┘
```
- **Acknowledging** records `acknowledged_by`, `acknowledged_at`, and optional `note`; it silences active blinking in the UI while keeping history intact.
- **Auto-resolution** (optional, configurable) marks an alert `resolved` only after `N` consecutive normal readings (e.g., 5 readings) to prevent flapping.

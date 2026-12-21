# 01 – Requirements Analysis: MediWatch AI

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Project Overview

**MediWatch AI – Real-Time Patient Health Monitoring and Early Warning System** is an educational, portfolio-grade full-stack analytics application demonstrating how real-time physiological streaming, classical machine learning, deep learning sequence modeling, unsupervised anomaly detection, and modern web engineering fit together in a single auditable system.

The system ingests **simulated** multi-parameter patient vitals, persists them in a time-series database, evaluates them through **real, offline-trained ML/DL artifacts** (never hardcoded or randomized outputs), flags potential anomalies and rule-based threshold violations, and streams live updates and alerts to a React + Plotly dashboard.

---

## 2. Functional Requirements

| ID | Category | Requirement | Priority |
|---|---|---|---|
| FR-01 | Patient Management | Register, view, list (paginated/filtered), update, and archive/delete patients (CRUD) with demographic metadata (age, sex, patient ID, ward/bed, contact). | Must |
| FR-02 | Patient Monitoring | Display a monitoring dashboard showing live vital signs for selected or multiple active patients. | Must |
| FR-03 | Supported Vitals | Track 6 core vital parameters: Heart Rate (HR, bpm), Blood Oxygen Saturation (SpO₂, %), Body Temperature (Temp, °C), Respiratory Rate (RR, breaths/min), Systolic Blood Pressure (SysBP, mmHg), and Diastolic Blood Pressure (DiasBP, mmHg). | Must |
| FR-04 | Simulated Streaming | Provide a standalone vitals simulator supporting distinct scenarios (stable, gradual deterioration, sudden event, sensor artifact/missingness). Every generated record MUST carry `data_source = "simulated"`. | Must |
| FR-05 | Vitals Ingestion | Validate incoming vitals against physiological bounds and typed Pydantic schemas before persisting to MongoDB and broadcasting via WebSocket. | Must |
| FR-06 | Outcome / Risk Prediction | Serve deterioration-risk / mortality-proxy predictions generated exclusively by a real trained classical ML model (Logistic Regression baseline + XGBoost) loaded from a versioned artifact. Return explicit `503 model_not_available` if no artifact is loaded. | Must |
| FR-07 | Anomaly Detection | Score incoming vitals windows using a trained Isolation Forest artifact to detect unusual multi-variate patterns. Return explicit `503 model_not_available` if missing. | Must |
| FR-08 | Temporal Analysis (LSTM) | Analyze rolling vitals windows with a trained PyTorch LSTM artifact to capture temporal deterioration trends. Return explicit `503 model_not_available` if missing. | Must |
| FR-09 | Explainability | Expose feature-level explanation metadata (e.g., SHAP top contributors for XGBoost) alongside risk predictions where supported by the artifact. | Should |
| FR-10 | Alerts & Notifications | Generate structured alerts from rule-based vital thresholds, anomaly scores, and model risk scores with severity tiers (`info`, `warning`, `critical`), deduplication/cooldown, and acknowledgement tracking. | Must |
| FR-11 | History & Reports | Provide historical vitals/prediction/alert views with date-range filtering, Plotly visualizations, and downloadable summary reports (JSON/CSV, optional PDF/HTML print view). | Should |
| FR-12 | Model Status Transparency | Expose an API endpoint and UI indicator listing loaded model versions, training dataset references, evaluation metrics summary, or `unavailable` status. | Must |
| FR-13 | Safety & Provenance UI | Display a persistent medical disclaimer banner and a visible `SIMULATED` badge on all dashboards, charts, and exported reports showing simulated data. | Must |
| FR-14 | Optional Auth | Support optional basic authentication (JWT) for demo multi-user separation if enabled via configuration. | Could |

---

## 3. Non-Functional Requirements

| ID | Category | Requirement | Target / Verification |
|---|---|---|---|
| NFR-01 | Integrity (No Fake AI) | Zero hardcoded predictions or random numbers masquerading as model outputs. Missing artifacts produce structured HTTP errors (`503`). | Verified via automated tests with empty artifact directory. |
| NFR-02 | Separation of Concerns | `backend/`, `ml/`, `dl/`, and `frontend/` are strictly isolated with independent dependency manifests. Backend performs inference only (no training code imported). | Directory & import audit in CI. |
| NFR-03 | Performance & Latency | End-to-end ingestion-to-WebSocket push latency (including inference on CPU) should stay responsive for a multi-patient demo. | Target: < 500 ms p95 per tick for 10 concurrent patients on local CPU (non-clinical demo target). |
| NFR-04 | Validation & Error Handling | All API inputs validated via Pydantic v2 (physiological ranges + schema types). Uniform JSON error envelope `{error: {code, message, details, request_id}}`. | Automated unit + fuzz tests. |
| NFR-05 | Observability | Structured JSON logging with correlation/request IDs across HTTP requests, WebSocket lifecycle, inference calls, and alert triggers. | Log format assertion in tests. |
| NFR-06 | Reproducibility | All ML/DL datasets, preprocessing splits, random seeds, hyperparameters, and artifacts are versioned and documented via model cards. | Re-runnable scripts + fixed seed configs. |
| NFR-07 | Security Hygiene | No secrets in Git; all config via environment variables; CORS allowlist; safe MongoDB queries (no raw string injection); basic rate limiting in Phase 11. | `.env.example` only + secret scan / linting. |
| NFR-08 | Portability | Local development via Docker Compose (`mongo`, `backend`, `frontend`) with clear fallback instructions for running natively on Windows/macOS/Linux. | Verified container startup in Phase 1. |
| NFR-09 | Maintainability | Typed Python (`mypy`-friendly annotations), concise docstrings, small single-responsibility modules, formatted with `ruff`/`black` (Python) and `eslint`/`prettier` (JS). | CI checks on every push. |

---

## 4. Assumptions

1. **Public Open-Access Datasets Only:** We will only use publicly accessible datasets without credentialed DUA gates (e.g., PhysioNet/CinC Challenge 2012, eICU-CRD Demo) unless the project owner explicitly confirms credentialed access later.
2. **Compute Environment:** Training and inference will run on a developer laptop/desktop CPU (with optional GPU acceleration for PyTorch LSTM if available). Model sizes will be kept practical for local execution.
3. **Single-Facility Demo Scale:** The demo targets roughly 5–20 concurrently simulated patients rather than hospital-scale thousands of beds.
4. **No Real PHI:** All patient records registered in the app are synthetic/fictional. No real personally identifiable information (PII) or protected health information (PHI) should ever be entered.
5. **Network Availability for Dataset Download:** Phase 4 requires internet access to download open-access datasets from PhysioNet into the gitignored `ml/data/raw/` directory.

---

## 5. Risks & High-Level Mitigations

| Risk | Impact | Likelihood | Mitigation |
|---|---|---|---|
| **Distribution mismatch** (real ICU training data vs. synthetic simulator vitals) | Predictions on simulated streams may look erratic, overconfident, or poorly calibrated. | High | Document prominently in UI, README, model cards, and `03_data_and_ml_plan.md`. Tag all simulated feeds `SIMULATED`. |
| **Missing/sparse vitals alignment** (e.g., Challenge 2012 records `SaO2` arterial lab rather than continuous `SpO2`, and irregular sampling) | Feature mismatch or high missingness during training and serving. | High | Explicitly validate exact column overlap during Phase 4 EDA; design feature schema contract saved inside each model artifact. |
| **Small / imbalanced positive class** (e.g., ICU mortality ~10–14%) | Models may achieve misleading accuracy while missing true deterioration events. | Medium | Report AUROC, AUPRC, Brier score, calibration curve, and precision/recall at explicit operating thresholds—never raw accuracy alone. |
| **Data leakage across windows** | Inflated test metrics that fail to generalize. | High | Strict patient-level (`RecordID` / `patientunitstayid`) train/val/test splits before any scaling, imputation, or windowing. |
| **Alert fatigue in UI** | Rapid-firing repeated alerts on sustained abnormal vitals. | Medium | Implement severity-based cooldown/deduplication windows and explicit acknowledgement state. |
| **OneDrive / Windows file-sync locks** | MongoDB volumes or Python virtualenvs inside OneDrive can cause slow I/O or lock errors. | Medium | Store Docker volumes in named Docker volumes (outside OneDrive) and keep `ml/data/` gitignored (consider local non-synced path via env var if needed). |

---

## 6. Out-of-Scope Items

To keep the project honest, focused, and achievable:

- Clinical deployment, HIPAA/GDPR/FDA/CE compliance certification, or diagnostic claims.
- Integration with real hospital hardware, HL7/FHIR servers, bedside monitors, or live EHR systems.
- Ingesting real patient identifiable data (PHI/PII).
- Multi-tenant hospital billing, role-heavy enterprise IAM, or SMS/email/pager escalation integrations (in-app WebSocket notifications only).
- Training ML/DL models inside the FastAPI server process or offering online/continual auto-retraining from simulated data.
- Credentialed datasets (e.g., full MIMIC-III/IV, full eICU-CRD) unless explicitly approved later.

---

## 7. Ethical & Safety Considerations

1. **Mandatory Disclaimer:** Every documentation page, API metadata response (where appropriate), exported report, and UI screen must carry:
   > *"Educational/research prototype. Not a medical device. Not for clinical use."*
2. **Clear Synthetic Provenance:** Simulated data must never be confused with real patient records. Use `data_source: "simulated"` in database records, API payloads, simulator logs, and visible `SIMULATED` badges in the UI.
3. **No Anthropomorphic / Overconfident Claims:** Use wording like *"estimated risk score (research model)"* or *"statistical anomaly flag"*—never *"diagnosed"*, *"confirmed sepsis"*, or *"patient is safe"*.
4. **Honest Limitations & Bias Awareness:** Public ICU datasets (e.g., US adult ICUs from 2001–2015) under-represent pediatric patients, non-ICU ward populations, diverse global demographics, and modern care protocols. Model cards must explicitly document these scope limits and subgroup caveats.
5. **Privacy by Design:** Even though patients are fictional, enforce minimal data collection, clean validation, and no hard-coded credentials or sensitive keys in source control.
6. **Fail-Safe API Behavior:** If a model artifact is missing, corrupted, or fails schema validation, fail loudly with a structured error (`503` / `500`) rather than silently falling back to dummy scores.

# 04 – Development Plan & Roadmap: MediWatch AI

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Delivery Approach

The project is built incrementally across **11 gated phases**. Each phase ends with working, tested deliverables reviewed and approved before the next phase begins (`"Approved, start Phase N"`). No mock/fake AI scores are introduced at any stage.

Estimated solo developer effort (part-time/focused portfolio pace): **~4–6 weeks total (~65–95 hours)**.

---

## 2. Phased Roadmap

| Phase | Name | Est. Effort | Key Deliverables | Acceptance Criteria | Test Strategy |
|---|---|---|---|---|---|
| **1** | **Project Setup & Tooling** | 3–4 h | `docker-compose.yml` (`mongo`, `backend`, `frontend`), `.env` handling, `ruff`/`black`, `eslint`/`prettier`, `pytest` config, minimal FastAPI & Vite health check, `.github/workflows/ci.yml`. | Containers build and start cleanly; linters & empty test suite pass in CI; zero secrets committed. | Container smoke test (`mongo` ping, backend health stub, frontend dev server serves page). |
| **2** | **Backend Core & Patient CRUD** | 6–8 h | Config (`pydantic-settings`), structured JSON logging + request ID middleware, uniform exception handlers, Motor client + indexes, Patient Pydantic schemas & CRUD routes. | Full Patient CRUD works with validation (age, sex, code uniqueness, pagination); consistent error JSON on `404`/`409`/`422`/`500`. | Unit tests (validation edge cases) + API tests (CRUD lifecycle against test DB or mongomock/container). |
| **3** | **Vitals Simulator + Ingestion + WebSocket** | 6–8 h | Standalone vitals simulator (`data_source="simulated"`) with scenarios (`stable`, `gradual_deterioration`, `sudden_event`), `/api/v1/vitals` (+ batch) with physiological bounds, time-series Mongo storage, `/ws/patients/{id}` & `/ws/dashboard` streaming. | Simulator streams labeled ticks; invalid vitals rejected (`422`); WebSocket clients receive live frames with snapshot on connect and heartbeat. | Range validation tests, WebSocket connect/broadcast tests, simulator scenario sanity tests. |
| **4** | **Data Acquisition & Preprocessing (`ml/`)** | 6–10 h | Download & checksum verification scripts for Challenge 2012 Set A (and eICU-CRD Demo if confirmed), EDA report, `ml/data/README.md` with licenses/citations, patient-level stratified splits (`splits.json`), missing-value & feature extraction pipeline. | Reproducible pipeline with fixed seed; zero patient overlap across train/val/test; no future data leakage verified by automated test. | Unit tests for split disjointness, timestamp ordering, imputation fit-on-train invariant, schema export. |
| **5** | **Outcome Model (LogReg + XGBoost) & Serving** | 8–10 h | Logistic Regression baseline + XGBoost training on serving-aligned features (plus optional full-feature benchmark comparison), AUROC/AUPRC/Brier/calibration evaluation, SHAP plots, versioned artifact bundle + model card, backend `BasePredictor` + `XGBoostPredictor`. | Test metrics reported honestly on held-out split; artifact loads cleanly at backend startup; removing artifact causes `503 model_not_available` (never fake scores). | Offline training reproducibility test; backend test with real artifact AND missing-artifact `503` test; schema-mismatch rejection test. |
| **6** | **Anomaly Detection (Isolation Forest)** | 5–7 h | Isolation Forest trained on normal/surviving train windows, `contamination` sweep documented on validation, artifact bundle + model card, backend `IsolationForestPredictor` + `/anomalies` API. | Anomaly scores + contributing vital deviations served cleanly; false-alarm rate & sudden-event detection documented honestly; `503` when artifact missing. | Unit tests on preprocessing/window vector, contamination edge cases, missing-artifact `503`, synthetic spike sanity check (explicitly tagged). |
| **7** | **PyTorch LSTM Temporal Model** | 8–12 h | Sequence windowing (`dl/src/data/`), PyTorch LSTM with observation masks + early stopping + class-weight handling, validation threshold tuning, held-out comparison table vs. XGBoost, model card, backend `LSTMPredictor` handling warm-up (`insufficient_window`). | Trained on identical patient-level split as Phase 5; honest comparison reported (even if XGBoost beats LSTM on tabularized ICU data!); CPU latency checked. | Tensor shape/masking tests, overfitting smoke test on tiny batch, warm-up window test, missing-artifact `503`. |
| **8** | **Alert & Notification Engine** | 5–7 h | Multi-source alert engine (rule thresholds + anomaly + model risk), severity levels, deduplication/cooldown, escalation bypass, acknowledgement/resolution endpoints, WebSocket push to `/ws/alerts` & `/ws/patients/{id}`. | Repeated warning ticks do not spam duplicate alerts; `warning → critical` bypasses cooldown; ack persists and broadcasts immediately. | Deterministic unit tests for every threshold boundary, cooldown timer, escalation, ack & auto-resolve logic. |
| **9** | **Frontend Core & Live Dashboard** | 10–14 h | React + Vite layout, persistent disclaimer banner & `SIMULATED` badge, Patient CRUD pages, Live Patient Detail dashboard with Plotly streaming charts, risk/anomaly cards (graceful *"Model Not Available"* & *"Warming Up"* states), Alert panel + ack button, WebSocket hook with auto-reconnect. | Smooth live charts for 6 vitals; clearly distinguishes real model outputs vs unavailable models; responsive desktop/tablet layout; zero console errors. | Vitest/RTL component tests (badge/disclaimer presence, alert ack, unavailable model state) + manual E2E walkthrough. |
| **10** | **Patient History & Graphical Reports** | 5–7 h | Date-range filterable history page, Plotly trend/distribution/alert timeline charts, `/api/v1/reports/...` summary & CSV/JSON export with embedded disclaimer & `SIMULATED` provenance. | Exports match DB records for selected window; downloadable files include disclaimer header and model versions used. | Backend report aggregation unit tests + frontend export trigger & empty-state tests. |
| **11** | **Testing, Security Hardening & Demo** | 6–8 h | Integration test suite (simulator → backend → Mongo → WS → inference → alert), input-fuzz tests on API schemas, CORS/rate-limit/env security audit, optional JWT auth polish, final README, architecture updates, demo walkthrough script. | All automated tests & linters green; security checklist signed off; fresh-clone setup verified end-to-end; demo video/walkthrough script ready. | Full CI pipeline + integration test run + basic fuzzing (Hypothesis / malformed JSON tests). |

---

## 3. Milestone Checkpoints

- **M1 (End of Phase 3):** Live end-to-end *non-AI* monitoring skeleton (Patients → Simulator → MongoDB → WebSocket).
- **M2 (End of Phase 5):** First real, audited ML model (XGBoost + LogReg baseline) serving real predictions with model card & SHAP.
- **M3 (End of Phase 7):** Complete multi-model suite (XGBoost, Isolation Forest, LSTM) benchmarked side-by-side.
- **M4 (End of Phase 10):** Full user-facing dashboard with alerts, history, Plotly streaming, and exports.
- **M5 (End of Phase 11):** Hardened, documented, portfolio-ready demo release.

---

## 4. Risk Register

| ID | Risk | Likelihood | Impact | Mitigation Owner / Phase | Contingency |
|---|---|---|---|---|---|
| R1 | PhysioNet download link/format changes or slow download | Low | Medium | Phase 4 | Document manual browser download steps + SHA-256 verification script into `ml/data/raw/`. |
| R2 | `eICU-CRD Demo` ODbL licensing nuance if redistributed | Low | Low | Phase 4 | Never commit raw or adapted dataset files to Git; only commit preprocessing scripts. |
| R3 | Challenge 2012 sparse vitals hurt LSTM vs. XGBoost | High | Low | Phase 7 | Frame comparison honestly as an empirical finding; optionally test eICU 5-min `vitalPeriodic` as comparison. |
| R4 | Simulated vitals trigger constant false anomalies in Isolation Forest | High | Medium | Phase 6 & 9 | Explicitly document distribution mismatch; tune simulator baseline physiology to realistic ranges; never hide false alarms by faking scores. |
| R5 | PyTorch CPU inference or Docker image bloat slows local setup | Medium | Medium | Phase 1 & 7 | Use CPU-only PyTorch wheels in Docker/requirements; keep LSTM compact (1–2 layers, hidden 64–128); run inference in threadpool. |
| R6 | Scope creep into auth, EHR integrations, or custom styling | Medium | High | All phases | Hold strict phase gates; defer optional items (auth, PDF export) until core M4 is complete. |
| R7 | OneDrive file locking conflicts on Windows | Medium | Medium | Phase 1 | Use named Docker volumes for MongoDB; keep Python `.venv` and `node_modules` out of synced paths if performance degrades. |

---

## 5. Definition-of-Done Checklist (Per Phase & Final Release)

### Per-Phase DoD
- [ ] Only scoped files for the approved phase were added/modified.
- [ ] Code is typed (Python), documented with concise docstrings, and passes linting/formatting (`ruff`/`black` or `eslint`/`prettier`).
- [ ] Automated unit/integration tests pass for new logic and edge cases.
- [ ] No hardcoded secrets, no fake predictions, no silent fallback to dummy values.
- [ ] Plain-language explanation of changes and test output provided before asking for next phase approval.

### Final Release DoD (Phase 11)
- [ ] Medical disclaimer visible in `README.md`, `DISCLAIMER.md`, UI banner, API metadata, and exported reports.
- [ ] `SIMULATED` badge visible wherever simulated vitals appear; `data_source="simulated"` verified in MongoDB and WebSocket payloads.
- [ ] Every active model has a completed model card in `docs/model_cards/` with real held-out test metrics and limitations.
- [ ] Removing any artifact file cleanly triggers `503 model_not_available` (verified by automated test).
- [ ] Full stack starts cleanly from documented setup steps on a clean clone.
- [ ] Security checks complete: CORS restricted via env, rate limiting enabled, input validation & fuzz tests green, no secrets in Git history.

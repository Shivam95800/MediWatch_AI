# 03 – Data and ML/DL Plan: MediWatch AI

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Candidate Dataset Evaluation & License Verification

All five candidate datasets were checked against their official PhysioNet records as of planning time. **No credentialed-access datasets (e.g., full MIMIC-III/IV or full eICU-CRD) are selected.**

| Dataset | Official URL | Access Policy | License | Size & Cohort | Key Available Features | Limitations | Citation |
|---|---|---|---|---|---|---|---|
| **PhysioNet/CinC Challenge 2012 (v1.0.0)** | https://physionet.org/content/challenge-2012/1.0.0/ | **Open Access** (no credentialing required) | **ODC-By v1.0** | 12,000 adult ICU stays ≥ 48h. **Set A: 4,000 labeled stays** (`Outcomes-a.txt`); Set B: 4,000 unlabeled; Set C: 4,000 withheld. | 6 static (`Age`, `Gender`, `Height`, `Weight`, `ICUType`, `RecordID`) + 36 irregular time-series incl. `HR`, `RespRate`, `Temp`, `NISysABP`/`SysABP`, `NIDiasABP`/`DiasABP`, `MAP`, `SaO2` (arterial lab), `FiO2`, `GCS`, labs, `MechVent`, `Urine`. | High missingness & irregular timestamps; `SaO2` is intermittent arterial saturation rather than continuous pulse oximetry `SpO2`; only Set A has public mortality labels; US adult ICU cohort (not general ward/pediatric). | Silva et al. (2012), *Computing in Cardiology*, 39:245–248; Goldberger et al. (2000), *Circulation*, 101(23):e215–e220. |
| **eICU Collaborative Research Database Demo (v2.0.1)** | https://physionet.org/content/eicu-crd-demo/ | **Open Access** (no credentialing required) | **ODbL v1.0** | ~130 MB gzipped CSV / SQLite; **> 2,500 ICU unit stays** across 20 US hospitals (2014–2015). | Relational tables including `patient` (demographics, `hospitaldischargestatus`), `vitalPeriodic` (5-min averages: HR, RR, SpO₂/SaO₂, Temp, invasive BP), `vitalAperiodic` (non-invasive BP), `lab`, `apachePatientResult`. | Demo subset (~1.2% of full eICU); fewer hospitals/subgroups than full cohort; variable missingness across units; ODbL share-alike applies if redistributed as adapted database. | Pollard et al. (2018), *Scientific Data*, 5:180178 (DOI: 10.1038/sdata.2018.178). |
| **MIMIC-III Clinical Database Demo (v1.4)** | https://physionet.org/content/mimiciii-demo/1.4/ | **Open Access** (no credentialing required) | **ODbL v1.0** | ~13.4 MB ZIP; **100 deidentified patients**. | Core structured tables (`PATIENTS`, `ADMISSIONS`, `ICUSTAYS`, `CHARTEVENTS`, `LABEVENTS`, etc.); excludes `NOTEEVENTS`. | Far too small (100 patients) for reliable ML/DL training, validation, or calibration. Useful only for schema exploration or unit-test fixtures. | Johnson, Pollard, & Mark (2019), PhysioNet (DOI: 10.13026/C2HM2Q); Johnson et al. (2016), *Scientific Data*, 3:160035. |
| **BIDMC PPG and Respiration Dataset (v1.0.0)** | https://physionet.org/content/bidmc/1.0.0/ | **Open Access** (no credentialing required) | **ODC-By v1.0** | ~207.7 MB uncompressed; **53 recordings** × 8 min each. | 125 Hz PPG, ECG II, impedance resp; 1 Hz `HR`, `RR`, `SpO2`; breath annotations; age & gender. | Only 53 patients (too small for mortality/deterioration generalization); **no temperature or blood pressure**; short 8-min windows. | Pimentel et al. (2016/2017), *IEEE Trans. Biomed. Eng.*, 64(8):1914–1923. |
| **VitalDB (v1.0.0)** | https://physionet.org/content/vitaldb/1.0.0/ | **Open Access** (no credentialing required) | **CC BY 4.0** | ~95.4 GB full download; **6,388 non-cardiac surgical cases** (Seoul National Univ. Hospital). | High-resolution waveforms (up to 500 Hz) and 1–7 s numeric tracks (HR, SpO₂, BP, RR, Temp, etc.) + surgical outcomes. | Massive full download size (95 GB); **intraoperative anesthetized surgical population** differs strongly from general/ICU patient monitoring; requires subset API tooling. | Lee et al. (2022), *Scientific Data* (VitalDB record on PhysioNet). |

*(Note: Verify exact download paths, checksums, and current license headers directly on PhysioNet during Phase 4 before scripting automated downloads. ODC-By and CC BY require attribution; ODbL requires attribution + share-alike if redistributing the adapted database itself.)*

---

## 2. Final Recommended Dataset Selection

| Task | Recommended Dataset | Why Selected | Backup / Supplement |
|---|---|---|---|
| **(a) Outcome / Deterioration-Risk Prediction** (`Logistic Regression` baseline + `XGBoost`) | **PhysioNet/CinC Challenge 2012 – Set A** (4,000 labeled stays) | Purpose-built benchmark for ICU mortality prediction, compact download, clean ODC-By v1.0 license, well-studied baselines for sanity-checking our metrics. | **eICU-CRD Demo** (verify `hospitaldischargestatus` positive count in Phase 4 EDA; can run as external/secondary validation set). |
| **(b) LSTM Temporal Modeling** (`PyTorch LSTM`) | **PhysioNet/CinC Challenge 2012 – Set A** (same patient-level split as XGBoost!) | Using the exact same cohort and train/val/test split ensures a **fair, honest apples-to-apples comparison** between tabular XGBoost and sequential LSTM. | **eICU-CRD Demo** `vitalPeriodic` (5-min cadence) as a Phase 7 bonus experiment if denser temporal sampling is desired. |
| **(c) Anomaly Detection** (`Isolation Forest`) | **eICU-CRD Demo (`vitalPeriodic` + `vitalAperiodic`)** — *or* **Challenge 2012 Set A** normal-outcome windows if eICU download/schema has gaps | eICU-CRD Demo provides **continuous 5-minute vitals** (`heartrate`, `respiration`, `sao2`/SpO₂, `temperature`, BP) closely mirroring MediWatch's 6 live monitoring vitals, enabling realistic multivariate normal-range fitting (trained on surviving/non-extreme windows). | **BIDMC** (only if adding a secondary PPG/HR/RR/SpO₂ mini-demo). |

---

## 3. Feature Engineering Plan

To avoid **training-serving skew**, every model artifact locks in its exact feature list inside `feature_schema.json`.

### 3.1 Core Vital Alignment
Because Challenge 2012 mixes invasive and non-invasive BP and uses intermittent `SaO2`:
- Map `sys_bp` = `NISysABP` preferred, fallback to `SysABP` (flagging measurement source during EDA).
- Map `dias_bp` = `NIDiasABP` preferred, fallback to `DiasABP`.
- Derive `map_mmhg` = `(sys_bp + 2 * dias_bp) / 3` when missing and both Sys/Dias exist.
- Treat `SaO2` vs. continuous `SpO2` **honestly**: document the mismatch in the model card, evaluate a **vitals-only model variant** (matching the 6 runtime vitals + `age`/`sex` so the live backend can score incoming streams without missing 30 lab features!) separately from an optional *full-ICU research benchmark* model (vitals + labs).

> **Key Engineering Insight:** Training XGBoost on 36 lab variables that the real-time simulator/backend does not emit would cause constant missing-feature degradation at serving time. Therefore:
> - **Benchmark Model (offline notebook/report):** All available Challenge 2012 variables (to compare fairly against published baselines).
> - **Serving Model (exported artifact):** Strictly restricted to the **shared runtime vital features + basic demographics (`age`, `sex`)** so training and serving feature distributions share the same schema.

### 3.2 Tabular Window Features (for Logistic Regression & XGBoost)
Computed per patient over the observation window (e.g., first 24h/48h resampled hourly in training, or rolling window at serving time):
- **Level summaries:** `last`, `mean`, `median`, `min`, `max`, `std` for each of the 6 core vitals + `map_mmhg`.
- **Trend / velocity:** linear slope over window, `last - first` delta, `last - mean` deviation.
- **Clinical ratios & interactions (simple, transparent):**
  - Shock Index (`HR / SysBP`)
  - Pulse Pressure (`SysBP - DiasBP`)
  - Rough SpO₂ deficit (`max(0, 95 - SpO2)`)
- **Missingness indicators:** count / fraction of missing readings per vital (missingness itself is informative in clinical data, though handled carefully against simulator mismatch!).
- **Static covariates:** `age`, `sex` (encoded consistently).

### 3.3 Sequential Features (for PyTorch LSTM)
- Regular grid tensor of shape `(batch, seq_len, n_features)`:
  - Resampled time bins (e.g., 1-hour bins for Challenge 2012 up to 24 or 48 steps; or 5-min bins for eICU-CRD Demo).
  - Channels per timestep: normalized vital value + **binary observation mask** (`1` observed, `0` imputed) + **time-since-last-observation** (`Δt`), following standard irregular clinical time-series practice (GRU-D / Che et al. inspired, simplified for LSTM).
- Forward-fill inside patient history only (never backfill from future timestamps!). Remaining leading NaNs filled with training-set median + mask `0`.

### 3.4 Multivariate Features (for Isolation Forest)
- Per-tick or short-window (`5–15 min` / `3–6 step`) standardized core vitals vector: `[hr, spo2, temp_c, rr, sys_bp, dias_bp, shock_index, pulse_pressure]` plus short-window rolling delta (`Δhr`, `Δspo2`, `Δsys_bp`).
- Fit on **surviving / stable physiological-range windows** from the **training split only**, avoiding contaminating the reference normal set with severe crisis states.
- Tune `contamination` explicitly on validation data (documenting trade-off between false alarms and missed anomalies; typical starting range `0.01–0.05`, verified empirically rather than guessed).

---

## 4. Train / Validation / Test Split Strategy (Zero Leakage)

1. **Patient-Level Split Only:** Split by unique `RecordID` (Challenge 2012) or `patientunitstayid` / `uniquepid` (eICU-CRD Demo — prefer `uniquepid` so repeat ICU stays for the same person never cross splits!).
2. **Stratified Split:** Stratify by the binary outcome label (`In-hospital_death` / `hospitaldischargestatus`) so class prevalence stays consistent across splits:
   - **70% Train / 15% Validation / 15% Test** (fixed seed, e.g., `42`).
   - Exact split IDs saved to `ml/data/interim/splits.json` and reused verbatim across LogReg, XGBoost, Isolation Forest, and LSTM.
3. **Fit-on-Train Rule:** Imputers, scalers, target encoders, feature selection, and contamination thresholds are fitted **strictly on the Train split** (thresholds tuned on **Validation**).
4. **Untouched Test Set:** Test split is evaluated **once per finalized model version** to report unbiased final metrics.

---

## 5. Class Imbalance Handling

ICU mortality is imbalanced (typically ~10–14% positive in Challenge 2012 Set A; exact count verified in Phase 4 EDA).
- **Do NOT blindly oversample raw time-series with SMOTE** (creates unrealistic synthetic physiology and breaks temporal coherence).
- Prefer:
  - `class_weight="balanced"` (Logistic Regression)
  - `scale_pos_weight = n_neg / n_pos` (XGBoost)
  - Weighted `BCEWithLogitsLoss(pos_weight=...)` (PyTorch LSTM)
  - **Threshold tuning on Validation** optimizing for a stated target (e.g., F2-score or sensitivity ≥ 0.75 with controlled false-positive rate), never defaulting blindly to `0.5`.
  - Report **calibration** (Platt / isotonic check on Validation if `pos_weight` skews probabilities).

---

## 6. Evaluation Metrics

No single metric (especially raw accuracy!) is acceptable for imbalanced risk models. Every model card reports:

| Metric | Why It Matters |
|---|---|
| **AUROC** | Overall ranking/discrimination across thresholds (comparable to published Challenge 2012 literature). |
| **AUPRC** (Average Precision) | Primary metric for imbalanced classes; penalizes false positives far more honestly than AUROC. |
| **Brier Score & Calibration Curve** | Measures whether predicted risk scores correspond to observed frequencies (reliability diagram). |
| **Precision, Recall (Sensitivity), Specificity, F1/F2 at Alert Threshold** | Operational trade-off at the exact threshold deployed in the backend alert engine. |
| **Confusion Matrix (held-out Test)** | Concrete TP / FP / TN / FN counts. |
| **For Isolation Forest** | Unsupervised score distribution on normal vs. extreme/event test windows, synthetic-perturbation sanity detection rate (explicitly labeled as synthetic test), and false-alarm rate on held-out stable windows. |
| **For LSTM vs. XGBoost** | Paired comparison on the exact same test patients + inference latency per patient on CPU. |

---

## 7. Explainability Plan (SHAP)

- **XGBoost:** Use `shap.TreeExplainer` offline for global summary plots (bar & beeswarm saved to docs/model card) and at serving time (bounded to top 5 contributors per prediction, cached/computed cheaply inside the inference threadpool).
- **Logistic Regression baseline:** Standardized coefficients / odds ratios (trivial, exact).
- **Isolation Forest:** Transparent per-feature z-score deviation from training-set normal median/IQR alongside the Isolation Forest anomaly score (clearly labeled as *heuristic feature deviation*, not exact Shapley values).
- **LSTM:** Basic attribution plan (e.g., optional Integrated Gradients or occlusion sensitivity offline in model card); avoid claiming real-time Shapley for LSTM on CPU unless verified fast.

---

## 8. Honest Limitations: Simulated Stream vs. Real Training Data

This is a **critical scientific caveat** and must appear in the README, UI disclaimer tooltip, and model cards:

1. **Distribution Shift:** Models are trained on historical, irregularly sampled **real adult ICU patients** (with interventions like mechanical ventilation, vasopressors, and fluid resuscitation). The live dashboard consumes **smooth, hand-crafted simulated vitals** emitted every few seconds.
2. **Sampling Cadence Mismatch:** Challenge 2012 records spans 48 hours of sparse bedside entries; a demo simulator ticking every 2 seconds compresses/approximates temporal progression. Resampling or rolling-window scaling changes the meaning of slopes (`ΔHR/step`).
3. **Lab / `SaO2` vs. `SpO2` Mismatch:** Arterial blood-gas `SaO2` is usually drawn in sicker patients and differs subtly from continuous pulse-oximeter `SpO2`.
4. **Missingness-as-Signal Artifact:** In real ICUs, doctors order labs/measurements more often when patients deteriorate. In a simulator emitting all 6 vitals uniformly every tick, missingness flags behave completely differently—we must verify whether removing missingness indicators improves demo robustness.
5. **Consequence:** Predictions on the simulated stream are strictly for **end-to-end systems demonstration**, NOT evidence of clinical validity or diagnostic accuracy.

---

## 9. Model Card Template

A reusable template is saved at `docs/model_cards/TEMPLATE.md` covering:
- Model Overview (name, version, task, framework, owner, date)
- Intended Use & Out-of-Scope / Prohibited Use (including medical disclaimer)
- Training Data (dataset name, version, URL, license, citation, cohort size, split counts, class balance)
- Features & Preprocessing (exact `feature_schema.json` reference, missingness handling, scaler fit scope)
- Architecture & Hyperparameters (training config path, seed, early stopping)
- Evaluation Results (AUROC, AUPRC, Brier, calibration, confusion matrix at chosen threshold, baseline comparison)
- Explainability Summary (SHAP plots / key drivers)
- Ethical Considerations, Known Limitations & Distribution Mismatch
- Serving & Versioning Contract (artifact path, SHA-256 hash, fallback error behavior)

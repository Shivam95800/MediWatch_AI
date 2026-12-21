# Model Card – isolation_forest_vitals (v1.0.0)

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Model Details
- **Model Name:** `isolation_forest_vitals`
- **Version:** `v1.0.0`
- **Task:** Unsupervised multivariate vital-pattern anomaly detection
- **Framework:** `scikit-learn==1.9.0` (`IsolationForest`)
- **Artifact Path:** `ml\artifacts\isolation_forest_vitals\v1.0.0`
- **Schema Hash (`feature_schema.json` SHA-256):** `d1a302aa8f8dafc8a0c9ba3a7d1b7068e045ae8b08f78367b6fd3e824d93d540`
- **Trained On (UTC):** `2026-12-21T16:23:54.716642+00:00`
- **Config File:** `ml/configs/anomaly_model.yaml`

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Educational demonstration flagging unusual multivariate combinations of vitals relative to surviving normal-range ICU observations.
- **Out-of-Scope / Prohibited Use:** Real clinical monitoring, diagnosis, or alarm safety systems.

## 3. Data & Features
- **Dataset:** PhysioNet/CinC Challenge 2012 Set A (ODC-By v1.0, hourly vitals)
- **Features (11):** `hr, spo2, temp_c, rr, sys_bp, dias_bp, shock_index, pulse_pressure, delta_hr, delta_spo2, delta_sys_bp`
- **Fit Scope:** Strictly surviving patients within normal resting physiological bounds from the **Train** split only (patient-level split).

## 4. Contamination Choice & Sweep (Validation Set)
| Contamination | Val Normal False-Alarm Rate | Val Extreme-Range Detection Rate | Decision Threshold |
|---|---|---|---|
| 0.01 | 0.0072 | 0.0882 | 0.0 |
| 0.02 | 0.0072 | 0.1046 | 0.0 |
| 0.03 | 0.0217 | 0.1689 | 0.0 |
| 0.05 | 0.0652 | 0.2398 | 0.0 |

- **Selected Contamination:** `0.02` (decision threshold on `decision_function`: `0.0`).
- **Rationale:** Balances keeping false alarms near ~2% on stable resting windows while retaining sensitivity to simultaneous multi-vital deviations. Lower contamination reduces alert fatigue; higher contamination catches subtler shifts at the cost of noisy alerts.

## 5. Held-Out Test Summary
- **Test Normal-Range False-Alarm Rate:** `0.0` (`n=66`)
- **Test Out-of-Range Detection Rate:** `0.1054` (`n=27526`)

## 6. Known Limitations
- **Contamination Assumption:** `contamination` directly sets the expected outlier fraction in the *training* reference distribution; it is a hyperparameter, NOT a calibrated probability of clinical harm.
- **Interpretability Caveat:** Per-feature rankings returned at serving time use standardized deviation from training median/IQR (*heuristic z-deviation*), NOT exact Shapley values.
- **Simulated-Stream Distribution Mismatch:** Hand-crafted simulator trajectories differ from real ICU monitor noise and correlation; expect higher/different flag rates on simulated streams.
- **Sensor Artifacts:** Non-physiological noise passing basic range filters can trigger anomalies just like real physiological deterioration.
- **Fail-Safe Behavior:** Backend returns HTTP `503 model_not_available` if this artifact is missing or fails SHA-256 verification.

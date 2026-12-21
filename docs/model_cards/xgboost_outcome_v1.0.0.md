# Model Card – xgboost_outcome (v1.0.0)

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Model Details
- **Model Name:** `xgboost_outcome`
- **Version:** `v1.0.0`
- **Task:** Binary ICU in-hospital mortality-risk proxy (serving-aligned vitals only)
- **Framework Versions:** `xgboost==3.1.3`, `scikit-learn==1.9.0`
- **Artifact Path:** `ml\artifacts\xgboost_outcome\v1.0.0`
- **Schema Hash (`feature_schema.json` SHA-256):** `bfe176a7e4712bc5ea158ec623e8b8e1401485816838adca19e570759f61990b`
- **Trained On (UTC):** `2026-12-21T16:30:42.901782+00:00`
- **Config File:** `ml\configs\outcome_model.yaml`

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Educational/portfolio demonstration of real-time analytics pipelines and model serving.
- **Out-of-Scope / Prohibited Use:** Any clinical decision-making, diagnosis, triage, or real patient care.

## 3. Training Data & Split
- **Dataset:** PhysioNet/CinC Challenge 2012 (Set A) (ODC-By v1.0, Open Access)
- **Split Strategy:** Patient-level (`RecordID`), stratified by `In-hospital_death` — Train: `2800`, Val: `600`, Test: `600`
- **Test Prevalence:** `0.1383`

## 4. Features & Preprocessing
- **Feature Count:** `61` (strictly serving-aligned runtime vitals + demographics)
- **Missing Value Handling:** Median imputation fitted **strictly on Train**
- **Imbalance Strategy:** `scale_pos_weight = n_neg / n_pos` (XGBoost), `class_weight='balanced'` (LogReg)

## 5. Held-Out Test Evaluation Results
| Metric | LogReg Baseline | XGBoost (v1.0.0) |
|---|---|---|
| AUROC | 0.7418 | 0.7677 |
| AUPRC | 0.2934 | 0.3143 |
| Brier Score (lower=better) | 0.2077 | 0.1717 |
| Precision @ Threshold | 0.1964 | 0.2531 |
| Recall @ Threshold | 0.9157 | 0.747 |
| Specificity @ Threshold | 0.3985 | 0.646 |
| F2 @ Threshold | 0.5285 | 0.5373 |
| Alert Threshold (tuned on Val) | 0.345 | 0.42 |

- **XGBoost Confusion Matrix (Test):** TP=`62`, FP=`183`, TN=`334`, FN=`21`
- **CPU Inference Latency (single patient):** median `0.296 ms`, p95 `0.494 ms`

## 6. Top SHAP Drivers (Global)
- `age`: 0.23481
- `temp_c_mean`: 0.18149
- `temp_c_std`: 0.12083
- `sys_bp_min`: 0.10915
- `shock_index_last`: 0.10532
- `temp_c_median`: 0.09796
- `sys_bp_median`: 0.09224
- `hr_max`: 0.07191
- `rr_slope`: 0.06589
- `rr_std`: 0.06538

## 7. Known Limitations & Ethical Considerations
- **Simulated-Stream Distribution Mismatch:** Trained on irregular adult ICU research data (including arterial `SaO2` lab values), NOT synthetic continuous live simulator ticks (`SpO2`). Scores on simulated feeds are for systems demonstration only.
- **Population Scope:** Adult US ICU cohort from 2012; not representative of pediatric, general-ward, or modern global populations.
- **Fail-Safe Behavior:** Backend returns HTTP `503 model_not_available` if this artifact bundle is missing or fails SHA-256 schema validation.

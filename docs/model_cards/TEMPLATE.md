# Model Card Template – MediWatch AI

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Model Details
- **Model Name:** `<e.g., xgboost_outcome>`
- **Version:** `<v1.0.0>`
- **Task:** `<e.g., binary mortality-risk proxy / multivariate anomaly detection / temporal deterioration risk>`
- **Framework & Library Versions:** `<e.g., xgboost==x.y.z, scikit-learn==x.y.z>`
- **Artifact Path:** `<ml/artifacts/... or dl/artifacts/...>`
- **Schema Hash (`feature_schema.json` SHA-256):** `<hash>`
- **Trained On (UTC):** `<YYYY-MM-DD>`
- **Random Seed / Config File:** `<path/to/config.yaml>`

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Educational/portfolio demonstration of real-time analytics pipelines and model serving.
- **Out-of-Scope / Prohibited Use:** Any real clinical decision-making, diagnosis, triage, treatment selection, or patient monitoring.

## 3. Training Data & Split
- **Dataset:** `<name, version, URL>`
- **License & Citation:** `<license + citation>`
- **Cohort & Exclusion Criteria:** `<filters applied>`
- **Split Strategy:** Patient-level (`<ID column>`), stratified by label — Train: `<N>`, Val: `<N>`, Test: `<N>`
- **Class Balance:** `<positive count / percentage per split>`

## 4. Features & Preprocessing
- **Input Features:** `<list or link to feature_schema.json>`
- **Windowing / Cadence:** `<e.g., 24h hourly grid / 36x5min>`
- **Missing Value Handling:** `<fit strictly on Train>`
- **Scaling / Imbalance Strategy:** `<e.g., StandardScaler, scale_pos_weight>`

## 5. Evaluation Results (Held-Out Test Set)
*(Never report synthetic or unverified placeholder numbers.)*
| Metric | Baseline | This Model | Notes |
|---|---|---|---|
| AUROC | — | — | |
| AUPRC | — | — | |
| Brier Score | — | — | Lower is better |
| Precision @ Threshold | — | — | Threshold = `<t>` (tuned on Val) |
| Recall @ Threshold | — | — | |
| F2 @ Threshold | — | — | |

- **Confusion Matrix (Test @ `<t>`):** TP=`—`, FP=`—`, TN=`—`, FN=`—`
- **Calibration Summary:** `<e.g., reliability curve plot path>`
- **CPU Inference Latency:** `<median / p95 ms per prediction>`

## 6. Explainability
- **Method:** `<SHAP TreeExplainer / coefficients / feature deviation>`
- **Top Drivers & Plots:** `<link to saved plot>`

## 7. Known Limitations & Ethical Considerations
- **Dataset Bias & Generalizability:** `<age/geography/era/ICU vs ward>`
- **Simulated-Stream Distribution Mismatch:** `<explicit note on real ICU training vs simulated runtime stream>`
- **Failure Modes:** `<e.g., extreme sensor artifacts, short warm-up window>`
- **Fail-Safe Behavior:** Backend returns HTTP `503 model_not_available` if this artifact is missing or fails schema verification.

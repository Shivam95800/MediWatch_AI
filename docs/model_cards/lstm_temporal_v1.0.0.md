# Model Card – lstm_temporal (v1.0.0)

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

## 1. Model Details
- **Model Name:** `lstm_temporal`
- **Version:** `v1.0.0`
- **Task:** Temporal deterioration / mortality-risk proxy over rolling vital sequences
- **Framework:** `torch==2.10.0+cpu` (CPU inference compatible)
- **Artifact Path:** `dl\artifacts\lstm_temporal\v1.0.0`
- **Schema Hash (`feature_schema.json` SHA-256):** `32ac18a24a69c10f1f6ec43757aad2d2b68f3553e7855d74465b7ae68560c524`
- **Best Validation Epoch:** `11`
- **Trained On (UTC):** `2026-12-21T16:23:34.242052+00:00`
- **Config File:** `dl/configs/lstm_temporal.yaml`

## 2. Intended Use & Out-of-Scope Use
- **Intended Use:** Educational demonstration of sequence windowing, causal masking, and PyTorch model serving.
- **Out-of-Scope / Prohibited Use:** Any clinical decision-making, diagnosis, or real patient monitoring.

## 3. Data & Sequence Design
- **Dataset:** PhysioNet/CinC Challenge 2012 (Set A) (canonical patient-level split reused from `ml/data/interim/splits.json`)
- **Sequence Length:** `24` steps (`min_window_steps=6` required at serving time)
- **Channels (12):** `hr, spo2, temp_c, rr, sys_bp, dias_bp, hr_obs, spo2_obs, temp_c_obs, rr_obs, sys_bp_obs, dias_bp_obs`
- **Scaling:** Per-vital mean/std fitted strictly on **observed (`mask=1`)** cells in the Train split.

## 4. Held-Out Test Comparison vs. XGBoost Baseline
| Model | AUROC | AUPRC | Brier (lower=better) | F2 @ Val Threshold |
|---|---|---|---|---|
| XGBoost baseline | 0.7677 | 0.3143 | 0.1717 | 0.5373 |
| **PyTorch LSTM (v1.0.0)** | **0.7132** | **0.2931** | **0.2544** | **0.5233** |

- **LSTM Confusion Matrix (Test @ `0.56`):** TP=`65`, FP=`224`, TN=`293`, FN=`18`
- **CPU Inference Latency (single patient):** median `0.347 ms`, p95 `0.436 ms`
- **Honest Performance Note:** On relatively small/irregular tabularized ICU cohorts (~4,000 stays), well-tuned gradient-boosted trees (XGBoost) frequently match or outperform shallow LSTMs. Compare both rows above directly without assuming deep learning is automatically better.

## 5. Known Limitations
- **Warm-Up Requirement:** Patients with fewer than `6` readings receive explicit `422 insufficient_window` rather than padded guesses.
- **Simulated-Stream Cadence Mismatch:** Trained on hourly resampled Challenge 2012 ICU stays, NOT 2-second simulator ticks.
- **Fail-Safe Behavior:** Backend returns HTTP `503 model_not_available` if this artifact is missing or fails SHA-256 verification.

# backend/app/inference

Read-only artifact loader and predictor wrappers for XGBoost/LogReg, Isolation Forest, and PyTorch LSTM.
Validates `feature_schema.json` hashes and fails loudly with `model_not_available` if artifacts are missing.

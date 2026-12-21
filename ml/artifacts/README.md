# ml/artifacts

Versioned classical ML and Isolation Forest artifact bundles (binaries are gitignored).
Each version folder (`<model>/<version>/`) holds the model, fitted preprocessor, `feature_schema.json`, and `metadata.json`.
Backend loads active versions read-only from this directory.

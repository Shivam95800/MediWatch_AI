# 06 – Security Review & Hardening Checklist: MediWatch AI

> **Disclaimer:** Educational/research prototype. Not a medical device. Not for clinical use.

| Area | Control Implemented | Status | Notes / Production Upgrade Path |
|---|---|---|---|
| **CORS Policy** | Explicit env-configured origin allowlist (`CORS_ORIGINS`), `allow_credentials=False`, explicit method & header allowlists (no `*` wildcard). | Done | Restrict to exact HTTPS domain in production. |
| **Rate Limiting** | In-memory per-IP sliding-window `RateLimitMiddleware` (`REQUEST_RATE_LIMIT_PER_MINUTE=120`), returns uniform `429 rate_limited`, exempts `/api/v1/health`. | Done | Use Redis-backed limiter for multi-replica deployments. |
| **Security Headers** | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `Cache-Control: no-store` on `/api/*`. | Done | Add CSP header at reverse proxy / CDN layer. |
| **Input Validation** | Strict Pydantic v2 schemas (`extra="forbid"`, physiological range checks, `dias_bp < sys_bp`, `patient_code` regex, phone regex, batch cap 200). Fuzz-tested with 100 randomized bad payloads. | Done | Keep schema bounds synchronized with frontend hints. |
| **NoSQL / Regex Safety** | Typed repository queries; user search terms escaped with `re.escape()` before Mongo `$regex`. | Done | Never interpolate raw user strings into Mongo queries. |
| **CSV Formula Injection** | `render_vitals_csv()` prefixes leading `=`, `+`, `-`, `@`, `\t`, `\r` with `'` before writing CSV output. | Done | Covered by unit test `test_csv_formula_injection_is_neutralized`. |
| **Safe Model Loading** | `artifact_loader.py` verifies `feature_schema.json` SHA-256 hash; PyTorch LSTM loads `state_dict` with `weights_only=True` and pure JSON `preprocessor.json`. | Done | Sign artifacts cryptographically for multi-team production. |
| **Secret Hygiene** | Zero secrets committed; `.env` is gitignored; `.env.example` contains placeholder values only. | Done | Run secret scanning (e.g., `gitleaks`) in CI if repository goes public. |
| **Error Masking** | Global exception handler catches unexpected `Exception` and returns generic `500 internal_error` with `request_id` (no stack trace leaks). | Done | Forward structured JSON logs to centralized sink. |
| **Authentication** | Optional `bcrypt` + `HS256` JWT auth implemented (`/api/v1/auth/{register,login,me}` + `require_auth_if_enabled` on write routes). **Disabled by default (`ENABLE_AUTH=false`)** for local portfolio demo; rejects placeholder `JWT_SECRET_KEY` loudly when enabled. | Done (Optional) | Set `ENABLE_AUTH=true` and a strong `JWT_SECRET_KEY` (>=32 random chars) before any shared/networked deployment. |
| **No Fake AI Integrity** | Missing artifacts fail loudly with `503 model_not_available`; warm-up returns `422 insufficient_window`. | Done | Verified by unit tests across XGBoost, Isolation Forest, and LSTM. |
| **Safe Archive Extraction** | `ml/src/data/download.py` rejects tar members attempting path traversal (`..`). | Done | Always check SHA-256 manifest after downloading datasets. |

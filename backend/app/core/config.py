"""Environment-driven application configuration using Pydantic v2 Settings."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DISCLAIMER = "Educational/research prototype. Not a medical device. Not for clinical use."


class Settings(BaseSettings):
    """Typed runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # General
    app_name: str = "MediWatch AI API"
    app_version: str = "0.2.0"
    app_env: str = Field(default="development", pattern="^(development|staging|production|test)$")
    log_level: str = "INFO"
    enable_simulator_api: bool = False

    # MongoDB
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db_name: str = "mediwatch_ai"
    mongo_connect_timeout_ms: int = 3000
    vitals_retention_days: int = Field(default=30, ge=1, le=3650)

    # Server, CORS & Rate Limiting
    backend_host: str = "0.0.0.0"
    backend_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173"
    request_rate_limit_per_minute: int = Field(default=120, ge=1, le=10000)

    # Optional Auth (disabled by default)
    enable_auth: bool = False
    jwt_secret_key: str = "CHANGE_ME_BEFORE_ENABLING_AUTH"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=1)

    # Artifact paths & active versions (used starting Phase 5)
    ml_artifacts_dir: str = "../ml/artifacts"
    dl_artifacts_dir: str = "../dl/artifacts"
    xgboost_active_version: str = ""
    isoforest_active_version: str = ""
    lstm_active_version: str = ""

    # Alert engine cooldown & auto-resolution defaults (Phase 8)
    alert_cooldown_info_sec: int = Field(default=300, ge=0)
    alert_cooldown_warning_sec: int = Field(default=120, ge=0)
    alert_cooldown_critical_sec: int = Field(default=60, ge=0)
    alert_auto_resolve_normal_readings: int = Field(default=5, ge=1)

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance (call `.cache_clear()` in tests if needed)."""
    return Settings()

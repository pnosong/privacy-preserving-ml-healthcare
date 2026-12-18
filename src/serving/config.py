"""Application settings via pydantic-settings (12-factor, env-driven)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All settings are overridable via SERVING_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="SERVING_")

    # --- Serving ---
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    artifacts_dir: str = "artifacts"

    # --- Auth (Week 3) ---
    jwt_secret: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    auth_enabled: bool = False

    # --- Audit (Week 3) ---
    database_url: str = ""
    audit_enabled: bool = False

    # --- Logging ---
    log_level: str = "INFO"
    log_format: str = "json"  # "json" for production, "text" for dev

    # --- App ---
    app_version: str = "0.1.0"
    environment: str = "development"


def get_settings() -> Settings:
    return Settings()

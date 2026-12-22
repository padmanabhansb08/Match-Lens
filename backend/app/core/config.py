"""Application settings, read from environment variables (prefix MATCHLENS_)."""
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MATCHLENS_", env_file=".env", extra="ignore")

    app_name: str = "MatchLens"
    version: str = "0.1.0"
    database_url: str = "postgresql+asyncpg://matchlens:matchlens@localhost:5432/matchlens"
    cors_origins: list[str] = ["http://localhost:3000"]
    llm_provider: str = "disabled"  # disabled | gemini | openai_compatible | ollama
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None           # server-side only; never sent to the frontend or logged
    llm_max_attempts: int = 3
    llm_price_in_per_mtok: float | None = None     # optional: USD per million tokens, for cost estimates
    llm_price_out_per_mtok: float | None = None
    rrf_k: int = 60
    sync_database_url: str = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens"
    job_source: str = "synthetic-dev-v2"            # which job source the API searches/recommends from
    session_cookie_name: str = "ml_session"
    session_ttl_hours: int = 24 * 7
    cookie_secure: bool = False                     # MUST be True behind https in production
    max_body_bytes: int = 1_000_000
    max_import_records: int = 500
    embeddings_enabled: bool = True                 # False -> keyword-only (degraded) retrieval


@lru_cache
def get_settings() -> Settings:
    return Settings()

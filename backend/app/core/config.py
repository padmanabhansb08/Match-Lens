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


@lru_cache
def get_settings() -> Settings:
    return Settings()

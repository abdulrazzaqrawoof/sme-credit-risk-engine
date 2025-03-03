"""
Application settings loaded from environment variables / .env file.
Uses Pydantic BaseSettings for validation and type coercion.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the SME Credit Risk Engine."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql://postgres:password@localhost:5432/sme_credit_db"

    # ── External APIs ─────────────────────────────────────────────────────────
    WORLD_BANK_BASE_URL: str = "https://api.worldbank.org/v2"

    # ── Application ───────────────────────────────────────────────────────────
    ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    # ── Model ─────────────────────────────────────────────────────────────────
    MODEL_PATH: str = "models/"
    RANDOM_SEED: int = 42

    # ── Data paths ────────────────────────────────────────────────────────────
    DATA_RAW_PATH: str = "data/raw/"
    DATA_PROCESSED_PATH: str = "data/processed/"
    DATA_EXTERNAL_PATH: str = "data/external/"


# Singleton instance — import this throughout the project
settings = Settings()

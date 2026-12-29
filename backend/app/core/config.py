"""Application configuration loaded and validated from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central settings for the AeroSafe AI M4 backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "AeroSafe AI API"
    app_version: str = "1.0.0"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # CORS
    cors_origins: str = "http://localhost:3000"

    # PostgreSQL
    postgres_db: str = "aerosafe"
    postgres_user: str = "aerosafe"
    postgres_password: SecretStr = Field(default=SecretStr(""))
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5433, ge=1, le=65535)
    database_url: SecretStr | None = None
    db_auto_init: bool = True

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_grpc_port: int = Field(default=6334, ge=1, le=65535)
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "aerosafe_chunks"
    qdrant_timeout_seconds: float = Field(default=10.0, gt=0)

    # Retrieval & Embeddings
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunks_path: Path = Path("data/processed/chunks.jsonl")
    rrf_k: int = Field(default=60, ge=1)
    retrieval_top_k_per_method: int = Field(default=20, ge=1, le=100)
    refusal_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    default_top_k: int = Field(default=5, ge=1, le=20)
    preload_retrieval: bool = True

    # LLM Provider (OpenAI-compatible)
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_tokens: int = Field(default=512, ge=1, le=8192)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Flags & Metadata
    enable_router: bool = False
    complete_years: str = "2021,2022"

    @field_validator(
        "qdrant_url",
        "llm_base_url",
        "llm_model",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("database_url", "qdrant_api_key", "llm_api_key", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("qdrant_collection")
    @classmethod
    def _validate_collection_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("QDRANT_COLLECTION must not be empty.")
        return stripped

    @model_validator(mode="after")
    def _validate_production_safety(self) -> Settings:
        if self.app_env == "production":
            origins = self.cors_origins_list
            if not origins or "*" in origins:
                raise ValueError(
                    "CORS_ORIGINS must list explicit origins (no wildcard '*') in production."
                )
            if not self.effective_database_url:
                raise ValueError(
                    "DATABASE_URL or POSTGRES_* credentials must be configured in production."
                )
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def complete_years_set(self) -> set[int]:
        """Parse COMPLETE_YEARS into a set of integer years."""
        years: set[int] = set()
        for part in self.complete_years.split(","):
            stripped = part.strip()
            if stripped.isdigit():
                years.add(int(stripped))
        return years

    @property
    def effective_qdrant_url(self) -> str:
        """Resolve the Qdrant HTTP endpoint URL."""
        if self.qdrant_url:
            return self.qdrant_url.rstrip("/")
        return f"http://{self.qdrant_host}:{self.qdrant_port}"

    @property
    def effective_database_url(self) -> str:
        """Resolve the async SQLAlchemy database URL."""
        if self.database_url and self.database_url.get_secret_value():
            return self.database_url.get_secret_value()
        password = self.postgres_password.get_secret_value()
        if password:
            return (
                f"postgresql+asyncpg://{self.postgres_user}:{password}"
                f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
            )
        return (
            f"postgresql+asyncpg://{self.postgres_user}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def llm_configured(self) -> bool:
        """Return True when the OpenAI-compatible LLM provider has required settings."""
        return bool(
            self.llm_base_url
            and self.llm_model
            and self.llm_api_key
            and self.llm_api_key.get_secret_value()
        )

    @property
    def safe_database_target(self) -> str:
        """Return database host/name without credentials for safe logging."""
        raw = self.effective_database_url
        if "@" in raw:
            return raw.split("@", 1)[1]
        return raw.split("://", 1)[0]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear the cached Settings instance (useful in tests)."""
    get_settings.cache_clear()

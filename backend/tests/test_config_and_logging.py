"""Tests for settings validation, CORS safety, and secret redaction."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.logging import SecretMaskingFilter, redact_secrets


def test_settings_defaults_are_safe():
    settings = Settings(_env_file=None)
    assert settings.app_env == "development"
    assert settings.cors_origins_list == ["http://localhost:3000"]
    assert settings.llm_configured is False
    assert settings.effective_qdrant_url == "http://localhost:6333"
    assert settings.complete_years_set == {2021, 2022}


def test_production_rejects_wildcard_cors():
    with pytest.raises(ValidationError, match="wildcard"):
        Settings(
            _env_file=None,
            app_env="production",
            cors_origins="*",
            database_url="postgresql+asyncpg://user:pass@db:5432/aerosafe",
        )


def test_production_accepts_explicit_cors():
    settings = Settings(
        _env_file=None,
        app_env="production",
        cors_origins="https://aerosafe.example.com, https://admin.aerosafe.example.com",
        database_url="postgresql+asyncpg://user:pass@db:5432/aerosafe",
    )
    assert settings.cors_origins_list == [
        "https://aerosafe.example.com",
        "https://admin.aerosafe.example.com",
    ]
    assert settings.safe_database_target == "db:5432/aerosafe"
    assert "pass" not in settings.safe_database_target


def test_empty_qdrant_collection_rejected():
    with pytest.raises(ValidationError, match="QDRANT_COLLECTION"):
        Settings(_env_file=None, qdrant_collection="   ")


def test_empty_llm_env_strings_treated_as_unconfigured():
    settings = Settings(
        _env_file=None,
        llm_base_url="  ",
        llm_api_key="",
        llm_model="",
    )
    assert settings.llm_configured is False
    assert settings.llm_base_url is None


def test_llm_configured_when_all_fields_present():
    settings = Settings(
        _env_file=None,
        llm_base_url="https://api.example.com/v1",
        llm_api_key="sk-test-secret",
        llm_model="gpt-test",
    )
    assert settings.llm_configured is True


def test_redact_secrets_masks_credentials():
    raw = (
        "Connecting to postgresql+asyncpg://aerosafe:supersecret@db:5432/aerosafe "
        "with api_key=sk-123456 and Bearer abc.def.ghi"
    )
    masked = redact_secrets(raw)
    assert "supersecret" not in masked
    assert "sk-123456" not in masked
    assert "abc.def.ghi" not in masked
    assert "aerosafe:***@db:5432/aerosafe" in masked


def test_secret_masking_filter_scrubs_log_record():
    flt = SecretMaskingFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="token=%s password=%s",
        args=("my-secret-token", "my-pass"),
        exc_info=None,
    )
    assert flt.filter(record) is True
    rendered = record.getMessage()
    assert "my-secret-token" not in rendered
    assert "my-pass" not in rendered

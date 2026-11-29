import os
import pytest
from backend.app.config import get_settings, Settings

def test_default_settings():
    settings = Settings(_env_file=None)
    assert settings.input_token_budget == 16000
    assert settings.max_output_tokens == 512
    assert settings.thinking_level == "low"
    assert settings.max_input_chars == 4000
    assert settings.session_idle_minutes == 30
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.model_context_limit == 1_048_576
    assert settings.model_max_sync_output == 65_536
    assert settings.retry_max_attempts == 3
    assert settings.retry_base_delay_seconds == 0.5
    assert settings.retry_max_delay_seconds == 4.0
    assert settings.session_store == "memory"
    assert settings.pg_schema == "public"
    assert settings.pg_pool_min == 1
    assert settings.pg_pool_max == 10


def test_unified_context_validation():
    settings = get_settings()
    assert settings.input_token_budget + settings.max_output_tokens <= settings.model_context_limit


def test_custom_output_tokens_override(monkeypatch):
    monkeypatch.setenv("GEMINI_MAX_OUTPUT_TOKENS", "1024")
    settings = Settings(_env_file=None)
    assert settings.max_output_tokens == 1024


def test_single_gemini_api_key_only_no_pool_methods(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  single-secret-key  ")
    settings = Settings(_env_file=None)
    assert settings.get_api_key() == "single-secret-key"
    assert not hasattr(settings, "get_api_keys")
    assert not hasattr(settings, "key_cooldown_seconds")
    assert not hasattr(settings, "fallback_models")
    assert settings.gemini_model == "gemini-3.5-flash-lite"


def test_unsupported_model_without_documented_limits_fails_validation():
    with pytest.raises(ValueError, match="documented limit metadata"):
        Settings(_env_file=None, gemini_model="unsupported-custom-model")


def test_unsupported_model_with_documented_limits_succeeds():
    settings = Settings(
        _env_file=None,
        gemini_model="custom-gemini-test",
        model_context_limit=32_768,
        model_max_sync_output=4_096,
        input_token_budget=16_000,
        max_output_tokens=512,
    )
    assert settings.model_context_limit == 32_768
    assert settings.model_max_sync_output == 4_096


def test_budget_exceeding_model_context_or_output_limit_fails_validation():
    with pytest.raises(ValueError, match="exceeds"):
        Settings(_env_file=None, input_token_budget=1_048_500, max_output_tokens=512)

    with pytest.raises(ValueError, match="max_output_tokens"):
        Settings(_env_file=None, max_output_tokens=70_000)


def test_defaults_include_system_instruction_and_deadlines():
    settings = Settings(_env_file=None)
    assert "Fathy" in settings.system_instruction
    assert "gemini" not in settings.system_instruction.lower()
    assert settings.token_count_timeout_seconds > 0
    assert settings.generation_timeout_seconds > 0
    assert settings.max_sessions >= 1
    assert settings.max_request_ledger_entries >= 1


def test_retry_and_idle_expiry_validation():
    zero_idle = Settings(_env_file=None, session_idle_minutes=0)
    assert zero_idle.session_idle_minutes == 0

    with pytest.raises(ValueError):
        Settings(_env_file=None, session_idle_minutes=-1)

    with pytest.raises(ValueError):
        Settings(_env_file=None, retry_max_attempts=0)

    with pytest.raises(ValueError):
        Settings(_env_file=None, retry_base_delay_seconds=5.0, retry_max_delay_seconds=2.0)


def test_postgres_store_settings_and_schema_validation():
    with pytest.raises(ValueError):
        Settings(_env_file=None, session_store="postgres")

    with pytest.raises(ValueError):
        Settings(
            _env_file=None,
            session_store="postgres",
            database_url="postgresql://u:p@localhost:5432/db",
            pg_schema="public; DROP TABLE chat_sessions;",
        )

    settings = Settings(
        _env_file=None,
        session_store="postgres",
        postgres_host="127.0.0.1",
        postgres_port=5432,
        postgres_db="fathy_chat",
        postgres_user="fathy",
        postgres_password="pw",
        pg_schema="custom_schema",
    )
    assert settings.pg_schema == "custom_schema"
    assert settings.get_database_dsn() == "postgresql://fathy:pw@127.0.0.1:5432/fathy_chat"

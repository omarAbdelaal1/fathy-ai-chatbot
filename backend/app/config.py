import re
from functools import lru_cache
from typing import Literal, Optional
from urllib.parse import quote_plus
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PG_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Verified documented limits per supported model: (context_window, max_sync_output)
DOCUMENTED_MODEL_LIMITS: dict[str, tuple[int, int]] = {
    "gemini-3.5-flash-lite": (1_048_576, 65_536),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Single API Key & Model Settings (no multi-key pool or fallback models)
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", validation_alias="GEMINI_MODEL")

    # Reasoning / Thinking configuration
    thinking_level: str = Field(default="low", validation_alias="GEMINI_THINKING_LEVEL")
    max_output_tokens: int = Field(default=512, validation_alias="GEMINI_MAX_OUTPUT_TOKENS")

    # Application Settings & Budgets (distinct from assignment/model limits)
    input_token_budget: int = Field(default=16000, validation_alias="APP_INPUT_TOKEN_BUDGET")
    max_input_chars: int = Field(default=4000, validation_alias="APP_MAX_INPUT_CHARS")
    session_idle_minutes: int = Field(default=30, validation_alias="APP_SESSION_IDLE_MINUTES")
    system_instruction: str = Field(
        default="You are Fathy, a helpful, accurate assistant. Answer clearly and concisely.",
        validation_alias="APP_SYSTEM_INSTRUCTION",
    )

    # Operational deadlines, transient single-key backoff & session bounds
    token_count_timeout_seconds: float = Field(default=15.0, validation_alias="APP_TOKEN_COUNT_TIMEOUT_SECONDS")
    generation_timeout_seconds: float = Field(default=60.0, validation_alias="APP_GENERATION_TIMEOUT_SECONDS")
    retry_max_attempts: int = Field(default=3, validation_alias="APP_RETRY_MAX_ATTEMPTS")
    retry_base_delay_seconds: float = Field(default=0.5, validation_alias="APP_RETRY_BASE_DELAY_SECONDS")
    retry_max_delay_seconds: float = Field(default=4.0, validation_alias="APP_RETRY_MAX_DELAY_SECONDS")
    max_sessions: int = Field(default=1000, validation_alias="APP_MAX_SESSIONS")
    max_request_ledger_entries: int = Field(default=64, validation_alias="APP_MAX_REQUEST_LEDGER_ENTRIES")
    session_sweep_interval_seconds: int = Field(default=60, validation_alias="APP_SESSION_SWEEP_INTERVAL_SECONDS")

    # Session Storage Backend ("memory" fast path by default, or "postgres" JSONB)
    session_store: Literal["memory", "postgres"] = Field(default="memory", validation_alias="APP_SESSION_STORE")
    database_url: str = Field(default="", validation_alias="DATABASE_URL")
    postgres_host: str = Field(default="127.0.0.1", validation_alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, validation_alias="POSTGRES_PORT")
    postgres_db: str = Field(default="", validation_alias="POSTGRES_DB")
    postgres_user: str = Field(default="", validation_alias="POSTGRES_USER")
    postgres_password: str = Field(default="", validation_alias="POSTGRES_PASSWORD")
    pg_schema: str = Field(default="public", validation_alias="APP_PG_SCHEMA")
    pg_pool_min: int = Field(default=1, validation_alias="APP_PG_POOL_MIN")
    pg_pool_max: int = Field(default=10, validation_alias="APP_PG_POOL_MAX")

    # Model limits (resolved from DOCUMENTED_MODEL_LIMITS or required explicitly for custom models)
    model_context_limit: Optional[int] = Field(default=None, validation_alias="GEMINI_MODEL_CONTEXT_LIMIT")
    model_max_sync_output: Optional[int] = Field(default=None, validation_alias="GEMINI_MODEL_MAX_OUTPUT_LIMIT")

    @model_validator(mode="after")
    def validate_model_limits_and_budgets(self) -> "Settings":
        documented = DOCUMENTED_MODEL_LIMITS.get(self.gemini_model)
        if documented is not None:
            if self.model_context_limit is None:
                self.model_context_limit = documented[0]
            if self.model_max_sync_output is None:
                self.model_max_sync_output = documented[1]
        elif self.model_context_limit is None or self.model_max_sync_output is None:
            raise ValueError(
                f"Unsupported model '{self.gemini_model}' requires documented limit metadata "
                "(GEMINI_MODEL_CONTEXT_LIMIT and GEMINI_MODEL_MAX_OUTPUT_LIMIT)."
            )

        if self.input_token_budget <= 0 or self.max_output_tokens <= 0 or self.max_input_chars <= 0:
            raise ValueError("Budget and length settings must be positive integers.")
        if self.session_idle_minutes < 0:
            raise ValueError("APP_SESSION_IDLE_MINUTES cannot be negative (use 0 to disable expiry).")
        if self.max_sessions <= 0 or self.max_request_ledger_entries <= 0:
            raise ValueError("Session limits must be positive integers.")
        if self.token_count_timeout_seconds <= 0 or self.generation_timeout_seconds <= 0:
            raise ValueError("Timeout deadlines must be positive.")
        if self.retry_max_attempts < 1:
            raise ValueError("APP_RETRY_MAX_ATTEMPTS must be at least 1.")
        if self.retry_base_delay_seconds < 0 or self.retry_max_delay_seconds < self.retry_base_delay_seconds:
            raise ValueError("Retry backoff bounds must satisfy 0 <= base <= max.")
        if not _PG_IDENTIFIER_RE.fullmatch(self.pg_schema):
            raise ValueError("APP_PG_SCHEMA must be a valid PostgreSQL identifier.")
        if self.pg_pool_min < 1 or self.pg_pool_max < self.pg_pool_min:
            raise ValueError("PostgreSQL pool bounds must satisfy 1 <= min <= max.")
        if self.session_store == "postgres" and not self.get_database_dsn():
            raise ValueError(
                "DATABASE_URL or POSTGRES_DB/POSTGRES_USER/POSTGRES_PASSWORD are required when APP_SESSION_STORE=postgres."
            )

        if self.max_output_tokens > self.model_max_sync_output:
            raise ValueError(
                f"Configured max_output_tokens ({self.max_output_tokens}) exceeds documented model limit "
                f"({self.model_max_sync_output}) for '{self.gemini_model}'."
            )
        if self.input_token_budget + self.max_output_tokens > self.model_context_limit:
            raise ValueError(
                f"Configured unified budget ({self.input_token_budget} + {self.max_output_tokens}) exceeds "
                f"model context window ({self.model_context_limit}) for '{self.gemini_model}'."
            )
        return self

    def get_api_key(self) -> str:
        """Return the single configured Gemini API key (stripped)."""
        return self.gemini_api_key.strip()

    def get_database_dsn(self) -> str:
        """Return DATABASE_URL or compose a DSN from individual POSTGRES_* variables."""
        if self.database_url and self.database_url.strip():
            return self.database_url.strip()
        if (
            self.postgres_host.strip()
            and self.postgres_db.strip()
            and self.postgres_user.strip()
            and self.postgres_password.strip()
        ):
            user = quote_plus(self.postgres_user.strip())
            password = quote_plus(self.postgres_password.strip())
            host = self.postgres_host.strip()
            db = quote_plus(self.postgres_db.strip())
            return f"postgresql://{user}:{password}@{host}:{self.postgres_port}/{db}"
        return ""

    def validate_unified_budget(self) -> bool:
        """Validate candidate input budget + max output tokens against provider context window."""
        assert self.model_context_limit is not None
        return (self.input_token_budget + self.max_output_tokens) <= self.model_context_limit


@lru_cache
def get_settings() -> Settings:
    return Settings()

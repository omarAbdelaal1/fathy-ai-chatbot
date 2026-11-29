import os
from typing import Any, Optional
import psycopg2
from psycopg2 import sql
import pytest

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.session_store import MemorySessionStore, PostgresSessionStore, SessionStore

TEST_PG_SCHEMA = "fathy_test"


def resolve_test_dsn(env_file: Any = ".env") -> str:
    env_dsn = os.environ.get("TEST_DATABASE_URL", "").strip()
    if env_dsn:
        return env_dsn
    base = Settings(_env_file=env_file, session_store="memory")
    configured_dsn = base.get_database_dsn()
    if configured_dsn:
        return configured_dsn
    fallback = Settings(
        _env_file=None,
        session_store="postgres",
        pg_schema=TEST_PG_SCHEMA,
        postgres_host=base.postgres_host or "127.0.0.1",
        postgres_port=base.postgres_port or 5432,
        postgres_db=base.postgres_db or "fathy_chat",
        postgres_user=base.postgres_user or "fathy",
        postgres_password=base.postgres_password or "fathy_dev_password",
    )
    return fallback.get_database_dsn()


def truncate_test_table(dsn: str, schema: str = TEST_PG_SCHEMA) -> None:
    conn = psycopg2.connect(dsn)
    try:
        with conn.cursor() as cur:
            cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema)))
            cur.execute(
                sql.SQL(
                    """
                    CREATE TABLE IF NOT EXISTS {} (
                        session_id UUID PRIMARY KEY,
                        message JSONB NOT NULL DEFAULT '[]'::jsonb,
                        context JSONB NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        last_activity TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
                ).format(sql.Identifier(schema, "chat_sessions"))
            )
            cur.execute(sql.SQL("TRUNCATE TABLE {}").format(sql.Identifier(schema, "chat_sessions")))
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def postgres_store_factory():
    dsn = resolve_test_dsn()
    created_stores: list[PostgresSessionStore] = []
    truncate_test_table(dsn, TEST_PG_SCHEMA)

    def _factory() -> PostgresSessionStore:
        store = PostgresSessionStore(
            dsn=dsn,
            schema=TEST_PG_SCHEMA,
            min_conn=1,
            max_conn=5,
        )
        created_stores.append(store)
        return store

    yield _factory

    for st in created_stores:
        if getattr(st, "_pool", None) is not None:
            st._pool.closeall()
            st._pool = None
    truncate_test_table(dsn, TEST_PG_SCHEMA)


@pytest.fixture(params=["memory", "postgres"])
def store_kind(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def app_factory(store_kind: str, request: pytest.FixtureRequest):
    created_stores: list[SessionStore] = []
    pg_dsn: Optional[str] = None
    if store_kind == "postgres":
        pg_dsn = resolve_test_dsn()
        truncate_test_table(pg_dsn, TEST_PG_SCHEMA)

    def _build(gemini_service: Any = None, **setting_overrides: Any):
        if store_kind == "postgres":
            assert pg_dsn is not None
            settings = Settings(
                _env_file=None,
                session_store="postgres",
                database_url=pg_dsn,
                pg_schema=TEST_PG_SCHEMA,
                pg_pool_min=1,
                pg_pool_max=5,
                **setting_overrides,
            )
            store: SessionStore = PostgresSessionStore(
                dsn=pg_dsn,
                schema=TEST_PG_SCHEMA,
                min_conn=1,
                max_conn=5,
            )
        else:
            settings = Settings(
                _env_file=None,
                session_store="memory",
                **setting_overrides,
            )
            store = MemorySessionStore()

        created_stores.append(store)
        return create_app(gemini_service=gemini_service, settings=settings, session_store=store)

    yield _build

    for st in created_stores:
        if isinstance(st, PostgresSessionStore) and getattr(st, "_pool", None) is not None:
            st._pool.closeall()
            st._pool = None
    if pg_dsn is not None:
        truncate_test_table(pg_dsn, TEST_PG_SCHEMA)

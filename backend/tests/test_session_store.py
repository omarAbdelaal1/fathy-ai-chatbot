import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock
import pytest

from backend.app.config import Settings
from backend.app.schemas import ContextMetadata, Message, Role
from backend.app.session_store import (
    MemorySessionStore,
    PostgresSessionStore,
    SessionStoreError,
    StoredSessionRecord,
    create_session_store,
    deserialize_messages_from_storage,
    serialize_messages_for_storage,
)


def _sample_record(session_id: str = "11111111-1111-4111-8111-111111111111") -> StoredSessionRecord:
    now = datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc)
    return StoredSessionRecord(
        session_id=session_id,
        created_at=now,
        last_activity=now,
        messages=[
            Message(role=Role.USER, content="My name is Vipin.", timestamp=now),
            Message(role=Role.ASSISTANT, content="Hello Vipin!", timestamp=now),
        ],
        context=ContextMetadata(
            configured_input_budget=16000,
            configured_max_output_tokens=512,
            last_successful_prompt_tokens=20,
            retained_complete_turns=1,
            pairs_pruned_on_request=0,
            finish_reason="STOP",
            model_used="gemini-3.5-flash-lite",
        ),
    )


def test_serialize_and_deserialize_role_and_parts_format():
    now = datetime(2026, 11, 29, 0, 0, tzinfo=timezone.utc)
    msgs = [
        Message(role=Role.USER, content="Hello", timestamp=now),
        Message(role=Role.ASSISTANT, content="Hi there", timestamp=now),
    ]
    serialized = serialize_messages_for_storage(msgs)
    assert serialized == [
        {"role": "user", "parts": [{"text": "Hello"}], "timestamp": now.isoformat()},
        {"role": "model", "parts": [{"text": "Hi there"}], "timestamp": now.isoformat()},
    ]

    restored = deserialize_messages_from_storage(serialized)
    assert len(restored) == 2
    assert restored[0].role == Role.USER and restored[0].content == "Hello"
    assert restored[1].role == Role.ASSISTANT and restored[1].content == "Hi there"


def test_create_session_store_factory_selects_memory_or_postgres():
    mem_settings = Settings(_env_file=None, session_store="memory")
    mem_store = create_session_store(mem_settings)
    assert isinstance(mem_store, MemorySessionStore)

    pg_settings = Settings(
        _env_file=None,
        session_store="postgres",
        database_url="postgresql://fathy:pw@127.0.0.1:5432/fathy_chat",
        pg_schema="custom_schema",
        pg_pool_min=2,
        pg_pool_max=5,
    )
    pg_store = create_session_store(pg_settings)
    assert isinstance(pg_store, PostgresSessionStore)
    assert pg_store.schema == "custom_schema"


@pytest.mark.asyncio
async def test_postgres_store_rejects_non_uuid_and_wraps_db_errors():
    mock_pool = MagicMock()
    store = PostgresSessionStore(
        dsn="postgresql://fathy:pw@127.0.0.1:5432/fathy_chat",
        pool_factory=lambda *a, **kw: mock_pool,
    )
    await store.initialize()
    mock_pool.getconn.reset_mock()

    # Non-UUID session IDs safely return None/False without querying Postgres
    assert await store.get_session("not-a-valid-uuid") is None
    assert await store.delete_session("not-a-valid-uuid") is False
    assert mock_pool.getconn.call_count == 0

    # Pool/DB errors raise SessionStoreError rather than leaking driver details
    mock_pool.getconn.side_effect = RuntimeError("connection reset")
    with pytest.raises(SessionStoreError):
        await store.save_session(_sample_record())


@pytest.mark.asyncio
async def test_postgres_store_sql_execution_and_jsonb_roundtrip_with_fake_pool():
    executed: list[tuple[str, Any]] = []
    rec = _sample_record("33333333-3333-4333-8333-333333333333")
    stored_rows: dict[str, tuple] = {}

    class FakeCursor:
        def __init__(self):
            self.rowcount = 0
            self._one = None

        def execute(self, query, params=None):
            q_str = str(query)
            executed.append((q_str, params))
            if "INSERT INTO" in q_str:
                sid, msg_json, ctx_json, created_at, last_act = params
                stored_rows[str(sid)] = (
                    str(sid),
                    msg_json.adapted,
                    ctx_json.adapted if ctx_json else None,
                    created_at,
                    last_act,
                )
                self.rowcount = 1
            elif "SELECT session_id::text" in q_str:
                sid = str(params[0])
                self._one = stored_rows.get(sid)
            elif "UPDATE" in q_str and "SET message" in q_str:
                msg_json, ctx_json, last_act, sid = params
                sid = str(sid)
                if sid in stored_rows:
                    old = stored_rows[sid]
                    stored_rows[sid] = (
                        sid,
                        msg_json.adapted,
                        ctx_json.adapted if ctx_json else None,
                        old[3],
                        last_act,
                    )
                    self.rowcount = 1
                else:
                    self.rowcount = 0
            elif "SELECT COUNT(*)" in q_str:
                self._one = (len(stored_rows),)
            elif "DELETE FROM" in q_str and "session_id = %s::uuid" in q_str:
                existed = stored_rows.pop(str(params[0]), None) is not None
                self.rowcount = 1 if existed else 0

        def fetchone(self):
            return self._one

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class FakeConn:
        def cursor(self):
            return FakeCursor()

        def commit(self):
            pass

        def rollback(self):
            pass

    class FakePool:
        def getconn(self):
            return FakeConn()

        def putconn(self, conn):
            pass

        def closeall(self):
            pass

    store = PostgresSessionStore(
        dsn="postgresql://fathy:pw@127.0.0.1:5432/fathy_chat",
        schema="custom_pg",
        pool_factory=lambda *a, **kw: FakePool(),
    )
    await store.initialize()
    await store.create_session(rec)
    await store.save_session(rec)
    loaded = await store.get_session(rec.session_id)
    assert loaded is not None
    assert loaded.messages[1].role == Role.ASSISTANT
    assert loaded.messages[1].content == "Hello Vipin!"
    assert await store.count_active(None) == 1
    assert await store.delete_session(rec.session_id) is True
    with pytest.raises(SessionStoreError):
        await store.save_session(rec)
    await store.close()


def test_resolve_test_dsn_respects_env_file_over_fallback_defaults(monkeypatch, tmp_path):
    from backend.tests.conftest import resolve_test_dsn

    env_file = tmp_path / ".env.test"
    env_file.write_text(
        "POSTGRES_HOST=127.0.0.1\n"
        "POSTGRES_PORT=5544\n"
        "POSTGRES_DB=custom_env_db\n"
        "POSTGRES_USER=custom_env_user\n"
        "POSTGRES_PASSWORD=custom-env-pw\n",
        encoding="utf-8",
    )
    for var in ("TEST_DATABASE_URL", "DATABASE_URL", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_PORT"):
        monkeypatch.delenv(var, raising=False)

    dsn = resolve_test_dsn(env_file=env_file)
    assert dsn == "postgresql://custom_env_user:custom-env-pw@127.0.0.1:5544/custom_env_db"


@pytest.mark.asyncio
@pytest.mark.parametrize("store_kind", ["memory", "postgres"])
async def test_session_store_contract_crud_prune_and_expiry(store_kind: str, request: pytest.FixtureRequest):
    if store_kind == "memory":
        store = MemorySessionStore()
    else:
        factory = request.getfixturevalue("postgres_store_factory")
        store = factory()
    await store.initialize()
    try:
        rec = _sample_record("22222222-2222-4222-8222-222222222222")
        await store.create_session(
            StoredSessionRecord(
                session_id=rec.session_id,
                created_at=rec.created_at,
                last_activity=rec.last_activity,
                messages=[],
                context=None,
            )
        )
        await store.save_session(rec)

        loaded = await store.get_session(rec.session_id)
        assert loaded is not None
        assert len(loaded.messages) == 2
        assert loaded.messages[1].role == Role.ASSISTANT
        assert loaded.messages[1].content == "Hello Vipin!"
        assert loaded.context is not None and loaded.context.retained_complete_turns == 1

        # FIFO overwrite: pruned history replaces previous message array cleanly
        later = rec.last_activity + timedelta(minutes=5)
        await store.save_session(
            StoredSessionRecord(
                session_id=rec.session_id,
                created_at=rec.created_at,
                last_activity=later,
                messages=[
                    Message(role=Role.USER, content="Turn 2", timestamp=later),
                    Message(role=Role.ASSISTANT, content="Reply 2", timestamp=later),
                ],
                context=ContextMetadata(
                    configured_input_budget=16000,
                    configured_max_output_tokens=512,
                    last_successful_prompt_tokens=15,
                    retained_complete_turns=1,
                    pairs_pruned_on_request=1,
                    finish_reason="STOP",
                ),
            )
        )
        reloaded = await store.get_session(rec.session_id)
        assert reloaded is not None
        assert [m.content for m in reloaded.messages] == ["Turn 2", "Reply 2"]

        assert await store.count_active(cutoff=later - timedelta(minutes=1)) == 1
        assert await store.sweep_expired(cutoff=later + timedelta(minutes=1)) == 1
        assert await store.get_session(rec.session_id) is None

        # Saving into a deleted session must not resurrect it
        with pytest.raises(SessionStoreError):
            await store.save_session(rec)
    finally:
        await store.close()

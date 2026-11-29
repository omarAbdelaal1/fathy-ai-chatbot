import asyncio
import pytest
from datetime import datetime, timezone, timedelta
from backend.app.session_manager import SessionManager, SessionState
from backend.app.schemas import Message, Role

@pytest.mark.asyncio
async def test_create_and_get_session():
    manager = SessionManager(idle_timeout_minutes=30)
    session = manager.create_session()
    assert session.session_id is not None
    assert session.version == 1
    assert session.messages == []
    
    fetched = manager.get_session(session.session_id)
    assert fetched is session

@pytest.mark.asyncio
async def test_session_idle_expiry():
    manager = SessionManager(idle_timeout_minutes=30)
    session = manager.create_session()
    session_id = session.session_id

    # Artificially set last_activity to 31 minutes ago
    session.last_activity = datetime.now(timezone.utc) - timedelta(minutes=31)

    fetched = manager.get_session(session_id)
    assert fetched is None
    assert session_id not in manager.sessions

@pytest.mark.asyncio
async def test_session_version_invalidation_on_delete():
    manager = SessionManager(idle_timeout_minutes=30)
    session = manager.create_session()
    session_id = session.session_id
    initial_version = session.version

    # Simulate in-flight lock held by background worker
    async with session.lock:
        manager.delete_session(session_id)
        assert session.version == -1
    
    assert manager.get_session(session_id) is None

@pytest.mark.asyncio
async def test_session_serialization_locks_per_session():
    manager = SessionManager()
    session1 = manager.create_session()
    session2 = manager.create_session()

    execution_order = []

    async def op1():
        async with session1.lock:
            execution_order.append("op1_start")
            await asyncio.sleep(0.05)
            execution_order.append("op1_end")

    async def op2():
        # Different session should not be blocked by session1 lock
        async with session2.lock:
            execution_order.append("op2_start")
            await asyncio.sleep(0.01)
            execution_order.append("op2_end")

    await asyncio.gather(op1(), op2())

    assert "op1_start" in execution_order
    assert "op2_start" in execution_order
    # op2 should finish before op1 because session locks are independent
    assert execution_order.index("op2_end") < execution_order.index("op1_end")


@pytest.mark.asyncio
async def test_active_session_cap_enforced_after_sweeping_expired():
    from backend.app.session_manager import SessionCapacityExceededError

    manager = SessionManager(idle_timeout_minutes=30, max_sessions=2)
    s1 = manager.create_session()
    s2 = manager.create_session()

    with pytest.raises(SessionCapacityExceededError):
        manager.create_session()

    # Expiring s1 frees a slot automatically on next create
    s1.last_activity = datetime.now(timezone.utc) - timedelta(minutes=31)
    s3 = manager.create_session()
    assert s3.session_id in manager.sessions
    assert s1.session_id not in manager.sessions
    assert s2.session_id in manager.sessions


@pytest.mark.asyncio
async def test_bounded_request_ledger_evicts_oldest_entries():
    manager = SessionManager(max_ledger_entries=2)
    session = manager.create_session()
    manager.record_completed_request(session, "r1", "c1", {"ok": 1})
    manager.record_completed_request(session, "r2", "c2", {"ok": 2})
    manager.record_completed_request(session, "r3", "c3", {"ok": 3})

    assert list(session.request_ledger.keys()) == ["r2", "r3"]


@pytest.mark.asyncio
async def test_is_current_verifies_identity_version_and_expiry():
    manager = SessionManager(idle_timeout_minutes=30)
    s1 = manager.create_session()
    assert manager.is_current(s1, expected_version=1) is True
    assert manager.is_current(s1, expected_version=2) is False

    # Simulate replacement with same session_id key (identity check)
    s_fake = manager.create_session()
    manager.sessions[s1.session_id] = s_fake
    assert manager.is_current(s1, expected_version=1) is False

    # Restore and expire
    manager.sessions[s1.session_id] = s1
    s1.last_activity = datetime.now(timezone.utc) - timedelta(minutes=31)
    assert manager.is_current(s1, expected_version=1) is False


@pytest.mark.asyncio
async def test_session_manager_hydrates_from_store_on_miss_and_respects_zero_idle_timeout():
    from backend.app.session_store import MemorySessionStore, SessionStoreError

    store = MemorySessionStore()
    manager1 = SessionManager(idle_timeout_minutes=0, store=store)
    await manager1.initialize()
    created = await manager1.create_session_async()

    await manager1.commit_turn_async(
        session=created,
        initial_version=created.version,
        pruned_history=[],
        clean_content="My name is Vipin.",
        result_text="Hello Vipin!",
        prompt_tokens=15,
        finish_reason="STOP",
        model_used="gemini-3.5-flash-lite",
        pairs_pruned=0,
        request_id="r-hydrate-1",
        raw_content="My name is Vipin.",
    )

    # Simulate process restart: new SessionManager with empty RAM cache backed by same store
    manager2 = SessionManager(idle_timeout_minutes=0, store=store)
    created_back = await manager2.get_session_async(created.session_id)
    assert created_back is not None
    assert [m.content for m in created_back.messages] == ["My name is Vipin.", "Hello Vipin!"]

    # idle_timeout_minutes=0 means session does not expire even with old last_activity
    created_back.last_activity = datetime.now(timezone.utc) - timedelta(days=7)
    still_valid = await manager2.get_session_async(created.session_id)
    assert still_valid is created_back


@pytest.mark.asyncio
async def test_session_manager_commit_rollback_when_store_fails():
    from unittest.mock import AsyncMock
    from backend.app.session_store import MemorySessionStore, SessionStoreError

    store = MemorySessionStore()
    manager = SessionManager(idle_timeout_minutes=30, store=store)
    session = await manager.create_session_async()

    store.save_session = AsyncMock(side_effect=SessionStoreError("db unreachable"))  # type: ignore[method-assign]
    with pytest.raises(SessionStoreError):
        await manager.commit_turn_async(
            session=session,
            initial_version=session.version,
            pruned_history=[],
            clean_content="Hello",
            result_text="Reply",
            prompt_tokens=10,
            finish_reason="STOP",
            model_used="gemini-3.5-flash-lite",
            pairs_pruned=0,
            request_id="req-db-fail",
            raw_content="Hello",
        )

    assert session.messages == []
    assert session.version == 1
    assert "req-db-fail" not in session.request_ledger


@pytest.mark.asyncio
async def test_concurrent_hydration_returns_single_shared_instance():
    from unittest.mock import AsyncMock
    from backend.app.session_store import MemorySessionStore, StoredSessionRecord

    store = MemorySessionStore()
    writer = SessionManager(idle_timeout_minutes=30, store=store)
    created = await writer.create_session_async()

    reader = SessionManager(idle_timeout_minutes=30, store=store)
    orig_get = store.get_session
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow_get(sid: str):
        entered.set()
        await release.wait()
        return await orig_get(sid)

    store.get_session = AsyncMock(side_effect=slow_get)  # type: ignore[method-assign]

    t1 = asyncio.create_task(reader.get_session_async(created.session_id))
    await entered.wait()
    t2 = asyncio.create_task(reader.get_session_async(created.session_id))
    await asyncio.sleep(0)
    release.set()

    s1, s2 = await asyncio.gather(t1, t2)
    assert s1 is not None and s1 is s2
    assert store.get_session.await_count == 1


@pytest.mark.asyncio
async def test_hydration_and_delete_race_never_resurrects_and_releases_locks():
    import gc
    from backend.app.session_store import MemorySessionStore

    store = MemorySessionStore()
    writer = SessionManager(idle_timeout_minutes=30, store=store)
    created = await writer.create_session_async()
    sid = created.session_id

    reader = SessionManager(idle_timeout_minutes=30, store=store)
    orig_get = store.get_session
    orig_delete = store.delete_session
    get_started = asyncio.Event()
    release_get = asyncio.Event()

    async def delayed_get(target_sid: str):
        rec = await orig_get(target_sid)
        get_started.set()
        await release_get.wait()
        return rec

    store.get_session = delayed_get  # type: ignore[method-assign]

    t_get = asyncio.create_task(reader.get_session_async(sid))
    await get_started.wait()
    t_del = asyncio.create_task(reader.delete_session_async(sid))
    await asyncio.sleep(0)
    release_get.set()

    await asyncio.gather(t_get, t_del)
    store.get_session = orig_get  # type: ignore[method-assign]
    store.delete_session = orig_delete  # type: ignore[method-assign]

    # Must NEVER leave a resurrected deleted session in RAM or store
    assert sid not in reader.sessions
    assert await reader.get_session_async(sid) is None

    # Cache misses on nonexistent IDs must not accumulate lock entries permanently
    for i in range(10):
        assert await reader.get_session_async(f"missing-{i}") is None
    gc.collect()
    assert len(reader._hydration_locks) == 0

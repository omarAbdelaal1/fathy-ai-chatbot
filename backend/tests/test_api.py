import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.gemini_client import (
    GenerationResult,
    ProviderConfigError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    StreamChunk,
    TokenBudgetExhaustedError,
)
from backend.app.session_store import SessionStoreError


@pytest.fixture
def mock_gemini_service():
    service = MagicMock()
    service.count_tokens = AsyncMock(return_value=25)
    service.generate_turn = AsyncMock(
        return_value=GenerationResult(
            text="Hello! How can I help you today?",
            prompt_tokens=25,
            finish_reason="STOP",
        )
    )
    return service


@pytest.mark.asyncio
async def test_session_crud_endpoints(app_factory, mock_gemini_service, store_kind):
    app = app_factory(gemini_service=mock_gemini_service)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/sessions")
        assert res.status_code == 200
        data = res.json()
        assert "session_id" in data
        assert data["storage_backend"] == store_kind
        assert data["session_idle_minutes"] == 30
        session_id = data["session_id"]

        get_res = await client.get(f"/api/sessions/{session_id}")
        assert get_res.status_code == 200
        snap = get_res.json()
        assert snap["session_id"] == session_id
        assert snap["messages"] == []
        assert snap["context"]["configured_input_budget"] == 16000
        assert snap["storage_backend"] == store_kind

        del_res = await client.delete(f"/api/sessions/{session_id}")
        assert del_res.status_code == 200
        assert del_res.json()["status"] == "deleted"

        post_del = await client.get(f"/api/sessions/{session_id}")
        assert post_del.status_code == 404
        assert post_del.json()["error"]["code"] == "SESSION_NOT_FOUND"


@pytest.mark.asyncio
async def test_malformed_uuid_session_id_returns_404_not_500(app_factory, mock_gemini_service):
    app = app_factory(gemini_service=mock_gemini_service)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        for bad_id in ("not-a-uuid", "12345", "'; DROP TABLE chat_sessions; --"):
            res = await client.get(f"/api/sessions/{bad_id}")
            assert res.status_code == 404
            assert res.json()["error"]["code"] == "SESSION_NOT_FOUND"

            msg_res = await client.post(
                f"/api/sessions/{bad_id}/messages",
                json={"request_id": "r1", "content": "Hello"},
            )
            assert msg_res.status_code == 404
            assert msg_res.json()["error"]["code"] == "SESSION_NOT_FOUND"


@pytest.mark.asyncio
async def test_send_message_transactional_commit(app_factory, mock_gemini_service):
    app = app_factory(gemini_service=mock_gemini_service)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/sessions")
        session_id = res.json()["session_id"]

        send_res = await client.post(
            f"/api/sessions/{session_id}/messages",
            json={"request_id": "req-1", "content": "My name is Vipin."},
        )
        assert send_res.status_code == 200
        payload = send_res.json()
        assert payload["user_message"]["content"] == "My name is Vipin."
        assert payload["model_message"]["content"] == "Hello! How can I help you today?"
        assert payload["context"]["retained_complete_turns"] == 1

        snap = (await client.get(f"/api/sessions/{session_id}")).json()
        assert len(snap["messages"]) == 2
        assert snap["messages"][0]["role"] == "user"
        assert snap["messages"][1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_idempotent_retry_and_differing_payload_conflict(app_factory, mock_gemini_service):
    app = app_factory(gemini_service=mock_gemini_service)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/sessions")
        session_id = res.json()["session_id"]

        res1 = await client.post(
            f"/api/sessions/{session_id}/messages",
            json={"request_id": "req-idem-1", "content": "Hello"},
        )
        assert res1.status_code == 200

        res2 = await client.post(
            f"/api/sessions/{session_id}/messages",
            json={"request_id": "req-idem-1", "content": "Hello"},
        )
        assert res2.status_code == 200
        assert res2.json() == res1.json()

        res3 = await client.post(
            f"/api/sessions/{session_id}/messages",
            json={"request_id": "req-idem-1", "content": "Different content"},
        )
        assert res3.status_code == 409
        assert res3.json()["error"]["code"] == "REQUEST_ID_CONFLICT"


@pytest.mark.asyncio
async def test_rollback_on_budget_exhaustion(app_factory, mock_gemini_service):
    mock_gemini_service.generate_turn = AsyncMock(
        side_effect=TokenBudgetExhaustedError("Model hit MAX_TOKENS finish reason")
    )
    app = app_factory(gemini_service=mock_gemini_service)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/sessions")
        session_id = res.json()["session_id"]

        fail_res = await client.post(
            f"/api/sessions/{session_id}/messages",
            json={"request_id": "req-fail-1", "content": "Reason heavily"},
        )
        assert fail_res.status_code == 422
        assert fail_res.json()["error"]["code"] == "TOKEN_BUDGET_EXHAUSTED"

        snap = (await client.get(f"/api/sessions/{session_id}")).json()
        assert len(snap["messages"]) == 0


@pytest.mark.asyncio
async def test_store_write_failure_rolls_back_turn_cleanly_503(app_factory, mock_gemini_service):
    app = app_factory(gemini_service=mock_gemini_service)
    app.state.session_manager.store.save_session = AsyncMock(  # type: ignore[method-assign]
        side_effect=SessionStoreError("PostgreSQL disk full")
    )
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]
        res = await client.post(
            f"/api/sessions/{sid}/messages",
            json={"request_id": "db-fail-1", "content": "Hello"},
        )
        assert res.status_code == 503
        assert res.json()["error"]["code"] == "SESSION_STORE_ERROR"

        snap = (await client.get(f"/api/sessions/{sid}")).json()
        assert snap["messages"] == []


@pytest.mark.asyncio
async def test_input_validation_blank_whitespace_and_over_limit(app_factory, mock_gemini_service):
    app = app_factory(gemini_service=mock_gemini_service)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        for bad in ("", "   \n\t  ", "a" * 4001):
            r = await client.post(
                f"/api/sessions/{sid}/messages",
                json={"request_id": f"bad-{len(bad)}", "content": bad},
            )
            assert r.status_code == 400
            assert r.json()["error"]["code"] == "INVALID_INPUT"

        assert mock_gemini_service.generate_turn.await_count == 0


@pytest.mark.asyncio
async def test_concurrent_same_request_id_joins_in_flight_operation(app_factory):
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_generate(history, content, **kwargs):
        started.set()
        await release.wait()
        return GenerationResult(text="Joined reply", prompt_tokens=12, finish_reason="STOP")

    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=12)
    mock_gemini.generate_turn = AsyncMock(side_effect=slow_generate)

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        t1 = asyncio.create_task(
            client.post(f"/api/sessions/{sid}/messages", json={"request_id": "same-1", "content": "Hi"})
        )
        await started.wait()

        t2 = asyncio.create_task(
            client.post(f"/api/sessions/{sid}/messages", json={"request_id": "same-1", "content": "Hi"})
        )
        t_conflict = await client.post(
            f"/api/sessions/{sid}/messages", json={"request_id": "same-1", "content": "Other"}
        )
        assert t_conflict.status_code == 409
        assert t_conflict.json()["error"]["code"] == "REQUEST_ID_CONFLICT"

        release.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r1.json() == r2.json()
        assert mock_gemini.generate_turn.await_count == 1


@pytest.mark.asyncio
async def test_clear_during_generation_prevents_commit(app_factory):
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_generate(history, content, **kwargs):
        started.set()
        await release.wait()
        return GenerationResult(text="Late reply", prompt_tokens=12, finish_reason="STOP")

    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=12)
    mock_gemini.generate_turn = AsyncMock(side_effect=slow_generate)

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        send_task = asyncio.create_task(
            client.post(f"/api/sessions/{sid}/messages", json={"request_id": "req-clear", "content": "Hello"})
        )
        await started.wait()

        del_res = await client.delete(f"/api/sessions/{sid}")
        assert del_res.status_code == 200

        release.set()
        send_res = await send_task
        assert send_res.status_code == 409
        assert send_res.json()["error"]["code"] == "SESSION_EXPIRED"
        assert (await client.get(f"/api/sessions/{sid}")).status_code == 404


@pytest.mark.asyncio
async def test_delete_during_store_save_returns_409_and_does_not_resurrect(app_factory, mock_gemini_service):
    app = app_factory(gemini_service=mock_gemini_service)
    manager = app.state.session_manager
    orig_save = manager.store.save_session
    save_entered = asyncio.Event()
    release_save = asyncio.Event()

    async def delayed_save(record):
        save_entered.set()
        await release_save.wait()
        return await orig_save(record)

    manager.store.save_session = delayed_save  # type: ignore[method-assign]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        send_task = asyncio.create_task(
            client.post(f"/api/sessions/{sid}/messages", json={"request_id": "req-del-save", "content": "Hi"})
        )
        await save_entered.wait()

        del_res = await client.delete(f"/api/sessions/{sid}")
        assert del_res.status_code == 200
        release_save.set()

        send_res = await send_task
        assert send_res.status_code == 409
        assert send_res.json()["error"]["code"] == "SESSION_EXPIRED"
        assert (await client.get(f"/api/sessions/{sid}")).status_code == 404


@pytest.mark.asyncio
async def test_expiry_during_generation_prevents_commit(app_factory):
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_generate(history, content, **kwargs):
        started.set()
        await release.wait()
        return GenerationResult(text="Too late", prompt_tokens=12, finish_reason="STOP")

    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=12)
    mock_gemini.generate_turn = AsyncMock(side_effect=slow_generate)

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        send_task = asyncio.create_task(
            client.post(f"/api/sessions/{sid}/messages", json={"request_id": "req-exp", "content": "Hello"})
        )
        await started.wait()

        app.state.session_manager.sessions[sid].last_activity = (
            datetime.now(timezone.utc) - timedelta(minutes=31)
        )
        release.set()

        send_res = await send_task
        assert send_res.status_code == 409
        assert send_res.json()["error"]["code"] == "SESSION_EXPIRED"


@pytest.mark.asyncio
async def test_rollback_on_token_count_failure_and_timeout_recovery(app_factory):
    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(side_effect=RuntimeError("count boom"))
    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)

    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        r_count_fail = await client.post(
            f"/api/sessions/{sid}/messages", json={"request_id": "r1", "content": "Hello"}
        )
        assert r_count_fail.status_code == 502
        assert r_count_fail.json()["error"]["code"] == "TOKEN_COUNT_FAILURE"

        mock_gemini.count_tokens = AsyncMock(return_value=10)
        mock_gemini.generate_turn = AsyncMock(side_effect=ProviderTimeoutError("timed out"))
        r_timeout = await client.post(
            f"/api/sessions/{sid}/messages", json={"request_id": "r2", "content": "Hello"}
        )
        assert r_timeout.status_code == 504
        assert r_timeout.json()["error"]["code"] == "TIMEOUT"

        mock_gemini.generate_turn = AsyncMock(
            return_value=GenerationResult(text="Recovered!", prompt_tokens=10, finish_reason="STOP")
        )
        r_ok = await client.post(
            f"/api/sessions/{sid}/messages", json={"request_id": "r3", "content": "Hello"}
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["model_message"]["content"] == "Recovered!"
        assert len((await client.get(f"/api/sessions/{sid}")).json()["messages"]) == 2


@pytest.mark.asyncio
async def test_503_provider_unavailable_and_config_error_envelopes(app_factory):
    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=10)
    mock_gemini.generate_turn = AsyncMock(side_effect=ProviderUnavailableError("503 high demand"))

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        r503 = await client.post(f"/api/sessions/{sid}/messages", json={"request_id": "r503", "content": "Hi"})
        assert r503.status_code == 503
        assert r503.json()["error"]["code"] == "PROVIDER_UNAVAILABLE"

        mock_gemini.generate_turn = AsyncMock(side_effect=ProviderConfigError("invalid key"))
        rcfg = await client.post(f"/api/sessions/{sid}/messages", json={"request_id": "rcfg", "content": "Hi"})
        assert rcfg.status_code == 502
        assert rcfg.json()["error"]["code"] == "CONFIGURATION_ERROR"


@pytest.mark.asyncio
async def test_active_model_metadata_exposed_in_context_and_snapshot(app_factory):
    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=15)
    mock_gemini.generate_turn = AsyncMock(
        return_value=GenerationResult(
            text="Direct reply!",
            prompt_tokens=15,
            finish_reason="STOP",
            model_used="gemini-3.5-flash-lite",
        )
    )
    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]
        res = await client.post(
            f"/api/sessions/{sid}/messages", json={"request_id": "m-1", "content": "Hello"}
        )
        assert res.status_code == 200
        ctx = res.json()["context"]
        assert ctx["model_used"] == "gemini-3.5-flash-lite"
        assert "fallback_from" not in ctx

        snap = (await client.get(f"/api/sessions/{sid}")).json()
        assert snap["context"]["model_used"] == "gemini-3.5-flash-lite"
        assert "fallback_from" not in snap["context"]


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:"):].strip()
            elif line.startswith("data:"):
                ev_data = line[len("data:"):].strip()
        if ev_data:
            events.append((ev_name, json.loads(ev_data)))
    return events


@pytest.mark.asyncio
async def test_stream_endpoint_emits_deltas_commits_and_replays_idempotently(app_factory):
    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=14)

    async def fake_stream(history, content, **kwargs):
        yield StreamChunk(delta="Hello ")
        yield StreamChunk(delta="Vipin!")
        yield StreamChunk(
            result=GenerationResult(
                text="Hello Vipin!",
                prompt_tokens=14,
                finish_reason="STOP",
                model_used="gemini-3.5-flash-lite",
            )
        )

    mock_gemini.stream_turn = fake_stream
    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        res = await client.post(
            f"/api/sessions/{sid}/messages/stream",
            json={"request_id": "s-req-1", "content": "My name is Vipin."},
        )
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse_events(res.text)
        assert [name for name, _ in events] == ["delta", "delta", "done"]
        assert events[0][1] == {"text": "Hello "}
        assert events[1][1] == {"text": "Vipin!"}
        assert events[2][1]["model_message"]["content"] == "Hello Vipin!"
        assert events[2][1]["context"]["retained_complete_turns"] == 1

        snap = (await client.get(f"/api/sessions/{sid}")).json()
        assert len(snap["messages"]) == 2
        assert snap["messages"][1]["content"] == "Hello Vipin!"

        replay_res = await client.post(
            f"/api/sessions/{sid}/messages/stream",
            json={"request_id": "s-req-1", "content": "My name is Vipin."},
        )
        assert replay_res.status_code == 200
        replay_events = _parse_sse_events(replay_res.text)
        assert replay_events[-1][0] == "done"
        assert replay_events[-1][1]["model_message"]["content"] == "Hello Vipin!"

        conflict = await client.post(
            f"/api/sessions/{sid}/messages/stream",
            json={"request_id": "s-req-1", "content": "Different prompt"},
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "REQUEST_ID_CONFLICT"


@pytest.mark.asyncio
async def test_stream_endpoint_emits_error_and_rolls_back_on_mid_stream_failure_or_delete(app_factory):
    started = asyncio.Event()
    release = asyncio.Event()

    async def failing_stream(history, content, **kwargs):
        yield StreamChunk(delta="Partial text ")
        raise TokenBudgetExhaustedError("MAX_TOKENS during reasoning")

    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=14)
    mock_gemini.stream_turn = failing_stream

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        res = await client.post(
            f"/api/sessions/{sid}/messages/stream",
            json={"request_id": "s-fail-1", "content": "Complex prompt"},
        )
        assert res.status_code == 200
        events = _parse_sse_events(res.text)
        assert events[0] == ("delta", {"text": "Partial text "})
        assert events[1][0] == "error"
        assert events[1][1]["error"]["code"] == "TOKEN_BUDGET_EXHAUSTED"

        snap = (await client.get(f"/api/sessions/{sid}")).json()
        assert snap["messages"] == []

        async def hanging_stream(history, content, **kwargs):
            yield StreamChunk(delta="Chunk 1 ")
            started.set()
            await release.wait()
            yield StreamChunk(
                result=GenerationResult(text="Chunk 1 done", prompt_tokens=14, finish_reason="STOP")
            )

        mock_gemini.stream_turn = hanging_stream
        stream_task = asyncio.create_task(
            client.post(
                f"/api/sessions/{sid}/messages/stream",
                json={"request_id": "s-del-1", "content": "Hold"},
            )
        )
        await started.wait()
        assert (await client.delete(f"/api/sessions/{sid}")).status_code == 200
        release.set()

        del_res = await stream_task
        del_events = _parse_sse_events(del_res.text)
        assert del_events[-1][0] == "error"
        assert del_events[-1][1]["error"]["code"] == "SESSION_EXPIRED"
        assert (await client.get(f"/api/sessions/{sid}")).status_code == 404


@pytest.mark.asyncio
async def test_same_session_ordering_serializes_distinct_requests(app_factory):
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    seen_histories = []

    async def ordered_generate(history, content, **kwargs):
        seen_histories.append(([m.content for m in history], content))
        if content == "First":
            first_started.set()
            await release_first.wait()
            return GenerationResult(text="Reply 1", prompt_tokens=10, finish_reason="STOP")
        return GenerationResult(text="Reply 2", prompt_tokens=20, finish_reason="STOP")

    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=10)
    mock_gemini.generate_turn = AsyncMock(side_effect=ordered_generate)

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        sid = (await client.post("/api/sessions")).json()["session_id"]

        t1 = asyncio.create_task(
            client.post(f"/api/sessions/{sid}/messages", json={"request_id": "ord-1", "content": "First"})
        )
        await first_started.wait()

        t2 = asyncio.create_task(
            client.post(f"/api/sessions/{sid}/messages", json={"request_id": "ord-2", "content": "Second"})
        )
        await asyncio.sleep(0)
        assert len(seen_histories) == 1

        release_first.set()
        r1, r2 = await asyncio.gather(t1, t2)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert seen_histories[1] == (["First", "Reply 1"], "Second")


@pytest.mark.asyncio
async def test_session_capacity_limit_returns_503(app_factory, mock_gemini_service):
    app = app_factory(gemini_service=mock_gemini_service, max_sessions=1)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post("/api/sessions")
        assert r1.status_code == 200
        r2 = await client.post("/api/sessions")
        assert r2.status_code == 503
        assert r2.json()["error"]["code"] == "SESSION_CAPACITY_EXCEEDED"


@pytest.mark.asyncio
async def test_same_session_ordering_and_different_session_independence(app_factory):
    events: list[str] = []
    s1_first_started = asyncio.Event()
    s1_first_release = asyncio.Event()

    async def ordered_generate(history, content, **kwargs):
        if content == "s1-first":
            events.append("s1-first-start")
            s1_first_started.set()
            await s1_first_release.wait()
            events.append("s1-first-end")
            return GenerationResult(text="r1", prompt_tokens=10, finish_reason="STOP")
        events.append(f"{content}-start")
        events.append(f"{content}-end")
        return GenerationResult(text=f"reply:{content}", prompt_tokens=10, finish_reason="STOP")

    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=10)
    mock_gemini.generate_turn = AsyncMock(side_effect=ordered_generate)

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        s1 = (await client.post("/api/sessions")).json()["session_id"]
        s2 = (await client.post("/api/sessions")).json()["session_id"]

        t_s1_first = asyncio.create_task(
            client.post(f"/api/sessions/{s1}/messages", json={"request_id": "r1", "content": "s1-first"})
        )
        await s1_first_started.wait()

        t_s1_second = asyncio.create_task(
            client.post(f"/api/sessions/{s1}/messages", json={"request_id": "r2", "content": "s1-second"})
        )
        r_s2 = await client.post(
            f"/api/sessions/{s2}/messages", json={"request_id": "r3", "content": "s2-independent"}
        )
        assert r_s2.status_code == 200
        assert events.index("s2-independent-end") >= 0
        assert "s1-second-start" not in events

        s1_first_release.set()
        r1, r2 = await asyncio.gather(t_s1_first, t_s1_second)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert events.index("s1-first-end") < events.index("s1-second-start")

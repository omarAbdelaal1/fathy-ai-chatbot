from unittest.mock import AsyncMock, MagicMock
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.gemini_client import GenerationResult


def _make_exam_gemini_mock():
    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=30)

    async def mock_generate(history, current_user_msg):
        if "My name is Vipin" in current_user_msg:
            return GenerationResult(text="Hello Vipin, nice to meet you!", prompt_tokens=20, finish_reason="STOP")
        if "poem" in current_user_msg:
            return GenerationResult(text="Silicon dreams and fiber light...", prompt_tokens=50, finish_reason="STOP")
        if "What is my name" in current_user_msg:
            has_name = any("Vipin" in m.content for m in history)
            assert has_name, "Model was not provided the prior turn containing the name!"
            return GenerationResult(text="Your name is Vipin.", prompt_tokens=70, finish_reason="STOP")
        return GenerationResult(text="Default response", prompt_tokens=20, finish_reason="STOP")

    mock_gemini.generate_turn = AsyncMock(side_effect=mock_generate)
    return mock_gemini


@pytest.mark.asyncio
async def test_decodelabs_memory_exam_three_turn_loop(app_factory, store_kind):
    """
    Validates the DecodeLabs Memory Exam benchmark across BOTH stores (`memory` and `postgres`),
    including an explicit app restart simulation before Turn 3 when running in `postgres` mode.
    """
    mock_gemini = _make_exam_gemini_mock()
    app1 = app_factory(gemini_service=mock_gemini)

    transport1 = ASGITransport(app=app1)
    async with AsyncClient(transport=transport1, base_url="http://test") as client1:
        res = await client1.post("/api/sessions")
        session_id = res.json()["session_id"]

        t1 = await client1.post(
            f"/api/sessions/{session_id}/messages",
            json={"request_id": "req-1", "content": "My name is Vipin."},
        )
        assert t1.status_code == 200
        assert "Hello Vipin" in t1.json()["model_message"]["content"]

        t2 = await client1.post(
            f"/api/sessions/{session_id}/messages",
            json={"request_id": "req-2", "content": "Write a short poem about tech."},
        )
        assert t2.status_code == 200

        if store_kind == "postgres":
            # Build a brand-new FastAPI app with empty RAM cache backed by the same PostgreSQL store
            app2 = app_factory(gemini_service=mock_gemini)
            assert app2.state.session_manager.sessions == {}
            async with AsyncClient(transport=ASGITransport(app=app2), base_url="http://test") as client2:
                restored = await client2.get(f"/api/sessions/{session_id}")
                assert restored.status_code == 200
                assert len(restored.json()["messages"]) == 4

                t3 = await client2.post(
                    f"/api/sessions/{session_id}/messages",
                    json={"request_id": "req-3", "content": "What is my name?"},
                )
                snap_res = await client2.get(f"/api/sessions/{session_id}")
        else:
            t3 = await client1.post(
                f"/api/sessions/{session_id}/messages",
                json={"request_id": "req-3", "content": "What is my name?"},
            )
            snap_res = await client1.get(f"/api/sessions/{session_id}")

        assert t3.status_code == 200
        assert "Vipin" in t3.json()["model_message"]["content"]

        snap = snap_res.json()
        assert len(snap["messages"]) == 6
        assert snap["context"]["retained_complete_turns"] == 3
        assert snap["context"]["pairs_pruned_on_request"] == 0


@pytest.mark.asyncio
async def test_fifo_pruning_under_tight_budget(app_factory, store_kind):
    """
    Validates that when candidate tokens exceed input budget, the oldest complete
    (user, assistant) pair is pruned and persisted window stays consistent across reloads.
    """
    mock_gemini = MagicMock()

    async def mock_count(formatted):
        return len(formatted) * 20

    mock_gemini.count_tokens = AsyncMock(side_effect=mock_count)
    mock_gemini.format_messages_for_provider = MagicMock(
        side_effect=lambda h, u: [{"role": "user"}] * (len(h) + 1)
    )
    mock_gemini.generate_turn = AsyncMock(
        return_value=GenerationResult(text="OK", prompt_tokens=40, finish_reason="STOP")
    )

    app = app_factory(gemini_service=mock_gemini, input_token_budget=65)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/sessions")
        session_id = res.json()["session_id"]

        r1 = await client.post(f"/api/sessions/{session_id}/messages", json={"request_id": "t1", "content": "Turn 1"})
        assert r1.status_code == 200
        assert r1.json()["context"]["pairs_pruned_on_request"] == 0

        r2 = await client.post(f"/api/sessions/{session_id}/messages", json={"request_id": "t2", "content": "Turn 2"})
        assert r2.status_code == 200
        assert r2.json()["context"]["pairs_pruned_on_request"] == 0

        r3 = await client.post(f"/api/sessions/{session_id}/messages", json={"request_id": "t3", "content": "Turn 3"})
        assert r3.status_code == 200
        assert r3.json()["context"]["pairs_pruned_on_request"] == 1
        assert r3.json()["context"]["retained_complete_turns"] == 2

        if store_kind == "postgres":
            app2 = app_factory(gemini_service=mock_gemini, input_token_budget=65)
            async with AsyncClient(transport=ASGITransport(app=app2), base_url="http://test") as client2:
                snap = (await client2.get(f"/api/sessions/{session_id}")).json()
        else:
            snap = (await client.get(f"/api/sessions/{session_id}")).json()

        assert len(snap["messages"]) == 4
        assert snap["messages"][0]["content"] == "Turn 2"
        assert snap["messages"][2]["content"] == "Turn 3"


@pytest.mark.asyncio
async def test_concurrency_isolation_between_sessions(app_factory):
    mock_gemini = MagicMock()
    mock_gemini.count_tokens = AsyncMock(return_value=10)
    mock_gemini.generate_turn = AsyncMock(
        side_effect=lambda h, u: GenerationResult(text=f"Echo: {u}", prompt_tokens=10, finish_reason="STOP")
    )

    app = app_factory(gemini_service=mock_gemini)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        s1 = (await client.post("/api/sessions")).json()["session_id"]
        s2 = (await client.post("/api/sessions")).json()["session_id"]

        await client.post(f"/api/sessions/{s1}/messages", json={"request_id": "s1-m1", "content": "Session 1 Msg"})
        await client.post(f"/api/sessions/{s2}/messages", json={"request_id": "s2-m1", "content": "Session 2 Msg"})

        snap1 = (await client.get(f"/api/sessions/{s1}")).json()
        snap2 = (await client.get(f"/api/sessions/{s2}")).json()

        assert snap1["messages"][0]["content"] == "Session 1 Msg"
        assert snap2["messages"][0]["content"] == "Session 2 Msg"
        assert len(snap1["messages"]) == 2
        assert len(snap2["messages"]) == 2

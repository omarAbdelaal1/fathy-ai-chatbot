import asyncio
import ssl
from unittest.mock import AsyncMock, MagicMock, patch
import certifi
import pytest
from google import genai
from google.genai import models, types

from backend.app.config import Settings
from backend.app.gemini_client import (
    EmptyOutputError,
    GeminiClientError,
    GeminiService,
    GenerationResult,
    ProviderConfigError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitExceededError,
    SafetyBlockedError,
    StreamChunk,
    TokenBudgetExhaustedError,
    build_ssl_context,
)
from backend.app.schemas import Message, Role


def _make_mock_client(reply_text: str = "OK", tokens: int = 10, error: Exception | None = None):
    client = MagicMock()
    count_res = MagicMock()
    count_res.total_tokens = tokens
    client.aio.models.count_tokens = AsyncMock(return_value=count_res)

    if error is not None:
        client.aio.models.generate_content = AsyncMock(side_effect=error)
    else:
        cand = MagicMock()
        cand.finish_reason = "STOP"
        resp = MagicMock()
        resp.text = reply_text
        resp.candidates = [cand]
        client.aio.models.generate_content = AsyncMock(return_value=resp)
    return client


def _make_ok_response(reply_text: str):
    cand = MagicMock()
    cand.finish_reason = "STOP"
    resp = MagicMock()
    resp.text = reply_text
    resp.candidates = [cand]
    return resp


def _make_stream_chunk(text: str | None, finish_reason: str | None = None, prompt_tokens: int | None = None):
    chunk = MagicMock()
    chunk.text = text
    if finish_reason is not None:
        cand = MagicMock()
        cand.finish_reason = finish_reason
        chunk.candidates = [cand]
    else:
        chunk.candidates = []
    if prompt_tokens is not None:
        usage = MagicMock()
        usage.prompt_token_count = prompt_tokens
        chunk.usage_metadata = usage
    else:
        chunk.usage_metadata = None
    return chunk


@pytest.mark.asyncio
async def test_thinking_config_sets_thinking_level_low():
    settings = Settings(_env_file=None, gemini_api_key="fake-test-key", thinking_level="low", max_output_tokens=512)
    mock_client = MagicMock()
    service = GeminiService(client=mock_client, settings=settings)

    config = service.get_generation_config()
    assert config["thinking_config"]["thinking_level"] == "low"
    assert "thinking_budget" not in config["thinking_config"]
    assert config["max_output_tokens"] == 512


@pytest.mark.asyncio
async def test_role_mapping_converts_assistant_to_model():
    settings = Settings(_env_file=None, gemini_api_key="fake-test-key")
    mock_client = MagicMock()
    service = GeminiService(client=mock_client, settings=settings)

    messages = [
        Message(role=Role.USER, content="Hello"),
        Message(role=Role.ASSISTANT, content="Hi"),
    ]
    formatted = service.format_messages_for_provider(messages, current_user_msg="How are you?")
    assert len(formatted) == 3
    assert formatted[0]["role"] == "user"
    assert formatted[0]["parts"][0]["text"] == "Hello"
    assert formatted[1]["role"] == "model"
    assert formatted[1]["parts"][0]["text"] == "Hi"
    assert formatted[2]["role"] == "user"
    assert formatted[2]["parts"][0]["text"] == "How are you?"


@pytest.mark.asyncio
async def test_finish_reason_max_tokens_raises_budget_exhausted_without_retry():
    settings = Settings(_env_file=None, gemini_api_key="fake-test-key", max_output_tokens=512, retry_max_attempts=3)
    mock_client = MagicMock()

    mock_count_res = MagicMock()
    mock_count_res.total_tokens = 45
    mock_client.aio.models.count_tokens = AsyncMock(return_value=mock_count_res)

    mock_candidate = MagicMock()
    mock_candidate.finish_reason = "MAX_TOKENS"
    mock_candidate.content.parts = []

    mock_response = MagicMock()
    mock_response.text = None
    mock_response.candidates = [mock_candidate]
    mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

    service = GeminiService(client=mock_client, settings=settings)

    with pytest.raises(TokenBudgetExhaustedError) as exc_info:
        await service.generate_turn([], "Complex reasoning problem")

    assert "MAX_TOKENS" in str(exc_info.value)
    assert mock_client.aio.models.generate_content.await_count == 1


@pytest.mark.asyncio
async def test_successful_generation_returns_result():
    settings = Settings(_env_file=None, gemini_api_key="fake-test-key", max_output_tokens=512)
    mock_client = _make_mock_client("Here is the answer.", tokens=15)

    service = GeminiService(client=mock_client, settings=settings)
    result = await service.generate_turn([], "Say hello")

    assert isinstance(result, GenerationResult)
    assert result.text == "Here is the answer."
    assert result.prompt_tokens == 15
    assert result.finish_reason == "STOP"
    assert result.model_used == "gemini-3.5-flash-lite"


def test_single_client_initialization_and_no_pool_attributes(monkeypatch):
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    settings = Settings(_env_file=None, gemini_api_key="single-key-only", generation_timeout_seconds=12.0)
    service = GeminiService(settings=settings)

    assert not hasattr(service, "_clients")
    assert not hasattr(service, "_rr_index")
    assert not hasattr(service, "_key_cooldown_until")
    assert not hasattr(service, "reserve_key_index")

    with patch("backend.app.gemini_client.genai.Client") as mock_ctor:
        client = service._ensure_client()

    assert client is service.client
    assert mock_ctor.call_count == 1
    kwargs = mock_ctor.call_args.kwargs
    assert kwargs["api_key"] == "single-key-only"
    http_opts = kwargs["http_options"]
    assert isinstance(http_opts.async_client_args["ssl"], ssl.SSLContext)
    assert http_opts.async_client_args["verify"] is http_opts.async_client_args["ssl"]
    assert http_opts.client_args["verify"] is http_opts.async_client_args["ssl"]
    assert http_opts.retry_options.attempts == 1
    assert http_opts.timeout == 12000


def test_build_ssl_context_respects_ssl_cert_file(monkeypatch):
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    ctx = build_ssl_context()
    assert type(ctx) is ssl.SSLContext


@pytest.mark.asyncio
async def test_system_instruction_passed_to_count_and_generate():
    settings = Settings(_env_file=None, gemini_api_key="k1", system_instruction="Be concise.")
    c1 = _make_mock_client("Short answer.")
    service = GeminiService(client=c1, settings=settings)

    res = await service.generate_turn([], "Hi")
    assert res.text == "Short answer."

    count_kwargs = c1.aio.models.count_tokens.call_args.kwargs
    dummy = genai.Client(api_key="test")
    models._CountTokensParameters_to_mldev(dummy._api_client, count_kwargs)

    assert count_kwargs["contents"][0]["parts"][0]["text"] == "Be concise."
    assert count_kwargs["contents"][1]["parts"][0]["text"] == "Hi"
    gen_cfg = c1.aio.models.generate_content.call_args.kwargs.get("config")
    assert gen_cfg["system_instruction"] == "Be concise."


@pytest.mark.asyncio
async def test_429_retries_with_exponential_backoff_and_jitter_then_recovers():
    settings = Settings(
        _env_file=None,
        gemini_api_key="k1",
        retry_max_attempts=3,
        retry_base_delay_seconds=0.5,
        retry_max_delay_seconds=4.0,
    )
    c1 = _make_mock_client("unused")
    c1.aio.models.generate_content = AsyncMock(
        side_effect=[
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            RuntimeError("429 quota exceeded"),
            _make_ok_response("Recovered on attempt 3"),
        ]
    )
    service = GeminiService(client=c1, settings=settings)

    uniform_caps: list[float] = []
    sleeps: list[float] = []

    def fake_uniform(low: float, high: float) -> float:
        uniform_caps.append(high)
        return round(high * 0.5, 4)

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    with (
        patch("backend.app.gemini_client.random.uniform", side_effect=fake_uniform),
        patch("backend.app.gemini_client.asyncio.sleep", side_effect=fake_sleep),
    ):
        res = await service.generate_turn([], "Hello")

    assert res.text == "Recovered on attempt 3"
    assert c1.aio.models.generate_content.await_count == 3
    assert uniform_caps == [0.5, 1.0]
    assert sleeps == [0.25, 0.5]


@pytest.mark.asyncio
async def test_503_and_504_exhaust_max_attempts_and_raise_clean_errors():
    settings = Settings(
        _env_file=None,
        gemini_api_key="k1",
        retry_max_attempts=3,
        retry_base_delay_seconds=0.2,
        retry_max_delay_seconds=1.0,
    )
    c503 = _make_mock_client(error=RuntimeError("503 UNAVAILABLE. High demand."))
    service_503 = GeminiService(client=c503, settings=settings)

    with (
        patch("backend.app.gemini_client.random.uniform", return_value=0.05),
        patch("backend.app.gemini_client.asyncio.sleep", new_callable=AsyncMock) as sleep_mock,
    ):
        with pytest.raises(ProviderUnavailableError, match="503"):
            await service_503.generate_turn([], "Hi")

    assert c503.aio.models.generate_content.await_count == 3
    assert sleep_mock.await_count == 2

    c504 = _make_mock_client(error=RuntimeError("504 DEADLINE_EXCEEDED"))
    service_504 = GeminiService(client=c504, settings=settings)
    with (
        patch("backend.app.gemini_client.random.uniform", return_value=0.05),
        patch("backend.app.gemini_client.asyncio.sleep", new_callable=AsyncMock) as sleep_504,
    ):
        with pytest.raises(ProviderTimeoutError):
            await service_504.generate_turn([], "Hi")

    assert c504.aio.models.generate_content.await_count == 3
    assert sleep_504.await_count == 2


@pytest.mark.asyncio
async def test_non_transient_errors_do_not_retry():
    settings = Settings(_env_file=None, gemini_api_key="k1", retry_max_attempts=3)
    c1 = _make_mock_client(error=RuntimeError("404 NOT_FOUND: models/missing is not found"))
    service = GeminiService(client=c1, settings=settings)

    with patch("backend.app.gemini_client.asyncio.sleep", new_callable=AsyncMock) as sleep_mock:
        with pytest.raises(ProviderConfigError):
            await service.generate_turn([], "Hi")

    assert c1.aio.models.generate_content.await_count == 1
    assert sleep_mock.await_count == 0


@pytest.mark.asyncio
async def test_generation_timeout_respects_budget_and_raises_provider_timeout():
    settings = Settings(
        _env_file=None,
        gemini_api_key="k1",
        generation_timeout_seconds=0.05,
        retry_max_attempts=3,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=2.0,
    )
    c1 = _make_mock_client("never")
    gate = asyncio.Event()

    async def hang(*args, **kwargs):
        await gate.wait()

    c1.aio.models.generate_content = AsyncMock(side_effect=hang)
    service = GeminiService(client=c1, settings=settings)

    with pytest.raises(ProviderTimeoutError):
        await service.generate_turn([], "Hi")


@pytest.mark.asyncio
async def test_stream_turn_respects_budget_and_raises_provider_timeout():
    settings = Settings(
        _env_file=None,
        gemini_api_key="k1",
        generation_timeout_seconds=0.05,
        retry_max_attempts=3,
        retry_base_delay_seconds=1.0,
        retry_max_delay_seconds=2.0,
    )
    c1 = _make_mock_client("never")
    gate = asyncio.Event()

    async def hang(*args, **kwargs):
        await gate.wait()

    c1.aio.models.generate_content_stream = AsyncMock(side_effect=hang)
    service = GeminiService(client=c1, settings=settings)

    with pytest.raises(ProviderTimeoutError):
        async for _ in service.stream_turn([], "Hi", precounted_prompt_tokens=10):
            pass


@pytest.mark.asyncio
async def test_finish_reason_enum_is_normalized_to_plain_name():
    settings = Settings(_env_file=None, gemini_api_key="k1")
    c1 = _make_mock_client("Normalized reply")
    c1.aio.models.generate_content.return_value.candidates[0].finish_reason = types.FinishReason.STOP
    service = GeminiService(client=c1, settings=settings)

    res = await service.generate_turn([], "Hi")
    assert res.finish_reason == "STOP"
    assert res.model_used == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_stream_turn_emits_deltas_and_final_result():
    settings = Settings(_env_file=None, gemini_api_key="k1")
    c1 = _make_mock_client("unused")

    async def fake_stream_call(**kwargs):
        async def _gen():
            yield _make_stream_chunk(None)
            yield _make_stream_chunk("Hello ")
            yield _make_stream_chunk("Fathy!", finish_reason="STOP", prompt_tokens=18)

        return _gen()

    c1.aio.models.generate_content_stream = AsyncMock(side_effect=fake_stream_call)
    service = GeminiService(client=c1, settings=settings)

    deltas: list[str] = []
    final_result = None
    async for item in service.stream_turn([], "Hi", precounted_prompt_tokens=15):
        assert isinstance(item, StreamChunk)
        if item.delta is not None:
            deltas.append(item.delta)
        if item.result is not None:
            final_result = item.result

    assert deltas == ["Hello ", "Fathy!"]
    assert final_result is not None
    assert final_result.text == "Hello Fathy!"
    assert final_result.prompt_tokens == 18
    assert final_result.finish_reason == "STOP"
    assert final_result.model_used == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_stream_turn_pre_delta_503_retries_with_backoff_while_mid_stream_aborts():
    settings = Settings(
        _env_file=None,
        gemini_api_key="k1",
        retry_max_attempts=3,
        retry_base_delay_seconds=0.2,
        retry_max_delay_seconds=1.0,
    )
    c1 = _make_mock_client("unused")

    call_num = 0

    async def pre_delta_then_recover(**kwargs):
        nonlocal call_num
        call_num += 1
        if call_num == 1:
            raise RuntimeError("503 UNAVAILABLE")

        async def _gen():
            yield _make_stream_chunk("Recovered ", finish_reason="STOP")

        return _gen()

    c1.aio.models.generate_content_stream = AsyncMock(side_effect=pre_delta_then_recover)
    service = GeminiService(client=c1, settings=settings)

    deltas: list[str] = []
    final_res = None
    with (
        patch("backend.app.gemini_client.random.uniform", return_value=0.1),
        patch("backend.app.gemini_client.asyncio.sleep", new_callable=AsyncMock) as sleep_mock,
    ):
        async for item in service.stream_turn([], "Hi", precounted_prompt_tokens=12):
            if item.delta:
                deltas.append(item.delta)
            if item.result:
                final_res = item.result

    assert deltas == ["Recovered "]
    assert final_res is not None and final_res.text == "Recovered"
    assert c1.aio.models.generate_content_stream.await_count == 2
    assert sleep_mock.await_count == 1

    # Mid-stream failure AFTER emitting a delta must abort immediately with zero retries
    async def mid_boom(**kwargs):
        async def _gen():
            yield _make_stream_chunk("Partial ")
            raise RuntimeError("503 UNAVAILABLE mid-stream")

        return _gen()

    c1.aio.models.generate_content_stream = AsyncMock(side_effect=mid_boom)
    service2 = GeminiService(client=c1, settings=settings)

    seen_mid_deltas: list[str] = []
    with (
        patch("backend.app.gemini_client.asyncio.sleep", new_callable=AsyncMock) as mid_sleep,
        pytest.raises(GeminiClientError),
    ):
        async for item in service2.stream_turn([], "Hi", precounted_prompt_tokens=12):
            if item.delta:
                seen_mid_deltas.append(item.delta)

    assert seen_mid_deltas == ["Partial "]
    assert c1.aio.models.generate_content_stream.await_count == 1
    assert mid_sleep.await_count == 0


@pytest.mark.asyncio
async def test_stream_turn_max_tokens_and_safety_abort_cleanly():
    settings = Settings(_env_file=None, gemini_api_key="k1", max_output_tokens=128)
    c1 = _make_mock_client("unused")

    async def max_tok_stream(**kwargs):
        async def _gen():
            yield _make_stream_chunk(None, finish_reason="MAX_TOKENS")

        return _gen()

    c1.aio.models.generate_content_stream = AsyncMock(side_effect=max_tok_stream)
    service = GeminiService(client=c1, settings=settings)
    with pytest.raises(TokenBudgetExhaustedError):
        async for _ in service.stream_turn([], "Reason", precounted_prompt_tokens=10):
            pass

    async def safety_stream(**kwargs):
        async def _gen():
            yield _make_stream_chunk("Filtered ", finish_reason=None)
            yield _make_stream_chunk(None, finish_reason="SAFETY")

        return _gen()

    c1.aio.models.generate_content_stream = AsyncMock(side_effect=safety_stream)
    with pytest.raises(SafetyBlockedError):
        async for _ in service.stream_turn([], "Unsafe", precounted_prompt_tokens=10):
            pass


@pytest.mark.asyncio
async def test_aclose_closes_single_client():
    settings = Settings(_env_file=None, gemini_api_key="k1")
    c1 = _make_mock_client("ok")
    c1.aio.aclose = AsyncMock()
    c1.close = MagicMock()
    service = GeminiService(client=c1, settings=settings)

    await service.aclose()
    assert c1.aio.aclose.await_count == 1
    assert c1.close.call_count == 1

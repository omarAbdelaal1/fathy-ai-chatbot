import asyncio
import inspect
import json
from contextlib import suppress
from typing import Any, Optional
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from backend.app.config import Settings
from backend.app.gemini_client import (
    ContextOverflowError,
    EmptyOutputError,
    GeminiService,
    GenerationResult,
    ProviderConfigError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitExceededError,
    SafetyBlockedError,
    TokenBudgetExhaustedError,
)
from backend.app.pruning import prune_history_fifo_with_count_async
from backend.app.schemas import (
    ContextMetadata,
    CreateSessionResponse,
    ErrorDetail,
    ErrorEnvelope,
    Message,
    Role,
    SendMessageRequest,
    SendMessageResponse,
    SessionSnapshotResponse,
)
from backend.app.session_manager import (
    RequestLedgerEntry,
    SessionCapacityExceededError,
    SessionManager,
    SessionState,
)
from backend.app.session_store import SessionStoreError


def _error_payload(
    code: str, message: str, details: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    return ErrorEnvelope(error=ErrorDetail(code=code, message=message, details=details)).model_dump()


def json_error(
    code: str, message: str, status_code: int, details: Optional[dict[str, Any]] = None
) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=_error_payload(code, message, details))


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.post("", response_model=CreateSessionResponse)
async def create_session(request: Request):
    manager: SessionManager = request.app.state.session_manager
    try:
        session = await manager.create_session_async()
    except SessionCapacityExceededError as exc:
        return json_error(
            "SESSION_CAPACITY_EXCEEDED",
            str(exc),
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    except SessionStoreError as exc:
        return json_error(
            "SESSION_STORE_ERROR",
            str(exc),
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return CreateSessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        storage_backend=manager.settings.session_store,
        session_idle_minutes=manager.settings.session_idle_minutes,
    )


@router.get("/{session_id}", response_model=SessionSnapshotResponse)
async def get_session(session_id: str, request: Request):
    manager: SessionManager = request.app.state.session_manager
    try:
        session = await manager.get_session_async(session_id)
    except SessionStoreError as exc:
        return json_error(
            "SESSION_STORE_ERROR",
            str(exc),
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    if not session:
        return json_error(
            "SESSION_NOT_FOUND",
            f"Session '{session_id}' not found or expired.",
            status.HTTP_404_NOT_FOUND,
        )

    return SessionSnapshotResponse(
        session_id=session.session_id,
        messages=session.messages,
        context=session.context
        or ContextMetadata(
            configured_input_budget=manager.settings.input_token_budget,
            configured_max_output_tokens=manager.settings.max_output_tokens,
            last_successful_prompt_tokens=0,
            retained_complete_turns=0,
            pairs_pruned_on_request=0,
            finish_reason=None,
        ),
        storage_backend=manager.settings.session_store,
        session_idle_minutes=manager.settings.session_idle_minutes,
    )


@router.delete("/{session_id}")
async def delete_session(session_id: str, request: Request):
    manager: SessionManager = request.app.state.session_manager
    try:
        await manager.delete_session_async(session_id)
    except SessionStoreError as exc:
        return json_error(
            "SESSION_STORE_ERROR",
            str(exc),
            status.HTTP_503_SERVICE_UNAVAILABLE,
        )
    return {"status": "deleted", "session_id": session_id}


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    target = getattr(fn, "side_effect", None)
    check_fn = target if callable(target) else fn
    try:
        sig = inspect.signature(check_fn)
        return kwarg in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (ValueError, TypeError):
        return False


def _map_generation_exception(
    exc: Exception, settings: Settings
) -> tuple[int, str, str, Optional[dict[str, Any]]]:
    if isinstance(exc, TokenBudgetExhaustedError):
        return (
            422,
            "TOKEN_BUDGET_EXHAUSTED",
            str(exc),
            {"finish_reason": "MAX_TOKENS", "max_output_tokens": settings.max_output_tokens},
        )
    if isinstance(exc, ContextOverflowError):
        return (status.HTTP_400_BAD_REQUEST, "CONTEXT_OVERFLOW", str(exc), None)
    if isinstance(exc, SafetyBlockedError):
        return (status.HTTP_400_BAD_REQUEST, "SAFETY_BLOCKED", str(exc), None)
    if isinstance(exc, EmptyOutputError):
        return (status.HTTP_502_BAD_GATEWAY, "EMPTY_OUTPUT", str(exc), None)
    if isinstance(exc, RateLimitExceededError):
        return (status.HTTP_429_TOO_MANY_REQUESTS, "RATE_LIMIT_EXCEEDED", str(exc), None)
    if isinstance(exc, ProviderUnavailableError):
        return (status.HTTP_503_SERVICE_UNAVAILABLE, "PROVIDER_UNAVAILABLE", str(exc), None)
    if isinstance(exc, ProviderConfigError):
        return (status.HTTP_502_BAD_GATEWAY, "CONFIGURATION_ERROR", str(exc), None)
    if isinstance(exc, (ProviderTimeoutError, asyncio.TimeoutError, TimeoutError)):
        return (status.HTTP_504_GATEWAY_TIMEOUT, "TIMEOUT", "Provider call timed out.", None)

    msg = str(exc).lower()
    if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
        return (
            status.HTTP_429_TOO_MANY_REQUESTS,
            "RATE_LIMIT_EXCEEDED",
            "Provider quota or rate limit exceeded.",
            None,
        )
    if "503" in msg or "unavailable" in msg:
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "PROVIDER_UNAVAILABLE",
            "Service is temporarily unavailable due to high upstream demand (503). Please try again shortly.",
            None,
        )
    return (
        status.HTTP_502_BAD_GATEWAY,
        "PROVIDER_ERROR",
        "Upstream provider failure occurred. Please retry.",
        None,
    )


async def _validate_send_request(
    session_id: str,
    payload: SendMessageRequest,
    manager: SessionManager,
    settings: Settings,
) -> tuple[Optional[JSONResponse], Optional[SessionState], str]:
    if not payload.request_id or not payload.request_id.strip():
        return json_error("INVALID_INPUT", "request_id cannot be blank.", status.HTTP_400_BAD_REQUEST), None, ""

    content = payload.content.strip() if payload.content else ""
    if not content:
        return (
            json_error(
                "INVALID_INPUT",
                "Message content cannot be blank or whitespace-only.",
                status.HTTP_400_BAD_REQUEST,
            ),
            None,
            "",
        )

    if len(payload.content) > settings.max_input_chars:
        return (
            json_error(
                "INVALID_INPUT",
                f"Message content exceeds maximum allowed length of {settings.max_input_chars} characters.",
                status.HTTP_400_BAD_REQUEST,
                {"character_count": len(payload.content), "max_allowed": settings.max_input_chars},
            ),
            None,
            "",
        )

    try:
        session = await manager.get_session_async(session_id)
    except SessionStoreError as exc:
        return (
            json_error(
                "SESSION_STORE_ERROR",
                str(exc),
                status.HTTP_503_SERVICE_UNAVAILABLE,
            ),
            None,
            "",
        )

    if not session:
        return (
            json_error(
                "SESSION_NOT_FOUND",
                f"Session '{session_id}' not found or has expired due to inactivity.",
                status.HTTP_404_NOT_FOUND,
            ),
            None,
            "",
        )

    return None, session, content


async def _prepare_pruned_turn(
    session: SessionState,
    content: str,
    gemini: GeminiService,
    settings: Settings,
) -> tuple[list[Message], int, int]:
    async def token_counter_fn(history_msgs: list[Message], current_user_msg: str) -> int:
        formatted = gemini.format_messages_for_provider(history_msgs, current_user_msg)
        return await gemini.count_tokens(formatted)

    pruned_history, pairs_pruned, counted_tokens = await prune_history_fifo_with_count_async(
        history=session.messages,
        new_user_content=content,
        token_counter=token_counter_fn,
        budget=settings.input_token_budget,
    )
    return pruned_history, pairs_pruned, counted_tokens


async def _commit_turn_async(
    manager: SessionManager,
    session: SessionState,
    initial_version: int,
    request_id: str,
    raw_content: str,
    clean_content: str,
    pruned_history: list[Message],
    result: GenerationResult,
    pairs_pruned: int,
    settings: Settings,
) -> tuple[SendMessageResponse, dict[str, Any]]:
    return await manager.commit_turn_async(
        session=session,
        initial_version=initial_version,
        pruned_history=pruned_history,
        clean_content=clean_content,
        result_text=result.text,
        prompt_tokens=result.prompt_tokens,
        finish_reason=result.finish_reason,
        model_used=getattr(result, "model_used", None) or settings.gemini_model,
        pairs_pruned=pairs_pruned,
        request_id=request_id,
        raw_content=raw_content,
    )


def _build_provider_kwargs(fn: Any, counted_tokens: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if _supports_kwarg(fn, "precounted_prompt_tokens"):
        kwargs["precounted_prompt_tokens"] = counted_tokens
    return kwargs


@router.post("/{session_id}/messages", response_model=SendMessageResponse)
async def send_message(
    session_id: str,
    payload: SendMessageRequest,
    request: Request,
):
    manager: SessionManager = request.app.state.session_manager
    gemini: GeminiService = request.app.state.gemini_service
    settings: Settings = manager.settings

    # 1 & 2. Structural Validation & Session Fetch
    err_res, session, content = await _validate_send_request(session_id, payload, manager, settings)
    if err_res is not None or session is None:
        return err_res

    # 3. Idempotency & In-Flight Join Check (outside session.lock so duplicates join cleanly)
    existing_entry = session.request_ledger.get(payload.request_id)
    if existing_entry is not None:
        if existing_entry.content != payload.content:
            return json_error(
                "REQUEST_ID_CONFLICT",
                f"Request ID '{payload.request_id}' has already been used with different message content.",
                status.HTTP_409_CONFLICT,
            )
        if existing_entry.result is not None:
            return existing_entry.result
        if existing_entry.future is not None:
            joined_status, joined_body = await asyncio.shield(existing_entry.future)
            if joined_status == 200:
                return joined_body
            return JSONResponse(status_code=joined_status, content=joined_body)

    loop = asyncio.get_running_loop()
    in_flight_future: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
    session.request_ledger[payload.request_id] = RequestLedgerEntry(
        content=payload.content,
        future=in_flight_future,
        result=None,
    )
    manager._evict_ledger_if_needed(session)

    committed = False
    terminal_outcome: Optional[tuple[int, dict[str, Any]]] = None
    gen_task: Optional[asyncio.Task[Any]] = None

    try:
        # 4. Per-Session Serialization
        async with session.lock:
            initial_version = session.version
            if not manager.is_current(session, initial_version):
                err = _error_payload(
                    "SESSION_EXPIRED",
                    "Session was invalidated or expired before request processing.",
                )
                terminal_outcome = (status.HTTP_409_CONFLICT, err)
                return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=err)

            # 5. FIFO Pruning with Asynchronous Token Counter
            try:
                pruned_history, pairs_pruned, counted_tokens = await _prepare_pruned_turn(
                    session, content, gemini, settings
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_code = "TIMEOUT" if isinstance(exc, (ProviderTimeoutError, asyncio.TimeoutError)) else "TOKEN_COUNT_FAILURE"
                err_status = status.HTTP_504_GATEWAY_TIMEOUT if err_code == "TIMEOUT" else status.HTTP_502_BAD_GATEWAY
                err = _error_payload(err_code, "Failed to count provider tokens during pruning.")
                terminal_outcome = (err_status, err)
                return JSONResponse(status_code=err_status, content=err)

            # 6. Provider Call & Finish Reason Inspection (cancellable child task)
            gen_kwargs = _build_provider_kwargs(gemini.generate_turn, counted_tokens)
            gen_task = asyncio.create_task(gemini.generate_turn(pruned_history, content, **gen_kwargs))
            session.active_tasks.add(gen_task)
            try:
                result = await gen_task
            except asyncio.CancelledError:
                if session.version == -1 or manager.sessions.get(session_id) is not session:
                    err = _error_payload(
                        "SESSION_EXPIRED",
                        "Session was invalidated or cleared during generation.",
                    )
                    terminal_outcome = (status.HTTP_409_CONFLICT, err)
                    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=err)
                raise
            except Exception as exc:
                err_status, err_code, err_msg, err_details = _map_generation_exception(exc, settings)
                err = _error_payload(err_code, err_msg, err_details)
                terminal_outcome = (err_status, err)
                return JSONResponse(status_code=err_status, content=err)
            finally:
                session.active_tasks.discard(gen_task)
                if not gen_task.done():
                    gen_task.cancel()

            # 7. Check Identity, Version, and Expiry Before Commit
            if not manager.is_current(session, initial_version):
                err = _error_payload(
                    "SESSION_EXPIRED",
                    "Session was invalidated, cleared, or expired before turn completion.",
                )
                terminal_outcome = (status.HTTP_409_CONFLICT, err)
                return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=err)

            # 8. Transactional Commit
            try:
                response_payload, response_dict = await _commit_turn_async(
                    manager,
                    session,
                    initial_version,
                    payload.request_id,
                    payload.content,
                    content,
                    pruned_history,
                    result,
                    pairs_pruned,
                    settings,
                )
            except SessionStoreError as exc:
                if not manager.is_current(session, initial_version):
                    err = _error_payload(
                        "SESSION_EXPIRED",
                        "Session was invalidated, cleared, or expired before turn completion.",
                    )
                    terminal_outcome = (status.HTTP_409_CONFLICT, err)
                    return JSONResponse(status_code=status.HTTP_409_CONFLICT, content=err)
                err = _error_payload("SESSION_STORE_ERROR", str(exc))
                terminal_outcome = (status.HTTP_503_SERVICE_UNAVAILABLE, err)
                return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=err)
            committed = True
            terminal_outcome = (200, response_dict)
            return response_payload

    finally:
        if gen_task is not None:
            session.active_tasks.discard(gen_task)
            if not gen_task.done():
                gen_task.cancel()
        if not committed:
            entry = session.request_ledger.get(payload.request_id)
            if entry is not None and entry.future is in_flight_future:
                session.request_ledger.pop(payload.request_id, None)
        if not in_flight_future.done():
            outcome = terminal_outcome or (
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                _error_payload("PROVIDER_ERROR", "Request terminated unexpectedly."),
            )
            in_flight_future.set_result(outcome)


@router.post("/{session_id}/messages/stream")
async def send_message_stream(
    session_id: str,
    payload: SendMessageRequest,
    request: Request,
):
    manager: SessionManager = request.app.state.session_manager
    gemini: GeminiService = request.app.state.gemini_service
    settings: Settings = manager.settings

    err_res, session, content = await _validate_send_request(session_id, payload, manager, settings)
    if err_res is not None or session is None:
        return err_res

    existing_entry = session.request_ledger.get(payload.request_id)
    if existing_entry is not None:
        if existing_entry.content != payload.content:
            return json_error(
                "REQUEST_ID_CONFLICT",
                f"Request ID '{payload.request_id}' has already been used with different message content.",
                status.HTTP_409_CONFLICT,
            )
        if existing_entry.result is not None:
            cached = existing_entry.result

            async def _replay_stream():
                text = cached.get("model_message", {}).get("content", "")
                if text:
                    yield _sse_event("delta", {"text": text})
                yield _sse_event("done", cached)

            return StreamingResponse(
                _replay_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        if existing_entry.future is not None:
            joined_status, joined_body = await asyncio.shield(existing_entry.future)

            async def _joined_stream():
                if joined_status == 200:
                    text = joined_body.get("model_message", {}).get("content", "")
                    if text:
                        yield _sse_event("delta", {"text": text})
                    yield _sse_event("done", joined_body)
                else:
                    yield _sse_event("error", joined_body)

            return StreamingResponse(
                _joined_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

    loop = asyncio.get_running_loop()
    in_flight_future: asyncio.Future[tuple[int, dict[str, Any]]] = loop.create_future()
    session.request_ledger[payload.request_id] = RequestLedgerEntry(
        content=payload.content,
        future=in_flight_future,
        result=None,
    )
    manager._evict_ledger_if_needed(session)

    async def event_stream():
        committed = False
        terminal_outcome: Optional[tuple[int, dict[str, Any]]] = None
        stream_task: Optional[asyncio.Task[Any]] = None

        try:
            async with session.lock:
                initial_version = session.version
                if not manager.is_current(session, initial_version):
                    err = _error_payload(
                        "SESSION_EXPIRED",
                        "Session was invalidated or expired before request processing.",
                    )
                    terminal_outcome = (status.HTTP_409_CONFLICT, err)
                    yield _sse_event("error", err)
                    return

                try:
                    pruned_history, pairs_pruned, counted_tokens = await _prepare_pruned_turn(
                        session, content, gemini, settings
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    err_code = (
                        "TIMEOUT"
                        if isinstance(exc, (ProviderTimeoutError, asyncio.TimeoutError))
                        else "TOKEN_COUNT_FAILURE"
                    )
                    err_status = (
                        status.HTTP_504_GATEWAY_TIMEOUT
                        if err_code == "TIMEOUT"
                        else status.HTTP_502_BAD_GATEWAY
                    )
                    err = _error_payload(err_code, "Failed to count provider tokens during pruning.")
                    terminal_outcome = (err_status, err)
                    yield _sse_event("error", err)
                    return

                event_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

                async def _consume_stream() -> None:
                    try:
                        stream_fn = getattr(gemini, "stream_turn", None)
                        has_real_stream = callable(stream_fn) and (
                            inspect.isasyncgenfunction(stream_fn)
                            or inspect.isasyncgenfunction(getattr(stream_fn, "side_effect", None))
                        )
                        if has_real_stream and stream_fn is not None:
                            kwargs = _build_provider_kwargs(stream_fn, counted_tokens)
                            final_res: Optional[GenerationResult] = None
                            async for item in stream_fn(pruned_history, content, **kwargs):
                                if item.delta is not None:
                                    await event_queue.put(("delta", item.delta))
                                if item.result is not None:
                                    final_res = item.result
                            if final_res is None:
                                raise EmptyOutputError("Provider stream ended without a final response.")
                            await event_queue.put(("result", final_res))
                        else:
                            kwargs = _build_provider_kwargs(
                                gemini.generate_turn, counted_tokens
                            )
                            res = await gemini.generate_turn(pruned_history, content, **kwargs)
                            if res.text:
                                await event_queue.put(("delta", res.text))
                            await event_queue.put(("result", res))
                    except asyncio.CancelledError:
                        await event_queue.put(("cancelled", None))
                    except Exception as exc:
                        await event_queue.put(("exception", exc))

                stream_task = asyncio.create_task(_consume_stream())
                session.active_tasks.add(stream_task)
                final_result: Optional[GenerationResult] = None

                try:
                    while True:
                        if await request.is_disconnected():
                            stream_task.cancel()
                            return

                        try:
                            kind, value = await asyncio.wait_for(event_queue.get(), timeout=0.25)
                        except asyncio.TimeoutError:
                            continue

                        if kind == "delta":
                            yield _sse_event("delta", {"text": value})
                        elif kind == "result":
                            final_result = value
                            break
                        elif kind == "cancelled":
                            if session.version == -1 or manager.sessions.get(session_id) is not session:
                                err = _error_payload(
                                    "SESSION_EXPIRED",
                                    "Session was invalidated or cleared during generation.",
                                )
                                terminal_outcome = (status.HTTP_409_CONFLICT, err)
                                yield _sse_event("error", err)
                            return
                        elif kind == "exception":
                            err_status, err_code, err_msg, err_details = _map_generation_exception(
                                value, settings
                            )
                            err = _error_payload(err_code, err_msg, err_details)
                            terminal_outcome = (err_status, err)
                            yield _sse_event("error", err)
                            return
                finally:
                    session.active_tasks.discard(stream_task)
                    if not stream_task.done():
                        stream_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await stream_task

                if final_result is None or not manager.is_current(session, initial_version):
                    err = _error_payload(
                        "SESSION_EXPIRED",
                        "Session was invalidated, cleared, or expired before turn completion.",
                    )
                    terminal_outcome = (status.HTTP_409_CONFLICT, err)
                    yield _sse_event("error", err)
                    return

                try:
                    _, response_dict = await _commit_turn_async(
                        manager,
                        session,
                        initial_version,
                        payload.request_id,
                        payload.content,
                        content,
                        pruned_history,
                        final_result,
                        pairs_pruned,
                        settings,
                    )
                except SessionStoreError as exc:
                    if not manager.is_current(session, initial_version):
                        err = _error_payload(
                            "SESSION_EXPIRED",
                            "Session was invalidated, cleared, or expired before turn completion.",
                        )
                        terminal_outcome = (status.HTTP_409_CONFLICT, err)
                        yield _sse_event("error", err)
                        return
                    err = _error_payload("SESSION_STORE_ERROR", str(exc))
                    terminal_outcome = (status.HTTP_503_SERVICE_UNAVAILABLE, err)
                    yield _sse_event("error", err)
                    return
                committed = True
                terminal_outcome = (200, response_dict)
                yield _sse_event("done", response_dict)

        except (asyncio.CancelledError, GeneratorExit):
            raise
        finally:
            if stream_task is not None:
                session.active_tasks.discard(stream_task)
                if not stream_task.done():
                    stream_task.cancel()
            if not committed:
                entry = session.request_ledger.get(payload.request_id)
                if entry is not None and entry.future is in_flight_future:
                    session.request_ledger.pop(payload.request_id, None)
            if not in_flight_future.done():
                outcome = terminal_outcome or (
                    499,
                    _error_payload("STREAM_CANCELLED", "Request was cancelled before completion."),
                )
                in_flight_future.set_result(outcome)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

import asyncio
import uuid
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from weakref import WeakValueDictionary

from backend.app.config import Settings, get_settings
from backend.app.schemas import ContextMetadata, Message, Role, SendMessageResponse
from backend.app.session_store import (
    SessionStore,
    SessionStoreError,
    StoredSessionRecord,
    create_session_store,
)


class SessionCapacityExceededError(Exception):
    """Raised when active non-expired sessions reach the configured limit."""
    pass


@dataclass
class RequestLedgerEntry:
    content: str
    future: Optional[asyncio.Future[tuple[int, dict[str, Any]]]] = None
    result: Optional[dict[str, Any]] = None


@dataclass
class SessionState:
    session_id: str
    created_at: datetime
    last_activity: datetime
    version: int = 1
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    messages: list[Message] = field(default_factory=list)
    request_ledger: "OrderedDict[str, RequestLedgerEntry]" = field(default_factory=OrderedDict)
    active_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    context: Optional[ContextMetadata] = None


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class SessionManager:
    """
    Manages live sessions in RAM as the fast path (`self.sessions`) and synchronizes
    durable mutations through `self.store` (`MemorySessionStore` or `PostgresSessionStore`).
    """

    def __init__(
        self,
        idle_timeout_minutes: Optional[int] = None,
        max_sessions: Optional[int] = None,
        max_ledger_entries: Optional[int] = None,
        settings: Optional[Settings] = None,
        store: Optional[SessionStore] = None,
    ):
        self.settings = settings or get_settings()
        timeout_mins = (
            idle_timeout_minutes
            if idle_timeout_minutes is not None
            else self.settings.session_idle_minutes
        )
        self.idle_timeout: Optional[timedelta] = (
            timedelta(minutes=timeout_mins) if timeout_mins > 0 else None
        )
        self.max_sessions = max_sessions if max_sessions is not None else self.settings.max_sessions
        self.max_ledger_entries = (
            max_ledger_entries
            if max_ledger_entries is not None
            else self.settings.max_request_ledger_entries
        )
        self.store: SessionStore = store if store is not None else create_session_store(self.settings)
        self.sessions: dict[str, SessionState] = {}
        self._manager_lock = asyncio.Lock()
        self._hydration_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def initialize(self) -> None:
        await self.store.initialize()

    async def close(self) -> None:
        await self.store.close()

    def _is_expired(self, last_activity: datetime, now: Optional[datetime] = None) -> bool:
        if self.idle_timeout is None:
            return False
        ref_now = _ensure_utc(now) if now is not None else datetime.now(timezone.utc)
        return (ref_now - _ensure_utc(last_activity)) > self.idle_timeout

    def _expiry_cutoff(self, now: Optional[datetime] = None) -> Optional[datetime]:
        if self.idle_timeout is None:
            return None
        ref_now = _ensure_utc(now) if now is not None else datetime.now(timezone.utc)
        return ref_now - self.idle_timeout

    def _default_context(self) -> ContextMetadata:
        return ContextMetadata(
            configured_input_budget=self.settings.input_token_budget,
            configured_max_output_tokens=self.settings.max_output_tokens,
            last_successful_prompt_tokens=0,
            retained_complete_turns=0,
            pairs_pruned_on_request=0,
            finish_reason=None,
        )

    def _new_session_state(self, session_id: Optional[str] = None) -> SessionState:
        now = datetime.now(timezone.utc)
        return SessionState(
            session_id=session_id or str(uuid.uuid4()),
            created_at=now,
            last_activity=now,
            version=1,
            lock=asyncio.Lock(),
            messages=[],
            request_ledger=OrderedDict(),
            active_tasks=set(),
            context=self._default_context(),
        )

    def create_session(self) -> SessionState:
        """Create a new RAM-only session synchronously (unit-test & local RAM fast helper)."""
        if len(self.sessions) >= self.max_sessions:
            self.sweep_expired_sessions()
        if len(self.sessions) >= self.max_sessions:
            raise SessionCapacityExceededError(
                f"Active session capacity limit ({self.max_sessions}) reached."
            )
        session = self._new_session_state()
        self.sessions[session.session_id] = session
        return session

    async def create_session_async(self) -> SessionState:
        """Create a new session in the configured SessionStore and cache it in RAM."""
        cutoff = self._expiry_cutoff()
        active_count = await self.store.count_active(cutoff)
        if active_count >= self.max_sessions:
            await self.sweep_expired_sessions_async()
            active_count = await self.store.count_active(self._expiry_cutoff())
        if active_count >= self.max_sessions:
            raise SessionCapacityExceededError(
                f"Active session capacity limit ({self.max_sessions}) reached."
            )

        session = self._new_session_state()
        record = StoredSessionRecord(
            session_id=session.session_id,
            created_at=session.created_at,
            last_activity=session.last_activity,
            messages=[],
            context=session.context,
        )
        await self.store.create_session(record)
        self.sessions[session.session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[SessionState]:
        """Retrieve cached RAM session synchronously, invalidating if idle expired."""
        session = self.sessions.get(session_id)
        if not session:
            return None
        if self._is_expired(session.last_activity):
            self._invalidate_session(session_id, session)
            return None
        return session

    async def _get_hydration_lock(self, session_id: str) -> asyncio.Lock:
        async with self._manager_lock:
            lock = self._hydration_locks.get(session_id)
            if lock is None:
                lock = asyncio.Lock()
                self._hydration_locks[session_id] = lock
            return lock

    async def get_session_async(self, session_id: str) -> Optional[SessionState]:
        """
        Retrieve session via RAM fast path, falling back to `self.store` on cache miss
        (e.g., after server restart when Postgres persistence is enabled).
        """
        cached = self.sessions.get(session_id)
        if cached is not None:
            if self._is_expired(cached.last_activity):
                await self._invalidate_session_async(session_id, cached)
                return None
            return cached

        hydration_lock = await self._get_hydration_lock(session_id)
        async with hydration_lock:
            cached = self.sessions.get(session_id)
            if cached is not None:
                if self._is_expired(cached.last_activity):
                    await self._invalidate_session_async(session_id, cached)
                    return None
                return cached

            record = await self.store.get_session(session_id)
            if record is None:
                return None

            if self._is_expired(record.last_activity):
                await self.store.delete_session(session_id)
                return None

            hydrated = SessionState(
                session_id=record.session_id,
                created_at=record.created_at,
                last_activity=record.last_activity,
                version=1,
                lock=asyncio.Lock(),
                messages=record.messages,
                request_ledger=OrderedDict(),
                active_tasks=set(),
                context=record.context or self._default_context(),
            )
            self.sessions[session_id] = hydrated
            return hydrated

    def is_current(self, session: SessionState, expected_version: int) -> bool:
        """
        Verify object identity, live version, and idle expiry before committing a turn.
        """
        if self.sessions.get(session.session_id) is not session:
            return False
        if session.version == -1 or session.version != expected_version:
            return False
        if self._is_expired(session.last_activity):
            self._invalidate_session(session.session_id, session)
            with suppress(Exception):
                loop = asyncio.get_running_loop()
                loop.create_task(self.store.delete_session(session.session_id))
            return False
        return True

    def touch_session(self, session: SessionState) -> None:
        """Update last activity timestamp in RAM."""
        session.last_activity = datetime.now(timezone.utc)

    async def commit_turn_async(
        self,
        session: SessionState,
        initial_version: int,
        pruned_history: list[Message],
        clean_content: str,
        result_text: str,
        prompt_tokens: int,
        finish_reason: str,
        model_used: Optional[str],
        pairs_pruned: int,
        request_id: str,
        raw_content: str,
    ) -> tuple[SendMessageResponse, dict[str, Any]]:
        """
        Transactionally persist the active FIFO-retained window to `self.store`, then commit
        RAM `SessionState` and bounded request ledger atomically.
        """
        now = datetime.now(timezone.utc)
        user_message = Message(role=Role.USER, content=clean_content, timestamp=now)
        model_message = Message(role=Role.ASSISTANT, content=result_text, timestamp=now)
        candidate_messages = list(pruned_history) + [user_message, model_message]
        candidate_context = ContextMetadata(
            configured_input_budget=self.settings.input_token_budget,
            configured_max_output_tokens=self.settings.max_output_tokens,
            last_successful_prompt_tokens=prompt_tokens,
            retained_complete_turns=len(candidate_messages) // 2,
            pairs_pruned_on_request=pairs_pruned,
            finish_reason=finish_reason,
            model_used=model_used or self.settings.gemini_model,
        )

        record = StoredSessionRecord(
            session_id=session.session_id,
            created_at=session.created_at,
            last_activity=now,
            messages=candidate_messages,
            context=candidate_context,
        )
        # Write to persistent store BEFORE mutating live RAM state so DB failure preserves clean rollback
        await self.store.save_session(record)

        if not self.is_current(session, initial_version):
            with suppress(SessionStoreError):
                await self.store.delete_session(session.session_id)
            raise SessionStoreError("Session was invalidated before commit finalized.")

        session.messages = candidate_messages
        session.context = candidate_context
        session.version += 1
        session.last_activity = now

        response_payload = SendMessageResponse(
            user_message=user_message,
            model_message=model_message,
            context=candidate_context,
        )
        response_dict = response_payload.model_dump(mode="json")
        self.record_completed_request(session, request_id, raw_content, response_dict)
        return response_payload, response_dict

    def _invalidate_session(self, session_id: str, session: SessionState) -> None:
        session.version = -1
        self.sessions.pop(session_id, None)
        self._cancel_other_tasks(session)

    async def _invalidate_session_async(self, session_id: str, session: SessionState) -> None:
        self._invalidate_session(session_id, session)
        await self.store.delete_session(session_id)

    def _cancel_other_tasks(self, session: SessionState) -> None:
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        for task in list(session.active_tasks):
            if not task.done() and task is not current:
                task.cancel()

    def delete_session(self, session_id: str) -> bool:
        """Invalidate session synchronously in RAM and cancel active tasks."""
        session = self.sessions.pop(session_id, None)
        if session:
            session.version = -1
            self._cancel_other_tasks(session)
            return True
        return False

    async def delete_session_async(self, session_id: str) -> bool:
        """
        Invalidate session in RAM immediately, serialize with cache-miss hydration lock,
        and remove from both RAM cache and persistent store so concurrent hydration
        cannot resurrect the deleted row.
        """
        ram_deleted = self.delete_session(session_id)
        hydration_lock = await self._get_hydration_lock(session_id)
        async with hydration_lock:
            ram_deleted = self.delete_session(session_id) or ram_deleted
            store_deleted = await self.store.delete_session(session_id)
            return ram_deleted or store_deleted

    def sweep_expired_sessions(self) -> int:
        """Sweep all expired sessions in RAM beyond the idle timeout."""
        now = datetime.now(timezone.utc)
        expired_ids = [
            sid for sid, s in self.sessions.items()
            if self._is_expired(s.last_activity, now)
        ]
        for sid in expired_ids:
            s = self.sessions.get(sid)
            if s is not None:
                self._invalidate_session(sid, s)
        return len(expired_ids)

    async def sweep_expired_sessions_async(self) -> int:
        """Sweep expired sessions from both RAM cache and `self.store`."""
        ram_swept = self.sweep_expired_sessions()
        store_swept = await self.store.sweep_expired(self._expiry_cutoff())
        return max(ram_swept, store_swept)

    def _evict_ledger_if_needed(self, session: SessionState) -> None:
        while len(session.request_ledger) > self.max_ledger_entries:
            evicted = False
            for req_id, entry in list(session.request_ledger.items()):
                if entry.future is None or entry.future.done():
                    session.request_ledger.pop(req_id, None)
                    evicted = True
                    break
            if not evicted:
                session.request_ledger.popitem(last=False)

    def record_completed_request(
        self,
        session: SessionState,
        request_id: str,
        content: str,
        result: dict[str, Any],
    ) -> None:
        """Store a completed idempotent response in the bounded request ledger."""
        session.request_ledger[request_id] = RequestLedgerEntry(
            content=content,
            future=None,
            result=result,
        )
        session.request_ledger.move_to_end(request_id)
        self._evict_ledger_if_needed(session)

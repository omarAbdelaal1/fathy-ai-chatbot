import asyncio
import json
import re
import uuid
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Protocol

import psycopg2
from psycopg2 import extras, pool as pg_pool, sql

from backend.app.config import Settings
from backend.app.pruning import normalize_to_pairs
from backend.app.schemas import ContextMetadata, Message, Role

_PG_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SessionStoreError(Exception):
    """Raised when persistent or configured session storage operations fail."""
    pass


@dataclass
class StoredSessionRecord:
    session_id: str
    created_at: datetime
    last_activity: datetime
    messages: list[Message] = field(default_factory=list)
    context: Optional[ContextMetadata] = None


def is_valid_uuid(value: str) -> bool:
    """Validate canonical UUID formatting before querying Postgres UUID columns."""
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def serialize_messages_for_storage(messages: list[Message]) -> list[dict[str, Any]]:
    """
    Serialize active FIFO-retained (USER, ASSISTANT) pairs to Project 1 Page 8/16 format:
    ordered list of {role: 'user'|'model', parts: [{'text': ...}], timestamp: ISO8601}.
    """
    paired = normalize_to_pairs(messages)
    serialized: list[dict[str, Any]] = []
    for msg in paired:
        role_str = "model" if msg.role == Role.ASSISTANT else "user"
        serialized.append({
            "role": role_str,
            "parts": [{"text": msg.content}],
            "timestamp": _ensure_utc(msg.timestamp).isoformat(),
        })
    return serialized


def deserialize_messages_from_storage(raw: Any) -> list[Message]:
    """Deserialize JSONB stored turns back into validated whole-pair Message objects."""
    if raw is None:
        return []
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list):
        return []

    parsed: list[Message] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("role", "")).strip().lower()
        if raw_role in ("model", "assistant"):
            role = Role.ASSISTANT
        elif raw_role == "user":
            role = Role.USER
        else:
            continue

        parts = item.get("parts")
        if isinstance(parts, list) and parts:
            text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        else:
            text = str(item.get("content", ""))

        raw_ts = item.get("timestamp")
        if isinstance(raw_ts, str) and raw_ts:
            try:
                ts = _ensure_utc(datetime.fromisoformat(raw_ts))
            except ValueError:
                ts = datetime.now(timezone.utc)
        else:
            ts = datetime.now(timezone.utc)

        parsed.append(Message(role=role, content=text, timestamp=ts))

    return normalize_to_pairs(parsed)


def _clone_record(record: StoredSessionRecord) -> StoredSessionRecord:
    return StoredSessionRecord(
        session_id=record.session_id,
        created_at=_ensure_utc(record.created_at),
        last_activity=_ensure_utc(record.last_activity),
        messages=[m.model_copy(deep=True) for m in normalize_to_pairs(record.messages)],
        context=record.context.model_copy(deep=True) if record.context is not None else None,
    )


class SessionStore(Protocol):
    """Storage abstraction supporting volatile RAM default and persistent PostgreSQL JSONB."""

    async def initialize(self) -> None: ...
    async def close(self) -> None: ...
    async def create_session(self, record: StoredSessionRecord) -> None: ...
    async def get_session(self, session_id: str) -> Optional[StoredSessionRecord]: ...
    async def save_session(self, record: StoredSessionRecord) -> None: ...
    async def touch_session(self, session_id: str, last_activity: datetime) -> None: ...
    async def delete_session(self, session_id: str) -> bool: ...
    async def sweep_expired(self, cutoff: Optional[datetime]) -> int: ...
    async def count_active(self, cutoff: Optional[datetime]) -> int: ...


class MemorySessionStore:
    """In-memory SessionStore implementation holding isolated snapshots in process RAM."""

    def __init__(self) -> None:
        self._records: dict[str, StoredSessionRecord] = {}

    async def initialize(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def create_session(self, record: StoredSessionRecord) -> None:
        self._records[record.session_id] = _clone_record(record)

    async def get_session(self, session_id: str) -> Optional[StoredSessionRecord]:
        rec = self._records.get(session_id)
        return _clone_record(rec) if rec is not None else None

    async def save_session(self, record: StoredSessionRecord) -> None:
        if record.session_id not in self._records:
            raise SessionStoreError(f"Session '{record.session_id}' does not exist or expired.")
        self._records[record.session_id] = _clone_record(record)

    async def touch_session(self, session_id: str, last_activity: datetime) -> None:
        rec = self._records.get(session_id)
        if rec is not None:
            rec.last_activity = _ensure_utc(last_activity)

    async def delete_session(self, session_id: str) -> bool:
        return self._records.pop(session_id, None) is not None

    async def sweep_expired(self, cutoff: Optional[datetime]) -> int:
        if cutoff is None:
            return 0
        utc_cutoff = _ensure_utc(cutoff)
        expired = [
            sid for sid, rec in self._records.items() if _ensure_utc(rec.last_activity) < utc_cutoff
        ]
        for sid in expired:
            self._records.pop(sid, None)
        return len(expired)

    async def count_active(self, cutoff: Optional[datetime]) -> int:
        if cutoff is None:
            return len(self._records)
        utc_cutoff = _ensure_utc(cutoff)
        return sum(1 for rec in self._records.values() if _ensure_utc(rec.last_activity) >= utc_cutoff)


class PostgresSessionStore:
    """
    PostgreSQL JSONB persistence (Project 1 Pages 16-18):
    one row per session in `<schema>.chat_sessions` storing `session_id UUID PRIMARY KEY`
    and `message JSONB` (ordered user/model active pairs) with connection pooling & indexing.
    """

    def __init__(
        self,
        dsn: str,
        schema: str = "public",
        min_conn: int = 1,
        max_conn: int = 10,
        pool_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        if not dsn or not dsn.strip():
            raise SessionStoreError("PostgreSQL DSN cannot be empty.")
        if not _PG_IDENTIFIER_RE.fullmatch(schema):
            raise ValueError(f"Invalid PostgreSQL schema identifier: {schema!r}")
        if min_conn < 1 or max_conn < min_conn:
            raise ValueError("Invalid PostgreSQL connection pool bounds.")

        self.dsn = dsn.strip()
        self.schema = schema
        self.min_conn = min_conn
        self.max_conn = max_conn
        self._pool_factory = pool_factory or pg_pool.ThreadedConnectionPool
        self._pool: Optional[Any] = None
        self._init_lock = asyncio.Lock()

        self._schema_ident = sql.Identifier(self.schema)
        self._table_ident = sql.Identifier(self.schema, "chat_sessions")
        self._index_ident = sql.Identifier("idx_chat_sessions_last_activity")

    def _ensure_pool_and_schema_sync(self) -> Any:
        if self._pool is None:
            self._pool = self._pool_factory(self.min_conn, self.max_conn, dsn=self.dsn)
        conn = None
        try:
            conn = self._pool.getconn()
            with conn.cursor() as cur:
                cur.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(self._schema_ident))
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
                    ).format(self._table_ident)
                )
                cur.execute(
                    sql.SQL("CREATE INDEX IF NOT EXISTS {} ON {} (last_activity)").format(
                        self._index_ident, self._table_ident
                    )
                )
            conn.commit()
        except Exception as exc:
            if conn is not None:
                with suppress(Exception):
                    conn.rollback()
            raise SessionStoreError("Failed to initialize PostgreSQL session schema.") from exc
        finally:
            if conn is not None and self._pool is not None:
                with suppress(Exception):
                    self._pool.putconn(conn)
        return self._pool

    async def initialize(self) -> None:
        if self._pool is not None:
            return
        async with self._init_lock:
            if self._pool is not None:
                return
            await asyncio.to_thread(self._ensure_pool_and_schema_sync)

    async def close(self) -> None:
        pool_ref = self._pool
        self._pool = None
        if pool_ref is not None:
            await asyncio.to_thread(pool_ref.closeall)

    async def _run_db(self, fn: Callable[[Any], Any]) -> Any:
        if self._pool is None:
            await self.initialize()

        def _execute() -> Any:
            assert self._pool is not None
            conn = None
            try:
                conn = self._pool.getconn()
                res = fn(conn)
                conn.commit()
                return res
            except SessionStoreError:
                if conn is not None:
                    with suppress(Exception):
                        conn.rollback()
                raise
            except Exception as exc:
                if conn is not None:
                    with suppress(Exception):
                        conn.rollback()
                raise SessionStoreError(f"PostgreSQL session store error ({type(exc).__name__}).") from exc
            finally:
                if conn is not None and self._pool is not None:
                    with suppress(Exception):
                        self._pool.putconn(conn)

        return await asyncio.to_thread(_execute)

    async def create_session(self, record: StoredSessionRecord) -> None:
        if not is_valid_uuid(record.session_id):
            raise SessionStoreError("Session ID must be a valid UUID.")
        msg_payload = serialize_messages_for_storage(record.messages)
        ctx_payload = record.context.model_dump(mode="json") if record.context is not None else None
        created = _ensure_utc(record.created_at)
        last_act = _ensure_utc(record.last_activity)

        def _op(conn: Any) -> None:
            query = sql.SQL(
                """
                INSERT INTO {} (session_id, message, context, created_at, last_activity)
                VALUES (%s::uuid, %s, %s, %s, %s)
                """
            ).format(self._table_ident)
            with conn.cursor() as cur:
                cur.execute(
                    query,
                    (
                        record.session_id,
                        extras.Json(msg_payload),
                        extras.Json(ctx_payload) if ctx_payload is not None else None,
                        created,
                        last_act,
                    ),
                )

        await self._run_db(_op)

    async def get_session(self, session_id: str) -> Optional[StoredSessionRecord]:
        if not is_valid_uuid(session_id):
            return None

        def _op(conn: Any) -> Optional[StoredSessionRecord]:
            query = sql.SQL(
                """
                SELECT session_id::text, message, context, created_at, last_activity
                FROM {}
                WHERE session_id = %s::uuid
                """
            ).format(self._table_ident)
            with conn.cursor() as cur:
                cur.execute(query, (session_id,))
                row = cur.fetchone()
            if row is None:
                return None

            raw_sid, raw_message, raw_ctx, created_at, last_activity = row
            if isinstance(raw_ctx, str):
                raw_ctx = json.loads(raw_ctx)
            context = ContextMetadata.model_validate(raw_ctx) if raw_ctx else None
            return StoredSessionRecord(
                session_id=str(raw_sid),
                created_at=_ensure_utc(created_at),
                last_activity=_ensure_utc(last_activity),
                messages=deserialize_messages_from_storage(raw_message),
                context=context,
            )

        return await self._run_db(_op)

    async def save_session(self, record: StoredSessionRecord) -> None:
        if not is_valid_uuid(record.session_id):
            raise SessionStoreError("Session ID must be a valid UUID.")
        msg_payload = serialize_messages_for_storage(record.messages)
        ctx_payload = record.context.model_dump(mode="json") if record.context is not None else None
        last_act = _ensure_utc(record.last_activity)

        def _op(conn: Any) -> None:
            query = sql.SQL(
                """
                UPDATE {}
                SET message = %s,
                    context = %s,
                    last_activity = %s
                WHERE session_id = %s::uuid
                """
            ).format(self._table_ident)
            with conn.cursor() as cur:
                cur.execute(
                    query,
                    (
                        extras.Json(msg_payload),
                        extras.Json(ctx_payload) if ctx_payload is not None else None,
                        last_act,
                        record.session_id,
                    ),
                )
                if cur.rowcount == 0:
                    raise SessionStoreError(
                        f"Session '{record.session_id}' no longer exists in PostgreSQL."
                    )

        await self._run_db(_op)

    async def touch_session(self, session_id: str, last_activity: datetime) -> None:
        if not is_valid_uuid(session_id):
            return
        last_act = _ensure_utc(last_activity)

        def _op(conn: Any) -> None:
            query = sql.SQL(
                "UPDATE {} SET last_activity = %s WHERE session_id = %s::uuid"
            ).format(self._table_ident)
            with conn.cursor() as cur:
                cur.execute(query, (last_act, session_id))

        await self._run_db(_op)

    async def delete_session(self, session_id: str) -> bool:
        if not is_valid_uuid(session_id):
            return False

        def _op(conn: Any) -> bool:
            query = sql.SQL("DELETE FROM {} WHERE session_id = %s::uuid").format(self._table_ident)
            with conn.cursor() as cur:
                cur.execute(query, (session_id,))
                return cur.rowcount > 0

        return bool(await self._run_db(_op))

    async def sweep_expired(self, cutoff: Optional[datetime]) -> int:
        if cutoff is None:
            return 0
        utc_cutoff = _ensure_utc(cutoff)

        def _op(conn: Any) -> int:
            query = sql.SQL("DELETE FROM {} WHERE last_activity < %s").format(self._table_ident)
            with conn.cursor() as cur:
                cur.execute(query, (utc_cutoff,))
                return int(cur.rowcount or 0)

        return int(await self._run_db(_op))

    async def count_active(self, cutoff: Optional[datetime]) -> int:
        def _op(conn: Any) -> int:
            with conn.cursor() as cur:
                if cutoff is None:
                    cur.execute(sql.SQL("SELECT COUNT(*) FROM {}").format(self._table_ident))
                else:
                    cur.execute(
                        sql.SQL("SELECT COUNT(*) FROM {} WHERE last_activity >= %s").format(
                            self._table_ident
                        ),
                        (_ensure_utc(cutoff),),
                    )
                row = cur.fetchone()
                return int(row[0]) if row else 0

        return int(await self._run_db(_op))


def create_session_store(settings: Settings) -> SessionStore:
    """Instantiate the configured SessionStore backend (`memory` fast path or `postgres`)."""
    if settings.session_store == "postgres":
        return PostgresSessionStore(
            dsn=settings.get_database_dsn(),
            schema=settings.pg_schema,
            min_conn=settings.pg_pool_min,
            max_conn=settings.pg_pool_max,
        )
    return MemorySessionStore()

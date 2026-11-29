# 2. Single Gemini API Key & Optional PostgreSQL JSONB Persistence

Date: 2026-11-29

## Status
Accepted (extends ADR 0001)

## Context
Following initial single-model consolidation (`gemini-3.5-flash-lite`) and SSE streaming UX delivery, two architectural adjustments were needed to align with [Generative AI Project 1.txt](file:///c:/sharing1/ML4/Gen%20Tasks/Generative%20AI%20Project%201.txt) Pages 14–18 and simplify key management:
1. Replace the 11-key round-robin pool and cooldown state with a single `GEMINI_API_KEY` protected by transient exponential backoff + full jitter.
2. Add optional PostgreSQL JSONB persistence behind a clean `SessionStore` seam while retaining RAM as the default (`APP_SESSION_STORE=memory`) and fast path for active sessions.

## Decisions
1. **Single Key with Exponential Backoff + Full Jitter**:
   - Removed `GEMINI_API_KEY_1..N` pool rotation and key cooldown state from `Settings` and `GeminiService`.
   - Added bounded retry attempts (`APP_RETRY_MAX_ATTEMPTS=3`, `APP_RETRY_BASE_DELAY_SECONDS=0.5`, `APP_RETRY_MAX_DELAY_SECONDS=4.0`) on transient `429`, `503`, and `504`/timeout failures, strictly pre-first-delta on SSE streams and clamped to remaining deadline budgets.
2. **RAM Fast Path + `SessionStore` Abstraction**:
   - Introduced `SessionStore` (`MemorySessionStore`, `PostgresSessionStore`) in `backend/app/session_store.py`.
   - `SessionManager` keeps live `SessionState` in RAM for `asyncio.Lock` per-session serialization and active-task cancellation, while synchronizing durable creates, transactional turn commits (DB save before RAM commit), deletes, and idle sweeps through `self.store`.
3. **PostgreSQL JSONB Schema (Page 16 Fidelity)**:
   - Schema `public` by default (validated `APP_PG_SCHEMA` identifier), table `chat_sessions` (`session_id UUID PRIMARY KEY`, `message JSONB NOT NULL DEFAULT '[]'::jsonb`, `context JSONB`, `created_at TIMESTAMPTZ`, `last_activity TIMESTAMPTZ`), indexed on `last_activity`, pooled via `psycopg2.pool.ThreadedConnectionPool` offloaded to threads.
   - `message` stores ordered `{"role": "user" | "model", "parts": [{"text": ...}], "timestamp": ...}` active window pairs only (no archived evicted turns), ensuring identical observable behavior between `memory` and `postgres` stores.
4. **No Firestore / No Firebase Dependencies**:
   - Firestore's 1 MiB document cap and read/write billing dynamics are documented in `README.md` alongside Firebase SQL Connect as the GraphQL/Cloud SQL extension point on `SessionStore`.

## Consequences
- Zero multi-key credential sprawl; simple `.env` configuration.
- Reloading (`?session_id=<uuid>` / `sessionStorage`) or restarting the backend preserves sessions cleanly when `APP_SESSION_STORE=postgres` is enabled while keeping RAM-only mode fast and dependency-free by default.

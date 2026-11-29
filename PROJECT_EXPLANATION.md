# Fathy — Custom Stateful AI Chatbot with Memory & Optional PostgreSQL Persistence

## 1. Running Services

- **Frontend (Vite + React + TypeScript)**: `http://localhost:5173`
- **Backend (FastAPI + Uvicorn, single worker)**: `http://127.0.0.1:8000`
- **Health Check**: `GET http://127.0.0.1:8000/healthz`

---

## 2. What Has Been Finished

1. **Single API Key & Single-Model Resilience (Task A)**:
   - Removed the 11-key round-robin pool (`GEMINI_API_KEY_1..N`) and key cooldown logic.
   - Uses a single `GEMINI_API_KEY` (stored only in git-ignored `.env`) and a single model: **`gemini-3.5-flash-lite`** (no fallback models), with `thinking_config={"thinking_level": "low"}`.
   - Handles transient `429` (rate limit), `503` (high demand), and `504`/timeout errors on that single key using bounded **exponential backoff + full jitter** (`APP_RETRY_MAX_ATTEMPTS=3`, `APP_RETRY_BASE_DELAY_SECONDS=0.5`, `APP_RETRY_MAX_DELAY_SECONDS=4.0`), clamped to the remaining timeout budget (and strictly pre-first-delta on SSE streams).
   - Returns sanitized error envelopes (`RATE_LIMIT_EXCEEDED`, `PROVIDER_UNAVAILABLE`, `TIMEOUT`) so the frontend **Retry** button continues working cleanly.

2. **`SessionStore` Abstraction, RAM Fast Path & PostgreSQL JSONB Persistence (Task B)**:
   - **`APP_SESSION_STORE=memory` (default)**: Keeps live sessions in process RAM (`MemorySessionStore` + `SessionManager.sessions`) as the fast path, with configurable `APP_SESSION_IDLE_MINUTES` (`30` default; `0` disables idle expiration).
   - **`APP_SESSION_STORE=postgres`**: Keeps active sessions cached in RAM for `asyncio.Lock` per-session serialization and active-task cancellation, while synchronizing durable creates, transactional turn commits (DB save before RAM commit), idle sweeps, and deletes through `PostgresSessionStore` (`psycopg2.pool.ThreadedConnectionPool` offloaded via `asyncio.to_thread`).
   - **PostgreSQL Schema (`backend/migrations/001_create_chat_sessions.sql`)**: One row per session in `${APP_PG_SCHEMA}.chat_sessions` (`public` by default) with `session_id UUID PRIMARY KEY`, `message JSONB NOT NULL DEFAULT '[]'::jsonb` (ordered active `(user, model)` pairs), `context JSONB`, `created_at TIMESTAMPTZ`, `last_activity TIMESTAMPTZ`, and `idx_chat_sessions_last_activity`.
   - **FIFO Window Consistency**: Whole-pair FIFO pruning trims older pairs before sending to Gemini and writes back **only the active retained window** to `message` (`JSONB`), keeping RAM and PostgreSQL behavior identical across reloads and tests.
   - **Local Postgres via Docker Compose (`docker-compose.yml`)**: Runs `postgres:16-alpine` on `127.0.0.1:5432` using credentials strictly from `.env` and automatically applies `001_create_chat_sessions.sql`.

3. **Full SSE Token Streaming & Complete "Fathy" Conversational UI/UX**:
   - Primary SSE endpoint: `POST /api/sessions/{session_id}/messages/stream` (`event: delta`, `event: done`, `event: error`) plus synchronous `POST /api/sessions/{session_id}/messages`.
   - Zero user-facing `"Gemini"` labels anywhere in the UI; branded as **Fathy**.
   - Optimistic user message bubble, `"Fathy is thinking..."` typing indicator, **Stop generating** (`AbortController`), inline **Retry**, auto-growing composer, smart scroll + **Latest** jump button, GFM tables (`remark-gfm`), language-labeled code blocks with **Copy**, and full-reply **Copy**.
   - **Session Restore on Reload**: Tracks `session_id` in both `sessionStorage` and `?session_id=<uuid>` URL query parameter so browser reloads (`F5`) or direct links resume existing sessions, while `ContextPanel` accurately displays `In-Memory RAM` vs `PostgreSQL (JSONB)` and the configured idle timeout.

---

## 3. Project Structure & Component Explanation

### Backend (`backend/`)
- `backend/app/config.py`: `Settings` (Pydantic Settings) validating single `GEMINI_API_KEY`, `gemini-3.5-flash-lite` limits, retry backoff bounds, `APP_SESSION_STORE` (`memory` | `postgres`), `APP_PG_SCHEMA` identifier regex, pool bounds, and `APP_SESSION_IDLE_MINUTES`.
- `backend/app/gemini_client.py`: `GeminiService` wrapping `google-genai` async client with `count_tokens()`, `generate_turn()`, `stream_turn()`, and `_call_with_retry()`.
- `backend/app/pruning.py`: `normalize_to_pairs()` and `prune_history_fifo_with_count_async()` implementing strict whole-pair FIFO pruning.
- `backend/app/session_store.py`: `SessionStore` protocol, `StoredSessionRecord`, `serialize_messages_for_storage()` / `deserialize_messages_from_storage()` (`role` + `parts` JSONB format), `MemorySessionStore`, `PostgresSessionStore`, and `create_session_store()`.
- `backend/app/session_manager.py`: `SessionManager` managing L1 RAM fast path, `WeakValueDictionary` hydration locks, serialized `delete_session_async` / `get_session_async`, `is_current()` version/identity/expiry checks, bounded `request_ledger`, and transactional `commit_turn_async()`.
- `backend/app/routes.py`: Session CRUD (`POST /api/sessions`, `GET /api/sessions/{id}`, `DELETE /api/sessions/{id}`) and message endpoints (`/messages`, `/messages/stream`).
- `backend/app/schemas.py`: Pydantic models including `storage_backend` and `session_idle_minutes` metadata.
- `backend/app/main.py`: FastAPI app factory (`create_app`), lifespan store init/close + `session_sweep_worker`, loopback CORS, and `/healthz`.
- `backend/migrations/001_create_chat_sessions.sql`: SQL migration for `public.chat_sessions`.

### Frontend (`frontend/src/`)
- `frontend/src/types.ts`: TypeScript types including `StorageBackend` (`'memory' | 'postgres'`).
- `frontend/src/api/client.ts`: HTTP + `ReadableStream` SSE client.
- `frontend/src/hooks/useChatSession.ts`: Chat state, `?session_id=` + `sessionStorage` restore, optimistic bubbles, streaming deltas, `stopGenerating`, `retryLast`, and `startNewChat`.
- `frontend/src/components/ChatWorkspace.tsx`, `MessageItem.tsx`, `MessageComposer.tsx`, `ContextPanel.tsx`, and `App.tsx`: Chat UI, Markdown/GFM rendering, and storage/budget inspection panel.

### Infrastructure & Docs
- `docker-compose.yml`: Local `postgres:16-alpine` service with healthcheck, loopback binding, and `.env`-only credentials.
- `.env.example`: Template for single-key, retry, and Postgres variables.
- `README.md` & `docs/adr/0002-single-key-and-optional-postgres-persistence.md`: Setup guide, Firestore 1 MiB cap analysis, PostgreSQL JSONB design, and Firebase SQL Connect plug-in path.

---

## 4. Mapping Against `Generative AI Project 1.txt` (Pages 1–18)

| Project 1 Requirement (`Generative AI Project 1.txt`) | Status | Implementation in This Project |
| :--- | :--- | :--- |
| **Connect to frontier LLM via official SDK** (Pages 1–3) | Finished | Integrated via official `google-genai` SDK in `backend/app/gemini_client.py` using `gemini-3.5-flash-lite` and single `GEMINI_API_KEY`. |
| **Active in-memory list/array for conversation history** (Pages 1–3) | Finished | RAM fast path (`SessionManager.sessions` + `MemorySessionStore`) maintaining ordered `user`/`assistant` history per session. |
| **Stateless vs. Stateful shift: `Input (M_t, H_{t-1}) -> Process -> Output (R_t)`** (Pages 4–8) | Finished | Every turn transmits `H_{t-1}` + `M_t` with structured `user` and `model` roles and `parts`. |
| **Structural Validation Gate** (Pages 9–10) | Finished | Empty, whitespace-only, or oversized (`> 4000` chars) payloads are rejected with `400 INVALID_INPUT` before any LLM API call. |
| **Two-Step Conversation Turn (Ingest & Append, Transmit & Record)** (Pages 9–10) | Finished | User input is validated, pruned, transmitted with history, and committed transactionally with the model response. |
| **Token Exhaustion & Sliding Window Algorithm (FIFO whole-pair pruning)** (Pages 11–12) | Finished | Oldest complete `(user, model)` pairs are pruned FIFO when candidate input exceeds `APP_INPUT_TOKEN_BUDGET`. |
| **System Audit: The Memory Exam** (Page 13: Turn 1 `"My name is Vipin."`, Turn 2 `"Write a poem about tech."`, Turn 3 `"What is my name?"` -> `"Vipin"`) | Finished | Verified in automated tests (`test_decodelabs_memory_exam_three_turn_loop`) and live SSE run against `http://127.0.0.1:8000`. |
| **Ephemeral local RAM vs. Enterprise Persistence** (Page 14) | Finished | RAM remains default (`APP_SESSION_STORE=memory`); `APP_SESSION_STORE=postgres` persists sessions across restarts. |
| **Cloud Firestore 1 MiB Document Cap & Read/Write Cost Dynamics** (Page 15) | Finished (Documented & Avoided) | Firestore is not used as the live store; `README.md` documents why (1 MiB single-document overflow & per-doc billing) and how PostgreSQL JSONB + FIFO pruning avoids it. |
| **Relational Persistence: PostgreSQL (JSONB)** (Page 16: `public` schema, pooling, indexes, `session_id` UUID, `message` JSONB) | Finished | Implemented in `PostgresSessionStore` + `001_create_chat_sessions.sql` + `docker-compose.yml` (using pooled `psycopg2` since the slide's adapter name was unreadable in OCR). |
| **Enterprise Scale: Firebase SQL Connect** (Page 17) | Finished (Documented Plug-In Seam) | Documented in `README.md` as the managed Cloud SQL for PostgreSQL + GraphQL + IAM path plugging into `SessionStore`, with zero Firebase dependencies added. |

---

## 5. Verification Summary

### Verified After Final Commit (`691bb62`)
- **Backend tests (non-Docker)**: `python -m pytest backend/tests/ -k "not [postgres]" -v` -> **70 passed, 23 deselected in 2.90s**.
- **Frontend tests**: `cd frontend; npm.cmd test` -> **9 passed (1 test file) in 3.53s**.
- **Frontend production build**: `cd frontend; npm.cmd run build` -> **exit 0 (`tsc -b && vite build`)**.
- **Secret hygiene**: `.env` is git-ignored (`!! .env`), and git history/diff scans found zero committed keys or `.env` files.
- **Live In-Memory Memory Exam (`APP_SESSION_STORE=memory`)**: `GET /healthz` (`200`), `http://localhost:5173/` (`200`), Turn 1 `"My name is Vipin."` -> Turn 2 `"Write a poem about tech."` -> Turn 3 `"What is my name?"` -> `"Your name is Vipin."` (`FINAL_MEMORY_EXAM_PASS turns= 3 msgs= 6`).

### Could Not Verify Locally
- **Docker Desktop Engine Stopped**: `docker info` could not connect to `//./pipe/dockerDesktopLinuxEngine` (`com.docker.service` requires interactive/admin startup on this Windows host), so `docker compose up -d`, the **23** `[postgres]` pytest integration cases, and the live **post-restart PostgreSQL Memory Exam** remain to be run once Docker Desktop is started.

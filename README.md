# Fathy — Stateful AI Chatbot (Memory Fast Path + Optional PostgreSQL JSONB Persistence)

A stateful conversational AI web application engineered with **FastAPI** (Python 3.12+) and **React / TypeScript / Vite**, featuring real token-by-token **SSE streaming**, single-key exponential backoff resilience, optimistic UI updates, whole-pair FIFO context pruning, and dual storage support (**volatile RAM fast path** by default, plus optional **PostgreSQL JSONB** persistence).

Built for **Project 1: Custom AI Chatbot with Memory** ([Generative AI Project 1.txt](Generative%20AI%20Project%201.txt), Pages 1–18), Fathy implements both the local in-memory loop (Pages 1–13) and the enterprise relational persistence tier (Pages 14–18).

![Fathy UI](docs/assets/ui-screenshot.png)

---

## Key Architectural Principles

1. **RAM Fast Path + `SessionStore` Abstraction**:
   - **Default (`APP_SESSION_STORE=memory`)**: Sessions live in process RAM (`MemorySessionStore` + `SessionManager.sessions`) with zero external database latency and disappear on server restart or idle expiry.
   - **Persistent Mode (`APP_SESSION_STORE=postgres`)**: Live sessions remain cached in RAM as the L1 fast path for serialization (`asyncio.Lock` per session) and task cancellation, while `PostgresSessionStore` writes through every create, turn commit, idle expiry sweep, and delete to PostgreSQL. On browser reload or server restart, `GET /api/sessions/{session_id}` re-hydrates the session cleanly from Postgres.
2. **Whole-Pair FIFO Pruning & Active-Window Storage**:
   - Before every model request, complete `(user, assistant)` pairs are pruned FIFO from the oldest end until candidate input tokens (`system_instruction` + history + new user prompt) fit `APP_INPUT_TOKEN_BUDGET`.
   - **Consistency Rule**: PostgreSQL stores **only the active FIFO-retained window** in `message` (`JSONB`), rather than archiving evicted turns separately. Both `memory` and `postgres` stores behave identically on reload, during FIFO pruning, and across shared API/behavioral tests.
3. **Single API Key & Single Model Resilience (`gemini-3.5-flash-lite`)**:
   - Uses **one** backend-only `GEMINI_API_KEY` (no key pool or fallback models) with `thinking_config={"thinking_level": "low"}`.
   - Transient `429` (rate limit), `503` (upstream high demand), and `504`/timeout failures retry with bounded **exponential backoff + full jitter** (`APP_RETRY_MAX_ATTEMPTS`, `APP_RETRY_BASE_DELAY_SECONDS`, `APP_RETRY_MAX_DELAY_SECONDS`) clamped to the overall timeout deadline (and strictly pre-first-delta on SSE streams). Exhausted retries return a sanitized error envelope so the UI **Retry** button restores and replays cleanly.
4. **Transactional Commits & Rollback**:
   - Turns commit to persistent storage **before** advancing RAM state or the bounded `request_id` idempotency ledger. Database errors (`503 SESSION_STORE_ERROR`), provider timeouts, `MAX_TOKENS` exhaustion (`422 TOKEN_BUDGET_EXHAUSTED`), safety blocks, or mid-stream aborts leave history untouched.
5. **Configurable Idle Expiration & Frontend Session Restore**:
   - `APP_SESSION_IDLE_MINUTES` defaults to `30` (`0` disables idle expiration).
   - The React UI tracks the active `session_id` in both `sessionStorage` and URL query parameter `?session_id=<uuid>`, automatically resuming sessions on reload (`F5`) or direct URL navigation when backed by PostgreSQL.

---

## Enterprise Persistence Architecture (Project 1 Pages 14–18)

### Why Cloud Firestore Is Not Used as the Live Store (Page 15)
Cloud Firestore stores hierarchical `conversations/{id}/messages` documents, which introduces two scaling constraints for busy chat sessions:
1. **Strict 1 MiB Document Cap**: Appending an ever-growing conversation history array directly into a single parent document eventually hits Firestore's 1 MiB document ceiling and causes writes to fail.
2. **Pay-Per-Read/Write Cost Dynamics**: Splitting every message into separate subcollection documents avoids the 1 MiB limit, **but** Firestore bills per document read and write—magnifying cost during rapid back-and-forth turns and full-transcript session restores.

**How This Design Avoids It**: Relational PostgreSQL removes the 1 MiB per-document ceiling via `JSONB` columns, and strict FIFO whole-pair pruning keeps each session's stored `message` array compact and bounded to the prompt budget. *(Note: If a NoSQL document database is ever used without bounded windows, messages must be split into separate turn/message records rather than stored in one unbounded document.)*

### Relational Persistence: PostgreSQL JSONB (Page 16)
[backend/migrations/001_create_chat_sessions.sql](backend/migrations/001_create_chat_sessions.sql) defines `${APP_PG_SCHEMA}.chat_sessions` (`public` schema by default, configurable via `APP_PG_SCHEMA`):
- **`session_id` (`UUID PRIMARY KEY`)**: Uniquely identifies each chat session with instant index lookup.
- **`message` (`JSONB NOT NULL DEFAULT '[]'::jsonb`)**: Stores the ordered active `(user, model)` pairs using Project 1's structured role-content schema (`[{"role": "user" | "model", "parts": [{"text": "..."}], "timestamp": "..."}]`).
- **`context` (`JSONB NULL`), `created_at`, `last_activity` (`TIMESTAMPTZ`)**: Tracks prompt token budgets and supports fast idle sweeps via `idx_chat_sessions_last_activity`.
- **Adapter Note**: Because the source slide's adapter library name was unreadable in OCR ([Generative AI Project 1.txt](Generative%20AI%20Project%201.txt#L259)), Fathy uses standard `psycopg2` (`ThreadedConnectionPool` offloaded via `asyncio.to_thread`) behind `SessionStore`.

### Managed Enterprise Path: Firebase SQL Connect (Page 17)
No Firebase SDK dependencies are added to this project. When scaling to managed Google Cloud infrastructure, **Firebase SQL Connect** (backed by managed Cloud SQL for PostgreSQL, GraphQL endpoints, IAM authentication, and generated client SDKs) drops cleanly behind the existing `SessionStore` seam in [backend/app/session_store.py](backend/app/session_store.py):

```python
# Conceptual plug-in point in backend/app/session_store.py (zero core logic changes needed)
class FirebaseSQLConnectSessionStore:
    async def initialize(self) -> None: ...
    async def create_session(self, record: StoredSessionRecord) -> None: ...  # GraphQL mutation
    async def get_session(self, session_id: str) -> Optional[StoredSessionRecord]: ...  # GraphQL query
    async def save_session(self, record: StoredSessionRecord) -> None: ...  # GraphQL mutation updating message JSONB
    # SessionManager, routes.py, FIFO pruning, SSE streaming, and React UI remain unchanged.
```

---

## Setup Instructions

### Prerequisites
- **Python 3.12+** (with pip)
- **Node.js 18+** and **npm**
- **Docker Desktop / Docker Compose** (optional, required when running `APP_SESSION_STORE=postgres` or the full Postgres pytest suite)
- One Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 1. Environment Configuration
```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY and (if using Postgres) POSTGRES_PASSWORD
```
All secrets stay strictly in git-ignored `.env`.

### 2. Optional PostgreSQL Startup (One Command via Docker Compose)
```powershell
docker compose up -d
```
PostgreSQL starts on `127.0.0.1:5432` and automatically executes [backend/migrations/001_create_chat_sessions.sql](backend/migrations/001_create_chat_sessions.sql). Set `APP_SESSION_STORE=postgres` in `.env` to enable persistent sessions across restarts.

### 3. Backend Startup (Single Worker)
```powershell
pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

### 4. Frontend Startup
```powershell
cd frontend
npm install
npm run dev -- --port 5173 --strictPort
```
Open `http://localhost:5173`. Reloading (`F5`) or opening `http://localhost:5173/?session_id=<uuid>` resumes the active session when available.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Single Gemini API key (backend-only) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Single model (no fallback models) |
| `GEMINI_THINKING_LEVEL` | `low` | Reasoning level (`thinking_budget` omitted) |
| `GEMINI_MAX_OUTPUT_TOKENS` | `512` | Combined ceiling for reasoning + visible text |
| `APP_INPUT_TOKEN_BUDGET` | `16000` | Input prompt token budget driving FIFO pruning |
| `APP_MAX_INPUT_CHARS` | `4000` | Maximum characters per user message |
| `APP_SESSION_IDLE_MINUTES` | `30` | Idle expiration in minutes (`0` disables idle expiration) |
| `APP_RETRY_MAX_ATTEMPTS` | `3` | Total attempts on transient `429`/`503`/timeout failures |
| `APP_RETRY_BASE_DELAY_SECONDS` | `0.5` | Initial exponential backoff base delay |
| `APP_RETRY_MAX_DELAY_SECONDS` | `4.0` | Maximum exponential backoff delay before full jitter |
| `APP_TOKEN_COUNT_TIMEOUT_SECONDS` | `15.0` | Finite timeout for `count_tokens` |
| `APP_GENERATION_TIMEOUT_SECONDS` | `60.0` | Overall deadline for generation + retries |
| `APP_MAX_SESSIONS` | `1000` | Active session cap |
| `APP_SESSION_STORE` | `memory` | Storage backend (`memory` fast path or `postgres` JSONB) |
| `APP_PG_SCHEMA` | `public` | PostgreSQL schema name (validated identifier) |
| `APP_PG_POOL_MIN` / `APP_PG_POOL_MAX` | `1` / `10` | `ThreadedConnectionPool` size bounds |
| `POSTGRES_HOST` / `POSTGRES_PORT` | `127.0.0.1` / `5432` | PostgreSQL loopback host & port |
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | `fathy_chat` / `fathy` / *(in `.env`)* | Credentials read exclusively from `.env` |
| `DATABASE_URL` | *(optional)* | Full PostgreSQL DSN overriding `POSTGRES_*` variables |

---

## API Contracts

- `GET /healthz` — Returns `status`, `model`, `session_store`, and `session_idle_minutes`.
- `POST /api/sessions` — Creates a session UUID in active store (`storage_backend`, `session_idle_minutes`).
- `GET /api/sessions/{id}` — Restores session snapshot (`messages` + `context`) via RAM cache or PostgreSQL fallback, enforcing `APP_SESSION_IDLE_MINUTES`.
- `POST /api/sessions/{id}/messages` — Synchronous validated turn with transactional commit/rollback.
- `POST /api/sessions/{id}/messages/stream` — SSE streaming turn (`delta`, `done`, `error`), pre-delta retries only.
- `DELETE /api/sessions/{id}` — Invalidates RAM state, cancels in-flight tasks, and removes the PostgreSQL row.

---

## Automated Tests & Verification

```powershell
# Start local Postgres first so both [memory] and [postgres] suites run live
docker compose up -d

# Full backend pytest suite (runs CRUD, SSE streaming, rollback, FIFO pruning & Memory Exam against BOTH memory and postgres stores)
python -m pytest backend/tests/ -v

# Unit + memory store + mocked Postgres pool tests (when Docker Postgres is offline)
python -m pytest backend/tests/ -k "not [postgres]" -v

# Frontend Vitest suite & TypeScript production build
cd frontend
npm.cmd test
npm.cmd run build
```

---

## Memory Exam Across Restarts (Project 1 Page 13)

1. Set `APP_SESSION_STORE=postgres` in `.env` and start `docker compose up -d`.
2. Start backend & frontend, then send:
   - Turn 1: `"My name is Vipin."` -> Fathy acknowledges `"Vipin"`.
   - Turn 2: `"Write a short poem about tech."` -> Fathy replies with poem.
3. Restart the backend (`Ctrl+C`, then start `uvicorn` again) and reload `http://localhost:5173/?session_id=<id>`.
4. Send Turn 3: `"What is my name?"` -> Backend re-hydrates Turn 1–2 from PostgreSQL JSONB into RAM and Fathy recalls `"Vipin"`.

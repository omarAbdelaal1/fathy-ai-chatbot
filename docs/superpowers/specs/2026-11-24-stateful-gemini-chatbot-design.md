# Design Specification: Stateful Gemini Chatbot — Portfolio Web Project

## 1. Objective & Motivation
Build a local-first chat application with **FastAPI** and **React / TypeScript / Vite**. Keep the assignment’s memory exercise explicit:
- The backend owns a list of conversation messages in RAM.
- Maps assistant turns to Gemini’s `model` role.
- Sends retained history on every request.
- Prunes only whole `user`/`assistant` pairs with strict FIFO.
- **Strict Out-of-Scope Architecture**: There is no database, cross-restart persistence, authentication, RAG, agents, summaries, or pinned facts. Elaborate theme switching and cloud deployment infrastructure remain out of scope (while token-by-token SSE streaming preserves full transactional RAM semantics and atomic rollback).

### Project Composition
1. **Assignment Core**: Explicit in-memory history, official `google-genai` SDK, role conversion, retained-history requests, FIFO pruning, and a name-recall demonstration that stays within retained context.
2. **Portfolio Improvements**: Transactional turns, per-session concurrency control and invalidation, stale-response handling, clear errors, an accessible polished UI, mocked behavioral tests, and documentation.
*Both groups are treated as must-haves for this project.*

---

## 2. Key Architectural Guarantees & Constraints

- **In-Memory & Volatile by Design**: Session state resides purely in server RAM (`dict[session_id, SessionState]`). All history disappears on server restart or after 30 minutes of inactivity. Session IDs are not authentication and the application must not be exposed publicly with a paid key.
- **Thinking Configuration (`thinking_level="low"`)**: Configure `gemini-3.5-flash-lite` explicitly with `thinking_level="low"`, NOT `thinking_budget` (single-model mode, no fallback models).
- **Combined Output Budget**: Treat `max_output_tokens` as the combined budget for internal thinking and visible response text. Make this budget configurable (e.g. `GEMINI_MAX_OUTPUT_TOKENS`, default 512).
- **Lower Thinking Does Not Guarantee 512 Tokens Suffice**: Internal model thinking can consume tokens before producing visible text. If thinking exhausts `max_output_tokens`, the visible text may be empty or truncated.
- **Explicit Finish Reason Inspection**: Inspect `finish_reason` on provider responses. If `finish_reason == MAX_TOKENS` and no usable text is returned, explicitly handle this as a `TOKEN_BUDGET_EXHAUSTED` error rather than masking it as a generic empty response error.
- **Unified Context Validation**: Validate the complete generation payload against the model's unified context window: `candidate input tokens + max_output_tokens <= model context limit` (1,048,576 for `gemini-3.5-flash-lite`).
- **Zero Database / Zero Persistent Storage**: `sessionStorage` in the browser stores only active session ID and unsent drafts, never conversation history.
- **Transactionality**: Any provider failure, timeout, safety block, empty output, token budget exhaustion, or token-count failure leaves committed history completely unchanged (rollback).

---

## 3. Technical Architecture & Component Design

### 3.1. Backend & Turn Flow
- **Session State Structure**:
  - Keep `dict[session_id, SessionState]` with each session’s explicit message list, version, idle timestamp, per-session async lock, and bounded request-result ledger.
- **Provider Client & Thinking Configuration**:
  - Use the asynchronous official SDK client (`google-genai`), initialized and closed in FastAPI lifespan.
  - Configure `gemini-3.5-flash-lite` with `thinking_config={"thinking_level": "low"}` (explicitly omitting `thinking_budget`).
  - Configure `max_output_tokens` as a configurable application setting (`GEMINI_MAX_OUTPUT_TOKENS`, default 512).
  - Explicitly document and account for the fact that `max_output_tokens` is the combined ceiling for both thinking tokens and final visible tokens.
- **Turn Execution Sequence (per send)**:
  1. Validate incoming payload (non-empty, length checks).
  2. Form candidate history (retained pairs + current user message).
  3. Count the *actual provider input*, including the system instruction.
  4. Validate unified context: Ensure `candidate input tokens + max_output_tokens <= model limit` (1,048,576 tokens).
  5. Prune oldest complete pairs until within configured input budget, preserving the current user message.
  6. Call Gemini with the complete retained history, `thinking_level="low"`, and configurable `max_output_tokens`.
  7. Inspect response metadata and `finish_reason`:
     - If `finish_reason == MAX_TOKENS` and visible text is missing or cut off, abort and return a specific `TOKEN_BUDGET_EXHAUSTED` error explaining that thinking and output exceeded `max_output_tokens`.
     - If safety block, timeout, or other provider failure occurs, leave committed history unchanged.
  8. Commit the pruned history plus user and model messages only when usable text returns, finish reason is valid, and the same live session/version is still current.
- **Role Mapping**:
  - Map application `assistant` turns to Gemini provider `model` role.
- **Rollback Semantics**:
  - Provider failure, timeout, safety block, empty output, token-count failure, or token budget exhaustion leaves committed history unchanged.

### 3.2. Session Lifecycle & Concurrency
- **Per-Session Serialization**:
  - Serialize sends with an `asyncio.Lock` per session so sessions remain fully independent.
  - Sessions receive random backend-minted IDs (never reused).
- **Session Versioning & Invalidation**:
  - Clear and expiry invalidate the session version and remove its object without waiting for generation to finish.
  - Check object identity, version, and expiry before commit, ensuring an old call cannot restore a cleared session or affect a replacement session.
- **Lifecycle & Sweeping**:
  - Expire after 30 minutes idle.
  - Sweep expired sessions at a bounded interval and cap active sessions.
  - Run one Uvicorn worker bound to loopback.
- **Deadlines & Cancellation**:
  - Set finite token-count and generation deadlines.
  - Disable automatic retries and continuation.
  - Release locks and task resources in `finally` paths.
- **Idempotency & In-Flight Tracking**:
  - Track bounded in-flight operations by client request ID.
  - A repeat of the same request ID joins or replays that operation instead of starting a second provider call.
  - A reused request ID with different content is rejected.
  - Clearing or expiring best-effort cancels work, but correctness must not depend on remote cancellation.
  - An explicit retry after an ambiguous timeout uses a new request ID and may trigger another provider call.

### 3.3. API Contract & Error Handling
- **Endpoints**:
  - `POST /api/sessions` — Create a new session.
  - `GET /api/sessions/{id}` — Read session snapshot.
  - `POST /api/sessions/{id}/messages` — Send synchronous message with payload `{ "request_id": string, "content": string }`.
  - `POST /api/sessions/{id}/messages/stream` — Stream incremental `text/event-stream` SSE events (`event: delta`, `event: done`, `event: error`) backed by `generate_content_stream`, committing RAM history only on clean stream completion (`done`) and rolling back atomically on error or client cancellation ("Stop generating").
  - `DELETE /api/sessions/{id}` — Invalidate / clear session.
- **Response Format**:
  - Messages returned with `user` and `assistant` roles.
  - Context fields included in response:
    - Configured input budget
    - Configured max output budget (combined thinking + visible)
    - Last successful prompt tokens
    - Retained complete turns
    - Pairs pruned on that request
    - Provider finish reason (`STOP`, `MAX_TOKENS`, etc.)
- **Sanitized Error Envelope**:
  - Unified envelope with stable error codes/statuses covering:
    - `INVALID_INPUT`: Blank, whitespace-only, or payload exceeding 4,000 characters.
    - `SESSION_NOT_FOUND` / `SESSION_EXPIRED`: Missing or expired session ID.
    - `REQUEST_ID_CONFLICT`: Reused request ID with conflicting payload content.
    - `RATE_LIMIT_EXCEEDED` / `QUOTA_EXCEEDED`: Upstream 429 errors from Google GenAI.
    - `TIMEOUT`: Generation or token-counting deadline elapsed.
    - `SAFETY_BLOCKED`: Provider safety filter triggered.
    - `TOKEN_BUDGET_EXHAUSTED`: Model hit `MAX_TOKENS` finish reason (e.g. thinking consumed budget before completing visible text).
    - `EMPTY_OUTPUT`: Provider returned empty candidates without `MAX_TOKENS` or explicit failure.
    - `CONTEXT_OVERFLOW`: Unified input + generation budget exceeds model limits.
    - `PROVIDER_ERROR`: Upstream 5xx or unrecoverable client errors.
- **Security & Privacy**:
  - Never log chat text or secrets.
  - Restrict CORS strictly to local loopback origins.

### 3.4. Configuration Defaults & Context Display
- **Application Defaults**:
  - Configured input tokens: `16,000`
  - Max output tokens (`max_output_tokens`): `512` (configurable via `GEMINI_MAX_OUTPUT_TOKENS`)
  - Thinking level: `"low"` (`thinking_level="low"`, no `thinking_budget`)
  - Max input characters: `4,000`
  - Idle session expiry: `30 minutes`
  - *Note*: Label these explicitly as application settings, not assignment or model limits.
- **Model Configuration & Limit Validation**:
  - Default `GEMINI_MODEL`: `gemini-3.5-flash-lite`.
  - Published model limits: `1,048,576`-token context window and `65,536`-token synchronous output max.
  - Validate that `configured_input_tokens + configured_max_output_tokens <= 1,048,576`.
  - Unsupported model IDs require documented limit metadata rather than silently skipping validation.
  - Keep model configurable and report unavailable-model or invalid-key errors clearly.
- **Context Panel Display**:
  - Expandable Context panel in UI.
  - Labels last-request tokens as including system instruction, retained history, and current user message (excluding the generated reply).
  - Displays retained turns, pairs pruned on the last successful request, and configured output token ceiling.
  - Explicitly states that FIFO can forget old facts and RAM history disappears on restart or expiry.
  - Documents low-budget demo settings to demonstrate name recall before pruning and pruning separately, making no recall promise once a turn's supporting context is removed.

### 3.5. Frontend Architecture & Branding ("Fathy")
- **Branding & Identity**:
  - User-facing chatbot identity is **Fathy** (page title, header, empty state, composer placeholder, sender label, streaming/typing status, error copy, and system persona), removing all user-facing `"Gemini"` brand labels.
- **UI Workspace**:
  - Real-time streaming conversational layout with optimistic pending user bubbles rendered immediately on send, incremental Markdown token streaming (`remark-gfm` tables + fenced code blocks with language labels + copy reply + copy code buttons + `target="_blank" rel="noopener noreferrer"` external links + zero raw HTML).
  - Clear empty state, thinking indicator before first chunk, Stop-generating control (`AbortController`), inline Retry on errors, smart scroll lock with Jump-to-latest button, "New chat" button, and subtle pruning notifications.
  - Compact expandable Context panel (`Fathy` assistant label cleanly displayed alongside token metrics).
- **Input & Keyboard Handling**:
  - Auto-growing multiline composer textarea (`Enter` sends, `Shift+Enter` inserts newline).
  - IME-safe composition handling.
- **Draft & Failure State Guards**:
  - Keep the submitted draft in the input composer until success; do not mark a pending or failed turn as saved in transcript.
  - On error (including `TOKEN_BUDGET_EXHAUSTED`), leave draft intact and ready for retry.
  - `sessionStorage` holds only the active session ID and unsent draft (never history).
  - If server reports expired session ID, notify user that volatile history is gone, create a fresh session, and restore draft.
- **Stale Response & Generation Guards**:
  - "New chat" immediately increments a frontend `generation` counter, aborts the active fetch best-effort, deletes the old server session, creates a fresh session ID, clears the old transcript, and preserves composer draft.
  - Every response and error handler checks both the captured `session_id` and `generation` before changing UI state (aborting alone does not prevent race conditions or stale updates).
- **Accessibility & Responsive Design**:
  - Semantic controls, visible keyboard focus indicators, accessible ARIA labels, and live status announcements.
  - Responsive layouts tested across desktop, tablet, and mobile viewport widths.

---

## 4. Planned File Structure

```
.
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI app lifespan, CORS, route mounting
│   │   ├── config.py             # App defaults (16k in, 512 out, thinking_level="low", 4k chars, 30m idle)
│   │   ├── schemas.py            # Session, Message, Request/Response & Error envelope models
│   │   ├── session_manager.py    # dict[session_id, SessionState], locking, versioning, expiry sweep
│   │   ├── gemini_client.py      # Async official SDK client, thinking_level="low", finish_reason inspection
│   │   ├── pruning.py            # FIFO whole-pair pruning algorithm & candidate input assembly
│   │   └── routes.py             # /api/sessions endpoints & transactional send orchestration
│   ├── tests/
│   │   ├── conftest.py           # Mocked provider fixtures with controlled events
│   │   ├── test_pruning.py       # Whole-pair FIFO pruning unit tests
│   │   ├── test_session.py       # Session lifecycle, expiry, version invalidation, idempotency
│   │   ├── test_gemini_client.py # thinking_level="low", finish_reason=MAX_TOKENS budget exhaustion
│   │   └── test_api.py           # Full transactional send, rollback, timeout, error envelope tests
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   │   └── client.ts         # API calls, request ID generation, error parsing (TOKEN_BUDGET_EXHAUSTED)
│   │   ├── components/
│   │   │   ├── ChatWorkspace.tsx # Message list, empty state, pruning indicators
│   │   │   ├── MessageItem.tsx   # Markdown renderer (no raw HTML), code blocks, copy button
│   │   │   ├── MessageComposer.tsx # Multiline textarea, Enter/Shift+Enter, IME handling
│   │   │   └── ContextPanel.tsx  # Expandable panel (prompt tokens, turns, pruned pairs)
│   │   ├── hooks/
│   │   │   └── useChatSession.ts # Session recovery, generation guards, draft preservation
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── package.json
│   ├── tsconfig.json
│   └── vite.config.ts
├── .env.example                  # GEMINI_API_KEY, GEMINI_MODEL, GEMINI_MAX_OUTPUT_TOKENS placeholders
├── .gitignore                    # Ignores .env, node_modules, __pycache__, etc.
└── README.md                     # Setup, architecture, contracts, tests, UI screenshots, demo
```

---

## 5. Verification Plan

### Automated Tests
- **Provider Mocking**: All automated tests must use mocked provider calls with controlled events (never a real API key, network call, or spend).
- **Backend Coverage**:
  - Input validation (empty string, whitespace, over 4,000 characters).
  - Unified context validation: Reject or flag requests where `candidate input tokens + max_output_tokens > context limit`.
  - Role conversion and verified retained history in subsequent provider calls.
  - Whole-pair FIFO pruning that preserves the current user message and stays within token budget.
  - Provider client options verification: Verify `thinking_level="low"` is set and `thinking_budget` is omitted.
  - Finish reason inspection: Mock provider response with `finish_reason == MAX_TOKENS` and empty visible text; assert `TOKEN_BUDGET_EXHAUSTED` error is raised and committed history is rolled back.
  - Same-session sequential ordering vs. multi-session independence.
  - Clear / expiry during in-flight generation.
  - Atomic rollback on token-count failure, provider error, safety block, timeout, budget exhaustion, and empty response.
  - Recovery after client-side timeout and idempotent request ID joins/replays.
- **Frontend Coverage**:
  - Loading states, error banner display (including specific actionable message on `TOKEN_BUDGET_EXHAUSTED`), composer draft preservation on error.
  - Expired-session recovery and automated fresh session initialization.
  - Stale responses and errors dropped after "New chat" via generation counter checks.
  - Controlled events / deferred promises (no timing-dependent sleeps).
- **Opt-in Smoke Test**: Any live API smoke test is an isolated, explicit opt-in script.

### Manual Verification
- **Responsive Layout Verification**: Check desktop, tablet, and mobile widths for overflow, code block scrolling, visible keyboard focus, ARIA labels, status announcements, and IME keyboard behavior.
- **Stateful Memory Exam (DecodeLabs Benchmark)**:
  1. *State Initialization*: Send "My name is Vipin." -> Confirm model acknowledges.
  2. *Context Distraction*: Send "Write a poem about tech." -> Confirm long response is generated and retained.
  3. *State Extraction*: Send "What is my name?" -> Confirm model answers "Vipin" within context.
- **Pruning Verification**:
  - Set low token budget in demo mode.
  - Confirm name recall succeeds before pruning.
  - Continue conversation until oldest turns prune.
  - Verify Context panel displays pruned pair count and model no longer recalls the forgotten turn once pruned.
- **Budget Exhaustion Verification**:
  - Intentionally set `GEMINI_MAX_OUTPUT_TOKENS=32` with a complex question requiring reasoning.
  - Verify finish reason triggers `MAX_TOKENS`, error is explicitly surfaced as `TOKEN_BUDGET_EXHAUSTED` with advice to increase output tokens, and transcript rolls back cleanly.

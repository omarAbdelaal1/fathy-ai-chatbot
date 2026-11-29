# Stateful Gemini Chatbot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-grade, local-first stateful chat web application with FastAPI and React/TypeScript/Vite that demonstrates explicit in-memory conversational history, strict FIFO whole-pair pruning, transactional turn execution, and Gemini reasoning configuration with budget exhaustion handling.

**Architecture:** The backend maintains an in-memory session store (`dict[session_id, SessionState]`) in RAM with per-session `asyncio.Lock` concurrency serialization. Each user turn forms candidate history, counts provider tokens, prunes oldest complete pairs to fit the input budget, invokes `google-genai` with `thinking_level="low"` and configurable `max_output_tokens`, inspects `finish_reason`, and transactionally commits only upon valid output and current session version. The frontend features a responsive, accessible React chat interface with generation guards against stale responses, safe Markdown rendering, draft preservation on failure, and an expandable Context inspection panel.

**Tech Stack:** Python 3.11+, FastAPI, Uvicorn, official `google-genai` SDK, Pydantic v2, Pytest, React 19, TypeScript, Vite, TailwindCSS (or semantic CSS), `react-markdown`.

**Spec:** `docs/superpowers/specs/2026-11-24-stateful-gemini-chatbot-design.md`

## Global Constraints

- **Strict In-Memory Volatility**: Conversation history lives purely in backend RAM; no database, file persistence, or cross-restart survival.
- **Whole-Pair FIFO Pruning**: Only prune complete `user`/`assistant` pairs; never prune a lone turn, and never prune the incoming user message.
- **Role Conversion**: Application role `assistant` maps to provider role `model`; user turns map to `user`.
- **Gemini Thinking Configuration**: Configure `gemini-3.5-flash-lite` explicitly with `thinking_config={"thinking_level": "low"}`; omit `thinking_budget`.
- **Combined Generation Budget**: Treat `max_output_tokens` (default 512, configurable) as combined ceiling for internal reasoning and visible reply.
- **Finish Reason Inspection**: If `finish_reason == MAX_TOKENS` and visible text is missing/truncated, surface `TOKEN_BUDGET_EXHAUSTED` and roll back.
- **Unified Context Limit**: Enforce `candidate_input_tokens + max_output_tokens <= 1,048,576`.
- **Zero Raw HTML**: Safe Markdown rendering only; raw HTML execution is strictly disabled.
- **No Secrets Logging**: Never log prompt text, message contents, or API keys.

## Review Focus

1. **Token Budget Exhaustion During Reasoning**: When `thinking_level="low"` consumes all output tokens before visible text is produced, `finish_reason` is `MAX_TOKENS`; backend must return `TOKEN_BUDGET_EXHAUSTED` error rather than a generic error, and committed history must remain unchanged.
2. **Atomic Rollback on Failure**: When token counting, provider call, safety filter, or network times out, committed history must contain zero changes from that failed turn.
3. **Session Invalidation Race Condition**: When a user clicks "New chat" (calling `DELETE /api/sessions/{id}`), any slow in-flight provider generation must be rejected at commit time via object identity/version checks so it cannot resurrect the cleared session.
4. **Idempotency with Differing Payload**: If client sends the same `request_id` with different content, reject with `REQUEST_ID_CONFLICT` (HTTP 409).
5. **Frontend Stale Update Prevention**: When a user triggers "New chat" while a fetch is pending, incrementing the frontend `generation` counter must silently discard the late response/error even if network abort is delayed.

---

### Task 1: Environment & Project Scaffolding

**Files:**
- Create: `backend/requirements.txt`
- Create: `backend/app/__init__.py`
- Create: `backend/app/config.py`
- Create: `.env.example`
- Create: `.gitignore`
- Test: `backend/tests/test_config.py`

**Task Context & Domain Standards:**
- Read First: `docs/superpowers/specs/2026-11-24-stateful-gemini-chatbot-design.md`
- Active Domain: standard backend config

**Interfaces:**
- Consumes: System environment variables
- Produces: `Settings` object with `input_token_budget: int = 16000`, `max_output_tokens: int = 512`, `thinking_level: str = "low"`, `max_input_chars: int = 4000`, `session_idle_minutes: int = 30`, `gemini_model: str = "gemini-3.5-flash-lite"`.

- [ ] **Step 1: Write the failing test for configuration**

```python
# backend/tests/test_config.py
from app.config import get_settings

def test_default_settings():
    settings = get_settings()
    assert settings.input_token_budget == 16000
    assert settings.max_output_tokens == 512
    assert settings.thinking_level == "low"
    assert settings.max_input_chars == 4000
    assert settings.session_idle_minutes == 30
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.model_context_limit == 1_048_576

def test_unified_context_validation():
    settings = get_settings()
    assert settings.input_token_budget + settings.max_output_tokens <= settings.model_context_limit
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest backend/tests/test_config.py -v`
Expected: FAIL with ModuleNotFoundError or import error

- [ ] **Step 3: Implement `backend/app/config.py` and requirements**
Implement Pydantic `BaseSettings` reading environment variables with defaults. Create `.env.example` and update `.gitignore`.

- [ ] **Step 4: Run test to verify it passes**
Run: `pytest backend/tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/ app/ .env.example .gitignore backend/tests/test_config.py
git commit -m "feat: scaffold backend project structure and configuration settings"
```

---

### Task 2: In-Memory FIFO Pruning Engine & Candidate History Assembly

**Files:**
- Create: `backend/app/schemas.py`
- Create: `backend/app/pruning.py`
- Test: `backend/tests/test_pruning.py`

**Task Context & Domain Standards:**
- Read First: `backend/app/config.py`
- Active Domain: `api-and-interface-design`

**Interfaces:**
- Consumes: `list[Message]`, `current_user_message: str`, token counting function
- Produces: `prune_history_fifo(history: list[Message], new_user_content: str, token_counter: Callable, budget: int) -> tuple[list[Message], int]` (returns pruned history and count of pairs pruned).

- [ ] **Step 1: Write the failing test for FIFO whole-pair pruning**

```python
# backend/tests/test_pruning.py
from app.schemas import Message, Role
from app.pruning import prune_history_fifo

def mock_token_counter(messages: list[Message], current_user_msg: str) -> int:
    # 10 tokens per message + 5 tokens for current
    return len(messages) * 10 + 5

def test_no_pruning_needed_within_budget():
    history = [
        Message(role=Role.USER, content="Hello"),
        Message(role=Role.ASSISTANT, content="Hi")
    ]
    pruned, pairs_pruned = prune_history_fifo(history, "How are you?", mock_token_counter, budget=50)
    assert len(pruned) == 2
    assert pairs_pruned == 0

def test_whole_pair_fifo_prunes_oldest_first():
    history = [
        Message(role=Role.USER, content="Turn 1 User"),
        Message(role=Role.ASSISTANT, content="Turn 1 Model"),
        Message(role=Role.USER, content="Turn 2 User"),
        Message(role=Role.ASSISTANT, content="Turn 2 Model"),
    ]
    # budget allows only 1 pair (25 tokens)
    pruned, pairs_pruned = prune_history_fifo(history, "Turn 3 User", mock_token_counter, budget=30)
    assert len(pruned) == 2
    assert pairs_pruned == 1
    assert pruned[0].content == "Turn 2 User"
    assert pruned[1].content == "Turn 2 Model"
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest backend/tests/test_pruning.py -v`
Expected: FAIL with ImportError

- [ ] **Step 3: Implement `app/schemas.py` and `app/pruning.py`**
Implement `Message` with `Role` enum (`user`, `assistant`), and `prune_history_fifo` ensuring whole-pair removal (`history = history[2:]`) in strict FIFO order until within budget, preserving current user message.

- [ ] **Step 4: Run test to verify it passes**
Run: `pytest backend/tests/test_pruning.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/schemas.py backend/app/pruning.py backend/tests/test_pruning.py
git commit -m "feat: implement message schemas and strict whole-pair FIFO pruning logic"
```

---

### Task 3: Async Gemini Client with Thinking Config & Finish Reason Inspection

**Files:**
- Create: `backend/app/gemini_client.py`
- Test: `backend/tests/test_gemini_client.py`

**Task Context & Domain Standards:**
- Read First: `backend/app/config.py`, `backend/app/schemas.py`
- Active Domain: `source-driven-development` (official `google-genai` SDK)

**Interfaces:**
- Consumes: `Settings`, `list[Message]`, `prompt: str`
- Produces: `GeminiService` with:
  - `count_tokens(candidate_contents: list) -> int`
  - `generate_turn(messages: list[Message], user_content: str) -> GenerationResult(text: str, prompt_tokens: int, finish_reason: str)`
  - Raises `TokenBudgetExhaustedError` when `finish_reason == "MAX_TOKENS"` and text is empty/incomplete.

- [ ] **Step 1: Write failing test for Gemini Service and finish reason inspection**

```python
# backend/tests/test_gemini_client.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from app.gemini_client import GeminiService, TokenBudgetExhaustedError
from app.schemas import Message, Role

@pytest.mark.asyncio
async def test_finish_reason_max_tokens_raises_budget_exhausted():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = None
    mock_candidate = MagicMock()
    mock_candidate.finish_reason = "MAX_TOKENS"
    mock_response.candidates = [mock_candidate]
    mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)
    
    service = GeminiService(client=mock_client)
    with pytest.raises(TokenBudgetExhaustedError):
        await service.generate_turn([Message(role=Role.USER, content="Solve math")], "Explain thoroughly")

@pytest.mark.asyncio
async def test_thinking_config_sets_thinking_level_low():
    mock_client = MagicMock()
    service = GeminiService(client=mock_client)
    config = service.get_generation_config()
    assert config["thinking_config"]["thinking_level"] == "low"
    assert "thinking_budget" not in config["thinking_config"]
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest backend/tests/test_gemini_client.py -v`
Expected: FAIL with ImportError

- [ ] **Step 3: Implement `GeminiService` in `backend/app/gemini_client.py`**
Implement the service wrapping `google-genai` async client, mapping `assistant` role to `model`, applying `thinking_level="low"`, and inspecting candidates' `finish_reason`.

- [ ] **Step 4: Run test to verify it passes**
Run: `pytest backend/tests/test_gemini_client.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/gemini_client.py backend/tests/test_gemini_client.py
git commit -m "feat: implement async Gemini client with thinking_level='low' and finish reason inspection"
```

---

### Task 4: In-Memory Session Manager with Concurrency & Expiry

**Files:**
- Create: `backend/app/session_manager.py`
- Test: `backend/tests/test_session_manager.py`

**Task Context & Domain Standards:**
- Read First: `backend/app/schemas.py`
- Active Domain: `api-and-interface-design`

**Interfaces:**
- Consumes: `session_id: str`
- Produces: `SessionManager` managing `dict[str, SessionState]` with methods:
  - `create_session() -> SessionState`
  - `get_session(session_id: str) -> SessionState | None`
  - `delete_session(session_id: str) -> bool`
  - `sweep_expired_sessions() -> int`
  - SessionState tracks `lock: asyncio.Lock`, `version: int`, `last_activity: datetime`, `messages: list[Message]`, and `request_ledger: dict[str, Any]`.

- [ ] **Step 1: Write failing test for session concurrency and versioning**

```python
# backend/tests/test_session_manager.py
import pytest
from app.session_manager import SessionManager

@pytest.mark.asyncio
async def test_session_lifecycle_and_version_invalidation():
    manager = SessionManager(idle_timeout_minutes=30)
    session = manager.create_session()
    session_id = session.session_id
    initial_version = session.version

    # Acquire lock and simulate version bump
    async with session.lock:
        session.version += 1
    
    assert session.version == initial_version + 1
    
    # Deleting session invalidates it
    manager.delete_session(session_id)
    assert manager.get_session(session_id) is None
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest backend/tests/test_session_manager.py -v`
Expected: FAIL with ImportError

- [ ] **Step 3: Implement `SessionManager` in `backend/app/session_manager.py`**
Implement the thread/async-safe session state dictionary, backend-minted UUIDs, 30-minute idle expiry check, and version tracking.

- [ ] **Step 4: Run test to verify it passes**
Run: `pytest backend/tests/test_session_manager.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/session_manager.py backend/tests/test_session_manager.py
git commit -m "feat: implement in-memory session manager with versioning and async concurrency locks"
```

---

### Task 5: FastAPI Application & Transactional Send Endpoints

**Files:**
- Create: `backend/app/routes.py`
- Create: `backend/app/main.py`
- Test: `backend/tests/test_api.py`

**Task Context & Domain Standards:**
- Read First: `backend/app/schemas.py`, `backend/app/session_manager.py`, `backend/app/gemini_client.py`, `backend/app/pruning.py`
- Active Domain: `api-and-interface-design`

**Interfaces:**
- Exposes:
  - `POST /api/sessions` -> `{ "session_id": str, "created_at": str }`
  - `GET /api/sessions/{id}` -> `{ "session_id": str, "messages": list, "context": dict }`
  - `POST /api/sessions/{id}/messages` -> `{ "user_message": Message, "model_message": Message, "context": dict }`
  - `DELETE /api/sessions/{id}` -> `{ "status": "deleted" }`
- Standardized Error Envelope: `{ "error": { "code": str, "message": str, "details": dict | None } }`

- [ ] **Step 1: Write failing test for transactional commit and error rollback**

```python
# backend/tests/test_api.py
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app

@pytest.mark.asyncio
async def test_create_and_read_session():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post("/api/sessions")
        assert res.status_code == 200
        data = res.json()
        assert "session_id" in data
        
        session_id = data["session_id"]
        get_res = await client.get(f"/api/sessions/{session_id}")
        assert get_res.status_code == 200
        assert get_res.json()["session_id"] == session_id
        assert get_res.json()["messages"] == []
```

- [ ] **Step 2: Run test to verify it fails**
Run: `pytest backend/tests/test_api.py -v`
Expected: FAIL with connection or route error

- [ ] **Step 3: Implement `backend/app/routes.py` and `backend/app/main.py`**
Implement the transactional turn flow: input validation, candidate assembly, pruning, unified context check, Gemini call, finish reason check, error envelope responses, and atomic commit on unchanged session version.

- [ ] **Step 4: Run test to verify it passes**
Run: `pytest backend/tests/test_api.py -v`
Expected: PASS

- [ ] **Step 5: Commit**
```bash
git add backend/app/routes.py backend/app/main.py backend/tests/test_api.py
git commit -m "feat: implement FastAPI transactional routes, error envelopes, and session endpoints"
```

---

### Task 6: Frontend Scaffolding & API Client

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/tsconfig.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/src/types.ts`
- Create: `frontend/src/api/client.ts`

**Task Context & Domain Standards:**
- Active Domain: `frontend-ui-engineering`

**Interfaces:**
- Consumes: Backend `/api/sessions` endpoints
- Produces: Typed TypeScript API client with methods:
  - `createSession(): Promise<SessionResponse>`
  - `getSession(id: string): Promise<SessionSnapshot>`
  - `sendMessage(id: string, requestId: string, content: string): Promise<SendMessageResponse>`
  - `deleteSession(id: string): Promise<void>`

- [ ] **Step 1: Write type definitions and API client tests**
Create `frontend/src/types.ts` defining `Message`, `SessionSnapshot`, `ContextMetadata`, `ApiError`.

- [ ] **Step 2: Implement `frontend/src/api/client.ts`**
Implement typed `fetch` wrapper handling base URLs, JSON envelopes, UUID `request_id` generation, and specific `TOKEN_BUDGET_EXHAUSTED` parsing.

- [ ] **Step 3: Verify build / typecheck**
Run: `cd frontend && npx tsc --noEmit`
Expected: PASS

- [ ] **Step 4: Commit**
```bash
git add frontend/package.json frontend/tsconfig.json frontend/src/types.ts frontend/src/api/client.ts
git commit -m "feat: scaffold frontend project and implement typed API client"
```

---

### Task 7: UI Components: Workspace, Safe Markdown, Composer & Context Panel

**Files:**
- Create: `frontend/src/components/MessageItem.tsx`
- Create: `frontend/src/components/MessageComposer.tsx`
- Create: `frontend/src/components/ContextPanel.tsx`
- Create: `frontend/src/components/ChatWorkspace.tsx`

**Task Context & Domain Standards:**
- Active Domain: `frontend-ui-engineering`, `ui-ux-pro-max`

**Interfaces:**
- `MessageItem`: Renders Markdown with raw HTML disabled, code syntax highlighting, copy button.
- `MessageComposer`: Multiline input, Enter to send, Shift+Enter for newline, IME composition guard.
- `ContextPanel`: Collapsible drawer showing prompt tokens, input budget, output budget, retained turns, pruned pairs count.
- `ChatWorkspace`: Displays message timeline, empty states, loading indicator, pruning toast notification.

- [ ] **Step 1: Implement `MessageItem.tsx` with safe Markdown**
Configure `react-markdown` with code block copy button, zero raw HTML parsing (`skipHtml={true}`).

- [ ] **Step 2: Implement `MessageComposer.tsx` with IME guards**
Handle `onKeyDown` with `isComposing` guard to prevent premature submission on non-Latin keyboards.

- [ ] **Step 3: Implement `ContextPanel.tsx`**
Display prompt tokens, turn count, pruned pairs, and configured generation budget.

- [ ] **Step 4: Implement `ChatWorkspace.tsx`**
Render message cards with distinct styling for user vs model, loading indicators, and error notices.

- [ ] **Step 5: Commit**
```bash
git add frontend/src/components/
git commit -m "feat: build chat workspace, safe markdown message item, composer, and context panel"
```

---

### Task 8: State Management, Generation Guards & Draft Recovery Hook

**Files:**
- Create: `frontend/src/hooks/useChatSession.ts`
- Create: `frontend/src/App.tsx`
- Create: `frontend/src/main.tsx`

**Task Context & Domain Standards:**
- Active Domain: `frontend-ui-engineering`

**Interfaces:**
- `useChatSession`:
  - Returns `{ messages, isGenerating, error, context, draft, setDraft, sendMessage, startNewChat }`
  - Increments internal `generation` ref on "New chat" to discard any lagging responses/errors.
  - Keeps draft in composer until response successfully returns.
  - Automatically initializes session ID in `sessionStorage` (never storing message history).

- [ ] **Step 1: Implement `useChatSession.ts` with generation counters**
Implement state hook ensuring stale updates from previous sessions are dropped.

- [ ] **Step 2: Implement `App.tsx` connecting components**
Assemble workspace, header with "New chat", context toggle, and error banner with actionable advice for token budget exhaustion.

- [ ] **Step 3: Verify build / typecheck**
Run: `npm run build` in `frontend`
Expected: PASS

- [ ] **Step 4: Commit**
```bash
git add frontend/src/hooks/ frontend/src/App.tsx frontend/src/main.tsx
git commit -m "feat: implement session hook with generation guards, draft preservation, and App entrypoint"
```

---

### Task 9: Full Behavioral Verification, Mocked Tests & Documentation

**Files:**
- Create: `README.md`
- Create: `backend/tests/test_behavioral_suite.py`

**Task Context & Domain Standards:**
- Active Domain: `code-review-and-quality`, `documentation-and-adrs`

**Interfaces:**
- End-to-end mocked behavioral suite verifying:
  - 3-step Memory Exam ("My name is Vipin" -> distraction poem -> "What is my name?" -> "Vipin").
  - Whole-pair FIFO pruning drops turn 1 once token budget is exceeded.
  - Concurrency independence across simultaneous sessions.
  - Budget exhaustion when `finish_reason == MAX_TOKENS`.
- Documentation in `README.md` covering setup, architecture, error contract, trade-offs, and verification steps.

- [ ] **Step 1: Write and run full behavioral test suite**
Run: `pytest backend/tests/ -v`
Expected: ALL PASS

- [ ] **Step 2: Write comprehensive `README.md`**
Document installation (Windows/Linux/macOS), `.env` setup, architectural diagrams, API reference, and interview trade-offs.

- [ ] **Step 3: Commit**
```bash
git add README.md backend/tests/
git commit -m "docs: add comprehensive README documentation and full behavioral test suite"
```

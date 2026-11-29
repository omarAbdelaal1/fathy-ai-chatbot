# 1. Stateful Gemini In-Memory Architecture and FIFO Pruning

Date: 2026-11-24

## Status
Accepted

## Context
Generative AI model API endpoints (such as Google Gemini) operate statelessly in cloud infrastructure. To build a conversational chat companion, multi-turn state must be managed by the application layer.

For Project 1 (Custom AI Chatbot with Memory), the system requires maintaining an explicit in-memory message history array in RAM without reliance on external databases, cross-restart storage, RAG pipelines, or autonomous agents. Furthermore, the application must manage provider context limits, transactional turns, and frontier reasoning model controls.

## Decision
1. **Volatile In-Memory Session State**:
   - The backend holds session state in RAM (`dict[session_id, SessionState]`).
   - Sessions expire after 30 minutes of idle inactivity, with a periodic background sweep worker.
2. **Whole-Pair FIFO Pruning**:
   - Pruning drops complete `(user, assistant)` turns in first-in-first-out order when candidate prompt tokens exceed the configured input budget (16,000 tokens).
   - Lone or orphaned turns are never left in history.
   - The incoming user message is never pruned.
3. **Reasoning Control & Finish Reason Inspection**:
   - The single configured model `gemini-3.5-flash-lite` (no fallback models) is configured with `thinking_config={"thinking_level": "low"}`.
   - `max_output_tokens` (default 512, configurable) serves as the unified budget for internal reasoning and visible output text.
   - If reasoning exhausts the budget (`finish_reason == "MAX_TOKENS"`) before complete text is generated, the backend explicitly raises `TOKEN_BUDGET_EXHAUSTED` (HTTP 422) rather than treating it as a generic empty response.
4. **Transactional Turns & Concurrency Serialization**:
   - Each session is guarded by an independent `asyncio.Lock`.
   - Candidate history is validated, pruned, and transmitted to the provider.
   - Turns commit only if generation succeeds and the session version has not changed.
   - Any error, timeout, safety block, or budget exhaustion triggers an atomic rollback.
5. **Frontend State & Generation Guards**:
   - Browser `sessionStorage` stores only active session ID and unsent drafts (never conversational history).
   - "New chat" immediately increments a client generation counter to discard lagging responses or errors.

## Consequences
- **Positive**: Clean separation of concerns, deterministic testability with mocked providers, guaranteed transactional integrity, zero database maintenance overhead.
- **Trade-offs**: Ephemeral memory disappears upon server process restart; long conversations will gradually prune older context; low output budgets can trigger `TOKEN_BUDGET_EXHAUSTED` on reasoning-heavy prompts, requiring users to adjust `GEMINI_MAX_OUTPUT_TOKENS`.

# Fathy SSE Streaming, Conversational UX & Rebranding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add real token-by-token SSE streaming (`POST /api/sessions/{id}/messages/stream`), conversational UX upgrades (optimistic user turns, Stop generating, auto-growing composer, smart scroll + jump-to-bottom, GFM tables, copy full reply, inline error retry), and complete **Fathy** branding removing all visible "Gemini" labels.

**Architecture:** Extend `GeminiService` with `stream_turn()` over `google-genai` `aio.models.generate_content_stream` preserving pre-first-delta key-pool failover on `429`/`503`/`504` and strict atomic rollback if cancelled or errored mid-stream. Mount `POST /api/sessions/{id}/messages/stream` sharing structural/idempotency/pruning orchestration with `/messages`, and upgrade the React UI client and `useChatSession` hook to stream SSE events smoothly while preserving draft recovery guarantees.

**Tech Stack:** FastAPI, `google-genai` `1.68.0`, Pydantic v2, Pytest, React 18, TypeScript, Vite, `react-markdown` + `remark-gfm`, Vitest.

**Spec:** `docs/superpowers/specs/2026-11-24-stateful-gemini-chatbot-design.md`

## Global Constraints
- RAM-only volatile session history with whole-pair FIFO pruning; never commit partial streamed output on cancel, error, or expiry.
- Preserve 11-key round-robin pool routing, `429` key cooldown (`60s`), `thinking_level="low"`, finite deadlines, and sanitized errors (zero secret/chat logging).
- Zero raw HTML execution in Markdown (`skipHtml={true}`); external links open safely (`noopener noreferrer`).
- Zero user-facing `"Gemini"` labels in frontend UI (`Fathy` persona & branding everywhere).
- Verify via mocked backend/frontend suites + production `tsc -b && vite build`; do **not** start live preview servers.

## Review Focus
1. Pre-first-delta key failover vs mid-stream failure (must never splice partial text across keys or commit partial RAM output).
2. Stop-generating / client disconnect mid-stream cancels inner provider stream task cleanly and restores the unsent prompt into the composer draft.
3. "New chat" during active streaming increments generation counter, cancels server session, and discards stale deltas/errors cleanly.
4. GFM Markdown tables, fenced code blocks with language badges, and full-reply Copy buttons stay overflow-free on mobile and execute zero raw HTML.
5. Zero remaining user-facing `"Gemini"` strings across frontend UI components, error messages, page title, and empty states.

---

### Task 1: Backend SSE Streaming (`GeminiService.stream_turn` & `/messages/stream`) + Fathy Default Persona

**Files:**
- Modify: `backend/app/config.py`, `backend/app/gemini_client.py`, `backend/app/routes.py`, `.env.example`
- Test: `backend/tests/test_config.py`, `backend/tests/test_gemini_client.py`, `backend/tests/test_api.py`

- [ ] **Step 1**: Write RED streaming tests in `test_gemini_client.py` (incremental chunks + pre-delta `503` key failover + mid-stream error no-retry + `SAFETY` / `MAX_TOKENS` rollback) and SSE endpoint tests in `test_api.py` (`event: delta`, `event: done`, `event: error` with atomic rollback, idempotent replay, disconnect/delete cancellation), plus update default system instruction assertion in `test_config.py`.
- [ ] **Step 2**: Run pytest to watch new tests fail RED.
- [ ] **Step 3**: Implement `StreamChunk`, `GeminiService.stream_turn()`, shared `_finalize_generation_result()`, default Fathy `system_instruction`, and `POST /api/sessions/{session_id}/messages/stream` sharing validation/idempotency/pruning helpers cleanly with `send_message`.
- [ ] **Step 4**: Run `python -m pytest backend/tests/ -v` and confirm 100% pass.

### Task 2: Frontend SSE Client, Conversational UX Upgrades & Complete Fathy Rebranding

**Files:**
- Modify: `frontend/index.html`, `frontend/src/api/client.ts`, `frontend/src/hooks/useChatSession.ts`, `frontend/src/App.tsx`, `frontend/src/components/ChatWorkspace.tsx`, `frontend/src/components/MessageItem.tsx`, `frontend/src/components/MessageComposer.tsx`, `frontend/src/components/ContextPanel.tsx`, `frontend/src/styles.css`, `README.md`
- Test: `frontend/src/App.test.tsx`

- [ ] **Step 1**: Write/update RED tests in `frontend/src/App.test.tsx` covering live SSE chunk accumulation + optimistic user turn, Stop-generating rollback + draft restoration, inline Retry on error, full-message Copy + code language header + GFM table + safe links + zero raw HTML, New chat discarding mid-stream deltas, and complete `"Fathy"` branding (zero `"Gemini"` text rendered anywhere).
- [ ] **Step 2**: Run `npm.cmd test` to observe expected RED failures.
- [ ] **Step 3**: Implement SSE stream parser (`api.sendMessageStream`), `useChatSession` streaming + optimistic/rollback + `stopGenerating` + `retryLast`, auto-growing composer with Stop button, smart scroll + jump-to-bottom button, `remark-gfm` Markdown + full-reply Copy + safe links, complete `"Fathy"` branding, responsive/reduced-motion CSS, and updated `README.md`.
- [ ] **Step 4**: Run `python -m pytest backend/tests/ -v`, `cd frontend; npm.cmd test`, and `npm.cmd run build` (`tsc -b && vite build`) cleanly, verify git clean commit (`feat/stateful-gemini-chatbot`), and run 5-axis self-review without launching any live preview.

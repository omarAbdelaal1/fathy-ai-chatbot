-- Up Migration: Project 1 Relational Persistence (PostgreSQL + JSONB)
-- Page 16 defaults: `public` schema, UUID `session_id`, JSONB `message` storing ordered user/model turns.

CREATE TABLE IF NOT EXISTS public.chat_sessions (
    session_id UUID PRIMARY KEY,
    message JSONB NOT NULL DEFAULT '[]'::jsonb,
    context JSONB NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_activity TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_sessions_last_activity
    ON public.chat_sessions (last_activity);

-- Reversible Down Migration (manual rollback reference):
-- DROP INDEX IF EXISTS public.idx_chat_sessions_last_activity;
-- DROP TABLE IF EXISTS public.chat_sessions;

-- Run once in the Neon SQL Editor before using the multi-user app.
-- Existing LangGraph checkpoint records are not altered or assigned owners.
CREATE TABLE IF NOT EXISTS public.researchpilot_threads (
    thread_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS researchpilot_threads_user_created_idx
    ON public.researchpilot_threads (user_id, created_at DESC);

"""Ownership checks for LangGraph conversation thread IDs."""


def ensure_thread_owner(pool, thread_id: str, user_id: str) -> None:
    if not user_id or not thread_id:
        raise PermissionError("Conversation access denied.")
    with pool.connection() as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS researchpilot_threads (thread_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at TIMESTAMPTZ DEFAULT now())")
        row = connection.execute(
            "SELECT user_id FROM researchpilot_threads WHERE thread_id = %s",
            (thread_id,),
        ).fetchone()
    if not row or row["user_id"] != user_id:
        raise PermissionError("Conversation access denied.")

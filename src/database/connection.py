
from functools import lru_cache

import psycopg
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from src.config.secrets import get_config_value

load_dotenv()


@lru_cache(maxsize=1)
def get_checkpointer(): 
    database_url = get_config_value("DATABASE_URL")

    if not database_url:
        raise ValueError("DATABASE_URL is missing from Streamlit Secrets or the local environment")

    # Verify PostgreSQL connectivity first.
    with psycopg.connect(database_url, connect_timeout=5):
        print("[Database] Direct PostgreSQL connection successful.")

    pool = ConnectionPool(
        conninfo=database_url,
        min_size=1,
        max_size=3,
        timeout=15,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row
        },
        open=False
    )

    try:
        pool.open(wait=True, timeout=15)

        print("[Database] Connection pool initialized.")

        checkpointer = PostgresSaver(pool)

        # Initialize LangGraph checkpoint tables.
        checkpointer.setup()

        # Verify pool connection.
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT current_database(), current_user"
            ).fetchone()

        print("[Database] PostgreSQL connected.")
        print("[Database] Checkpointer initialized.")
        print(f"[Database] Database: {row['current_database']}")
        print(f"[Database] User: {row['current_user']}")

        return checkpointer, pool

    except Exception as error:
        pool.close()
        print(f"[Database] Initialization failed: {error}")
        raise


if __name__ == "__main__":
    checkpointer, pool = get_checkpointer()

    try:
        print("[Database] Connection test completed successfully.")
    finally:
        pool.close()

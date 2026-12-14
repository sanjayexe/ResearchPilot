
import os
import psycopg
from dotenv import load_dotenv

load_dotenv()

database_url = os.getenv("DATABASE_URL")

try:
    print("[Database] Testing direct PostgreSQL connection...")

    with psycopg.connect(
        database_url,
        connect_timeout=10
    ) as connection:

        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT current_database(), current_user,
                       inet_server_port()
            """)

            result = cursor.fetchone()

            print("[SUCCESS] Database connection established.")
            print(f"Database: {result[0]}")
            print(f"User: {result[1]}")
            print(f"Port: {result[2]}")

except Exception as error:
    print("[FAILED] Database connection failed.")
    print(f"Error: {type(error).__name__}: {error}")

import sqlite3
from pathlib import Path


def execute_query(database_path: str | Path, query: str) -> list[tuple]:
    """Execute one SQL statement against a read-only SQLite database."""
    database_uri = Path(database_path).resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(database_uri, uri=True)

    try:
        connection.execute("PRAGMA query_only = ON")
        cursor = connection.execute(query)
        return cursor.fetchall()
    finally:
        connection.close()
"""SQLite connection helpers for local durable stores."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from src.memory.sqlite_schema import initialize_database


DEFAULT_DB_PATH = Path("data/conversation_agent.sqlite3")


def connect_sqlite(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open an initialized SQLite connection for the conversation agent."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        path,
        detect_types=sqlite3.PARSE_DECLTYPES,
        check_same_thread=False,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    initialize_database(connection)
    return connection

"""SQLite-backed audit event log."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from src.memory.event_log_store import EventLogStore
from src.memory.models import AuditEvent
from src.memory.sqlite_connection import connect_sqlite
from src.memory.sqlite_serialization import audit_event_from_row, dumps_json


class SQLiteEventLogStore(EventLogStore):
    """Writes immutable audit events to SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        """Open an initialized SQLite-backed audit log store."""
        self._connection = connect_sqlite(db_path)
        self._lock = RLock()

    def log_classification(self, conversation_id: str, payload: dict[str, Any]) -> None:
        """Log borrower classification output and metadata."""
        self._append(conversation_id, "classification", datetime.now(UTC), payload)

    def log_transition(
        self,
        conversation_id: str,
        from_state: str,
        to_state: str,
        timestamp: datetime,
    ) -> None:
        """Log a state transition for invariant and trace checks."""
        self._append(
            conversation_id,
            "transition",
            timestamp,
            {"from_state": from_state, "to_state": to_state},
        )

    def log_action(self, conversation_id: str, action_type: str, payload: dict[str, Any]) -> None:
        """Log action request/execution details."""
        self._append(conversation_id, "action", datetime.now(UTC), {"action_type": action_type, **payload})

    def log_compliance(self, conversation_id: str, payload: dict[str, Any]) -> None:
        """Log compliance decision flags and rationale."""
        self._append(conversation_id, "compliance", datetime.now(UTC), payload)

    def list_events(self, conversation_id: str) -> list[AuditEvent]:
        """Return all audit events for a conversation."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM audit_events
                WHERE conversation_id = ?
                ORDER BY rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [audit_event_from_row(row) for row in rows]

    def list_all_events(self) -> list[AuditEvent]:
        """Return all audit events across conversations ordered by insertion."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM audit_events ORDER BY rowid ASC",
            ).fetchall()
        return [audit_event_from_row(row) for row in rows]

    def reset(self, conversation_id: str) -> None:
        """Clear audit events for one conversation."""
        with self._lock:
            self._connection.execute(
                "DELETE FROM audit_events WHERE conversation_id = ?",
                (conversation_id,),
            )
            self._connection.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()

    def _append(
        self,
        conversation_id: str,
        event_type: str,
        timestamp: datetime,
        payload: dict[str, Any],
    ) -> None:
        """Append an immutable audit event."""
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO audit_events (
                    event_id, conversation_id, event_type, timestamp, payload_json
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (str(uuid4()), conversation_id, event_type, timestamp.isoformat(), dumps_json(payload)),
            )
            self._connection.commit()

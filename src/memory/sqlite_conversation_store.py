"""SQLite-backed conversation history store."""

from __future__ import annotations

from pathlib import Path
from threading import RLock

from src.domain.models import ConversationTurn
from src.memory.conversation_store import ConversationStore
from src.memory.sqlite_connection import connect_sqlite
from src.memory.sqlite_serialization import turn_from_row, turn_to_row_payload


class SQLiteConversationStore(ConversationStore):
    """Stores normalized turn history durably in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        """Open an initialized SQLite-backed conversation store."""
        self._connection = connect_sqlite(db_path)
        self._lock = RLock()

    def append_turn(self, turn: ConversationTurn) -> None:
        """Persist a normalized conversation turn."""
        with self._lock:
            row = self._connection.execute(
                "SELECT COALESCE(MAX(turn_index), 0) + 1 AS next_turn FROM conversation_turns WHERE conversation_id = ?",
                (turn.conversation_id,),
            ).fetchone()
            payload = turn_to_row_payload(turn)
            self._connection.execute(
                """
                INSERT INTO conversation_turns (
                    conversation_id, turn_index, timestamp, inbound_type, inbound_payload_json,
                    spec_state_before, spec_state_after, micro_state_json, classification_json,
                    compliance_json, policy_json, action_json, outbound_message
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload["conversation_id"],
                    int(row["next_turn"]),
                    payload["timestamp"],
                    payload["inbound_type"],
                    payload["inbound_payload_json"],
                    payload["spec_state_before"],
                    payload["spec_state_after"],
                    payload["micro_state_json"],
                    payload["classification_json"],
                    payload["compliance_json"],
                    payload["policy_json"],
                    payload["action_json"],
                    payload["outbound_message"],
                ),
            )
            self._connection.commit()

    def get_recent_turns(self, conversation_id: str, limit: int) -> list[ConversationTurn]:
        """Return most recent conversation turns for context assembly."""
        if limit < 0:
            raise ValueError("limit must be non-negative.")
        if limit == 0:
            return []
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY turn_index DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [turn_from_row(row) for row in reversed(rows)]

    def get_full_conversation(self, conversation_id: str) -> list[ConversationTurn]:
        """Return full turn history for evaluation or analytics."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY turn_index ASC
                """,
                (conversation_id,),
            ).fetchall()
        return [turn_from_row(row) for row in rows]

    def reset(self, conversation_id: str) -> None:
        """Clear all turns for one conversation."""
        with self._lock:
            self._connection.execute(
                "DELETE FROM conversation_turns WHERE conversation_id = ?",
                (conversation_id,),
            )
            self._connection.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()

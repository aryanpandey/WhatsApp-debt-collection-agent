"""SQLite-backed state persistence."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from threading import RLock

from src.memory.sqlite_connection import connect_sqlite
from src.memory.sqlite_serialization import micro_state_from_json, micro_state_to_json
from src.memory.state_store import StateStore
from src.state.execution_states import ExecutionState
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState


class SQLiteStateStore(StateStore):
    """Persists spec, execution, and probabilistic micro-state layers in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        """Open an initialized SQLite-backed state store."""
        self._connection = connect_sqlite(db_path)
        self._lock = RLock()

    def get_spec_state(self, conversation_id: str) -> SpecState:
        """Load current spec state for conversation."""
        with self._lock:
            row = self._connection.execute(
                "SELECT spec_state FROM conversation_state WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return SpecState(row["spec_state"]) if row else SpecState.NEW

    def set_spec_state(self, conversation_id: str, state: SpecState) -> None:
        """Persist current spec state for conversation."""
        with self._lock:
            self._upsert_state(conversation_id, spec_state=state.value)

    def get_micro_state(self, conversation_id: str) -> ProbabilisticMicroState | None:
        """Load latest persisted probabilistic negotiation micro-state."""
        with self._lock:
            row = self._connection.execute(
                "SELECT micro_state_json FROM conversation_state WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return micro_state_from_json(row["micro_state_json"]) if row else None

    def set_micro_state(self, conversation_id: str, micro_state: ProbabilisticMicroState) -> None:
        """Persist latest full negotiation belief-state snapshot."""
        with self._lock:
            self._upsert_state(conversation_id, micro_state_json=micro_state_to_json(micro_state))

    def get_execution_state(self, conversation_id: str) -> ExecutionState:
        """Load current internal execution state for pipeline control."""
        with self._lock:
            row = self._connection.execute(
                "SELECT execution_state FROM conversation_state WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return ExecutionState(row["execution_state"]) if row else ExecutionState.AWAITING_EXTERNAL_EVENT

    def set_execution_state(self, conversation_id: str, state: ExecutionState) -> None:
        """Persist current internal execution state."""
        with self._lock:
            self._upsert_state(conversation_id, execution_state=state.value)

    def reset(self, conversation_id: str) -> None:
        """Clear all state layers for one conversation."""
        with self._lock:
            self._connection.execute(
                "DELETE FROM conversation_state WHERE conversation_id = ?",
                (conversation_id,),
            )
            self._connection.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()

    def _upsert_state(
        self,
        conversation_id: str,
        *,
        spec_state: str | None = None,
        execution_state: str | None = None,
        micro_state_json: str | None = None,
    ) -> None:
        """Upsert a partial state update while preserving existing columns."""
        current = self._connection.execute(
            "SELECT spec_state, execution_state, micro_state_json FROM conversation_state WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        next_spec_state = spec_state or (current["spec_state"] if current else SpecState.NEW.value)
        next_execution_state = execution_state or (
            current["execution_state"] if current else ExecutionState.AWAITING_EXTERNAL_EVENT.value
        )
        next_micro_state_json = micro_state_json if micro_state_json is not None else (
            current["micro_state_json"] if current else None
        )
        self._connection.execute(
            """
            INSERT INTO conversation_state (
                conversation_id, spec_state, execution_state, micro_state_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                spec_state = excluded.spec_state,
                execution_state = excluded.execution_state,
                micro_state_json = excluded.micro_state_json,
                updated_at = excluded.updated_at
            """,
            (
                conversation_id,
                next_spec_state,
                next_execution_state,
                next_micro_state_json,
                datetime.now(UTC).isoformat(),
            ),
        )
        self._connection.commit()

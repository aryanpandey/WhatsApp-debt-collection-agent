"""SQLite-backed execution trace store."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from src.memory.models import ExecutionTrace
from src.memory.sqlite_connection import connect_sqlite
from src.memory.sqlite_serialization import dumps_json, trace_from_rows


class SQLiteTraceStore:
    """Stores turn-level traces and step details durably in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        """Open an initialized SQLite-backed trace store."""
        self._connection = connect_sqlite(db_path)
        self._lock = RLock()

    def start_trace(self, conversation_id: str, turn: int, *, started_at: datetime | None = None) -> str:
        """Create and store a new trace, returning its trace id."""
        trace_id = str(uuid4())
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO execution_traces (
                    trace_id, conversation_id, turn_index, started_at, completed_at
                )
                VALUES (?, ?, ?, ?, NULL)
                """,
                (trace_id, conversation_id, turn, (started_at or datetime.now(UTC)).isoformat()),
            )
            self._connection.commit()
        return trace_id

    def add_step(
        self,
        trace_id: str,
        name: str,
        *,
        input_payload: dict[str, Any] | None = None,
        output_payload: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """Append a step to an existing trace."""
        with self._lock:
            self._require_trace(trace_id)
            row = self._connection.execute(
                "SELECT COALESCE(MAX(step_index), 0) + 1 AS next_step FROM trace_steps WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
            self._connection.execute(
                """
                INSERT INTO trace_steps (
                    trace_id, step_index, name, timestamp, input_payload_json, output_payload_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    int(row["next_step"]),
                    name,
                    (timestamp or datetime.now(UTC)).isoformat(),
                    dumps_json(input_payload or {}),
                    dumps_json(output_payload or {}),
                ),
            )
            self._connection.commit()

    def complete_trace(self, trace_id: str, *, completed_at: datetime | None = None) -> None:
        """Mark a trace as completed."""
        with self._lock:
            self._require_trace(trace_id)
            self._connection.execute(
                """
                UPDATE execution_traces
                SET completed_at = ?
                WHERE trace_id = ?
                """,
                ((completed_at or datetime.now(UTC)).isoformat(), trace_id),
            )
            self._connection.commit()

    def get_trace(self, trace_id: str) -> ExecutionTrace:
        """Return one trace by id."""
        with self._lock:
            trace_row = self._require_trace(trace_id)
            step_rows = self._steps_for_trace(trace_id)
        return trace_from_rows(trace_row, step_rows)

    def list_traces(self, conversation_id: str) -> list[ExecutionTrace]:
        """Return all traces for a conversation."""
        with self._lock:
            trace_rows = self._connection.execute(
                """
                SELECT * FROM execution_traces
                WHERE conversation_id = ?
                ORDER BY turn_index ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
            traces = [
                trace_from_rows(trace_row, self._steps_for_trace(trace_row["trace_id"]))
                for trace_row in trace_rows
            ]
        return traces

    def reset(self, conversation_id: str) -> None:
        """Clear traces for one conversation."""
        with self._lock:
            self._connection.execute(
                "DELETE FROM execution_traces WHERE conversation_id = ?",
                (conversation_id,),
            )
            self._connection.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()

    def _require_trace(self, trace_id: str):
        """Return trace row or raise KeyError."""
        row = self._connection.execute(
            "SELECT * FROM execution_traces WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Unknown trace_id: {trace_id}")
        return row

    def _steps_for_trace(self, trace_id: str) -> list[Any]:
        """Return ordered step rows for a trace."""
        return self._connection.execute(
            """
            SELECT * FROM trace_steps
            WHERE trace_id = ?
            ORDER BY step_index ASC
            """,
            (trace_id,),
        ).fetchall()

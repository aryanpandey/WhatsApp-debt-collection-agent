"""SQLite-backed model registry and update log."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

from src.memory.models import ModelUpdate
from src.memory.sqlite_connection import connect_sqlite
from src.memory.sqlite_serialization import dumps_json, model_update_from_row


class SQLiteModelRegistry:
    """Tracks active model versions and model update history in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        """Open an initialized SQLite-backed model registry."""
        self._connection = connect_sqlite(db_path)
        self._lock = RLock()

    def set_version(
        self,
        component: str,
        version: str,
        *,
        description: str,
        metadata: dict[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> ModelUpdate:
        """Set active version for a component and append an update event."""
        update = ModelUpdate(
            update_id=str(uuid4()),
            component=component,
            version=version,
            timestamp=timestamp or datetime.now(UTC),
            description=description,
            metadata=metadata or {},
        )
        with self._lock:
            self._connection.execute(
                """
                INSERT INTO model_registry (component, version, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(component) DO UPDATE SET
                    version = excluded.version,
                    updated_at = excluded.updated_at
                """,
                (component, version, update.timestamp.isoformat()),
            )
            self._connection.execute(
                """
                INSERT INTO model_updates (
                    update_id, component, version, timestamp, description, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    update.update_id,
                    update.component,
                    update.version,
                    update.timestamp.isoformat(),
                    update.description,
                    dumps_json(update.metadata),
                ),
            )
            self._connection.commit()
        return update

    def get_version(self, component: str) -> str | None:
        """Return active version for a component."""
        with self._lock:
            row = self._connection.execute(
                "SELECT version FROM model_registry WHERE component = ?",
                (component,),
            ).fetchone()
        return row["version"] if row else None

    def list_versions(self) -> dict[str, str]:
        """Return active versions by component."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT component, version FROM model_registry ORDER BY component ASC",
            ).fetchall()
        return {row["component"]: row["version"] for row in rows}

    def list_updates(self, *, limit: int | None = None) -> list[ModelUpdate]:
        """Return model update history."""
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative.")
        sql = "SELECT * FROM model_updates ORDER BY rowid ASC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql = "SELECT * FROM model_updates ORDER BY rowid DESC LIMIT ?"
            params = (limit,)
        with self._lock:
            rows = self._connection.execute(sql, params).fetchall()
        updates = [model_update_from_row(row) for row in rows]
        return list(reversed(updates)) if limit is not None else updates

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()

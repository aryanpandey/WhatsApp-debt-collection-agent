"""SQLite-backed compliance example store with deterministic local scoring."""

from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock

from src.memory.sqlite_connection import connect_sqlite
from src.memory.sqlite_serialization import dumps_json, loads_json
from src.memory.vector_store import ComplianceVectorStore


class SQLiteComplianceVectorStore(ComplianceVectorStore):
    """
    Stores compliance examples in SQLite.

    Uses persisted embeddings when provided, otherwise falls back to token cosine.
    """

    def __init__(self, db_path: str | Path) -> None:
        """Open an initialized SQLite-backed compliance example store."""
        self._connection = connect_sqlite(db_path)
        self._lock = RLock()

    def upsert_example(self, category: str, text: str, embedding: list[float] | None = None) -> None:
        """Store a reviewed example phrase in the target category cluster."""
        normalized_category = category.strip()
        normalized_text = text.strip()
        if not normalized_category:
            raise ValueError("category must be non-empty.")
        if not normalized_text:
            raise ValueError("text must be non-empty.")
        with self._lock:
            self._connection.execute(
                """
                INSERT OR IGNORE INTO compliance_examples (
                    category, text, embedding_json, created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    normalized_category,
                    normalized_text,
                    dumps_json(embedding) if embedding is not None else None,
                    datetime.now(UTC).isoformat(),
                ),
            )
            if embedding is not None:
                self._connection.execute(
                    """
                    UPDATE compliance_examples
                    SET embedding_json = ?
                    WHERE category = ? AND text = ?
                    """,
                    (dumps_json(embedding), normalized_category, normalized_text),
                )
            self._connection.commit()

    def top_similarity(
        self,
        category: str,
        text: str,
        query_embedding: list[float] | None = None,
    ) -> float:
        """Return top cosine similarity for text against category cluster."""
        examples = self._list_examples_with_embeddings(category)
        if not examples:
            return 0.0
        if query_embedding is not None:
            embedding_scores = [
                _dense_cosine_similarity(query_embedding, embedding)
                for _, embedding in examples
                if embedding is not None
            ]
            if embedding_scores:
                return max(embedding_scores)
        query_vector = _token_vector(text)
        return max(_token_cosine_similarity(query_vector, _token_vector(example)) for example, _ in examples)

    def score_all_categories(
        self,
        text: str,
        query_embedding: list[float] | None = None,
    ) -> dict[str, float]:
        """Return per-category similarity scores for an input message."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT DISTINCT category FROM compliance_examples ORDER BY category ASC",
            ).fetchall()
        return {row["category"]: self.top_similarity(row["category"], text, query_embedding) for row in rows}

    def list_examples(self, category: str) -> list[str]:
        """Return stored examples for one category."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT text FROM compliance_examples
                WHERE category = ?
                ORDER BY id ASC
                """,
                (category,),
            ).fetchall()
        return [row["text"] for row in rows]

    def _list_examples_with_embeddings(self, category: str) -> list[tuple[str, list[float] | None]]:
        """Return stored examples and optional embeddings for one category."""
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT text, embedding_json FROM compliance_examples
                WHERE category = ?
                ORDER BY id ASC
                """,
                (category,),
            ).fetchall()
        return [
            (
                row["text"],
                [float(value) for value in loads_json(row["embedding_json"])] if row["embedding_json"] else None,
            )
            for row in rows
        ]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()


def _token_vector(text: str) -> Counter[str]:
    """Convert text to a lowercase token-count vector."""
    tokens = [token for token in text.lower().split() if token]
    return Counter(tokens)


def _token_cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    """Compute cosine similarity for sparse token-count vectors."""
    if not left or not right:
        return 0.0
    shared = set(left) & set(right)
    numerator = sum(left[token] * right[token] for token in shared)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)


def _dense_cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity for dense embedding vectors."""
    if not left or not right or len(left) != len(right):
        return 0.0
    numerator = sum(l_value * r_value for l_value, r_value in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return numerator / (left_norm * right_norm)

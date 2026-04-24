"""SQLite-backed compliance example store with deterministic local scoring."""

from __future__ import annotations

import math
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock

from src.memory.sqlite_connection import connect_sqlite
from src.memory.vector_store import ComplianceVectorStore


class SQLiteComplianceVectorStore(ComplianceVectorStore):
    """
    Stores compliance examples in SQLite.

    This intentionally keeps scoring deterministic for unit tests. The production
    compliance layer can replace `_token_vector` with qwen3-embedding:4b vectors.
    """

    def __init__(self, db_path: str | Path) -> None:
        """Open an initialized SQLite-backed compliance example store."""
        self._connection = connect_sqlite(db_path)
        self._lock = RLock()

    def upsert_example(self, category: str, text: str) -> None:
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
                VALUES (?, ?, NULL, ?)
                """,
                (normalized_category, normalized_text, datetime.now(UTC).isoformat()),
            )
            self._connection.commit()

    def top_similarity(self, category: str, text: str) -> float:
        """Return top cosine similarity for text against category cluster."""
        examples = self.list_examples(category)
        if not examples:
            return 0.0
        query_vector = _token_vector(text)
        return max(_cosine_similarity(query_vector, _token_vector(example)) for example in examples)

    def score_all_categories(self, text: str) -> dict[str, float]:
        """Return per-category similarity scores for an input message."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT DISTINCT category FROM compliance_examples ORDER BY category ASC",
            ).fetchall()
        return {row["category"]: self.top_similarity(row["category"], text) for row in rows}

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

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._connection.close()


def _token_vector(text: str) -> Counter[str]:
    """Convert text to a lowercase token-count vector."""
    tokens = [token for token in text.lower().split() if token]
    return Counter(tokens)


def _cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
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

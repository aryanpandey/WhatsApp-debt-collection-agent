"""Vector store contracts for compliance embedding clusters."""

from __future__ import annotations


class ComplianceVectorStore:
    """Stores and searches compliance phrase embeddings per category."""

    def upsert_example(self, category: str, text: str) -> None:
        """Store a reviewed example phrase in the target category cluster."""
        raise NotImplementedError

    def top_similarity(self, category: str, text: str) -> float:
        """Return top cosine similarity for text against category cluster."""
        raise NotImplementedError

    def score_all_categories(self, text: str) -> dict[str, float]:
        """Return per-category similarity scores for an input message."""
        raise NotImplementedError


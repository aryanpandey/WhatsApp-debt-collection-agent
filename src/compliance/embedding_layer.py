"""Semantic compliance screening contracts via embedding similarity."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class EmbeddingScores:
    """Highest semantic similarity scores by compliance category."""

    dnc: float
    legal_threat: float
    abuse: float
    severe_hardship: float

    @property
    def highest(self) -> float:
        """Return highest score across all categories."""
        return max(self.dnc, self.legal_threat, self.abuse, self.severe_hardship)


class EmbeddingComplianceLayer:
    """Computes similarity of message against compliance phrase clusters."""

    def score(self, text: str) -> EmbeddingScores:
        """Return per-category semantic similarity scores."""
        raise NotImplementedError

    def add_verified_example(self, category: str, text: str) -> None:
        """Persist a reviewed positive example into the cluster store."""
        raise NotImplementedError


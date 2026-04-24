"""Semantic compliance screening via stored embedding/example similarity."""

from __future__ import annotations

from dataclasses import dataclass

from src.memory.vector_store import ComplianceVectorStore


COMPLIANCE_EMBEDDING_MODEL = "qwen3-embedding:4b"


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

    _CATEGORY_ALIASES = {
        "dnc": "dnc",
        "legal_threat": "legal",
        "abuse": "abuse",
        "severe_hardship": "hardship",
    }

    def __init__(
        self,
        vector_store: ComplianceVectorStore,
        *,
        model_name: str = COMPLIANCE_EMBEDDING_MODEL,
    ) -> None:
        """Bind the compliance example store and configured embedding model name."""
        self.vector_store = vector_store
        self.model_name = model_name

    def score(self, text: str) -> EmbeddingScores:
        """Return per-category semantic similarity scores."""
        return EmbeddingScores(
            dnc=self.vector_store.top_similarity(self._CATEGORY_ALIASES["dnc"], text),
            legal_threat=self.vector_store.top_similarity(self._CATEGORY_ALIASES["legal_threat"], text),
            abuse=self.vector_store.top_similarity(self._CATEGORY_ALIASES["abuse"], text),
            severe_hardship=self.vector_store.top_similarity(self._CATEGORY_ALIASES["severe_hardship"], text),
        )

    def add_verified_example(self, category: str, text: str) -> None:
        """Persist a reviewed positive example into the cluster store."""
        if category not in self._CATEGORY_ALIASES:
            raise ValueError(f"Unknown compliance category: {category}")
        self.vector_store.upsert_example(self._CATEGORY_ALIASES[category], text)

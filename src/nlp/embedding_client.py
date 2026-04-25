"""Embedding client boundary."""

from __future__ import annotations

from typing import Protocol


class EmbeddingClient(Protocol):
    """Minimal embedding interface used by semantic compliance components."""

    def embed(self, text: str) -> list[float]:
        """Return an embedding vector for text."""
        ...

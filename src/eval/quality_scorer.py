"""Conversation quality scoring contracts."""

from __future__ import annotations

from src.domain.models import ConversationTurn


class QualityScorer:
    """Computes quality score from efficiency, tone, and repetition signals."""

    def score(self, turns: list[ConversationTurn]) -> float:
        """Return normalized quality score for a conversation."""
        raise NotImplementedError


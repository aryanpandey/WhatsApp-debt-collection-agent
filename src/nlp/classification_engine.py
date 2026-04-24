"""Borrower intent classification contracts."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ClassificationResult, ConversationContext


class ClassificationEngine:
    """Classifies borrower message into one spec-supported intent label."""

    def classify(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Return intent classification and confidence for the given message."""
        raise NotImplementedError

    def classify_for_recovery(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Run a fallback classification strategy for noisy or ambiguous text."""
        raise NotImplementedError


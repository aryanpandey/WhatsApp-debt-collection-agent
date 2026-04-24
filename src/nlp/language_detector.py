"""Language detection contracts for compliance-safe responses."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ConversationContext


class LanguageDetector:
    """Detects borrower preferred language for outbound response matching."""

    def detect_preferred_language(
        self,
        message: BorrowerMessage,
        context: ConversationContext,
    ) -> str:
        """Return preferred response language code or locale tag."""
        raise NotImplementedError


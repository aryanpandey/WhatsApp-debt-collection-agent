"""Micro-state inference contracts."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ConversationContext
from src.state.micro_states import NegotiationMicroState


class MicroStateEngine:
    """Infers negotiation micro-state from message, history, and metadata."""

    def infer(self, message: BorrowerMessage, context: ConversationContext) -> NegotiationMicroState:
        """Infer full micro-state dimensions for current turn."""
        raise NotImplementedError

    def smooth_with_history(
        self,
        current: NegotiationMicroState,
        previous: NegotiationMicroState | None,
    ) -> NegotiationMicroState:
        """Apply temporal smoothing to reduce unstable micro-state flips."""
        raise NotImplementedError


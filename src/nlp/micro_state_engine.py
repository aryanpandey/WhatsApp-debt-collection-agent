"""Micro-state inference contracts."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ConversationContext
from src.state.micro_states import ProbabilisticMicroState


class MicroStateEngine:
    """Infers negotiation micro-state from message, history, and metadata."""

    def infer(self, message: BorrowerMessage, context: ConversationContext) -> ProbabilisticMicroState:
        """Infer full probabilistic micro-state dimensions for current turn."""
        raise NotImplementedError

    def smooth_with_history(
        self,
        current: ProbabilisticMicroState,
        previous: ProbabilisticMicroState | None,
    ) -> ProbabilisticMicroState:
        """Apply temporal smoothing to reduce unstable micro-state flips."""
        raise NotImplementedError

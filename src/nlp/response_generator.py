"""Strategy-aware response generation contracts."""

from __future__ import annotations

from src.domain.models import ConversationContext, ResponsePlan
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState


class ResponseGenerator:
    """Generates borrower-facing messages with compliance-safe tone and language."""

    def generate(
        self,
        context: ConversationContext,
        spec_state: SpecState,
        micro_state: ProbabilisticMicroState | None,
        strategy: str,
    ) -> ResponsePlan:
        """Generate outbound response text and response metadata."""
        raise NotImplementedError

    def generate_empathy_response(
        self,
        context: ConversationContext,
        reason: str,
    ) -> ResponsePlan:
        """Generate empathy-first response for hardship-sensitive situations."""
        raise NotImplementedError

"""Top-level turn orchestrator for the debt collection agent."""

from __future__ import annotations

from src.domain.models import BorrowerMessage, ConversationTurn, SystemEvent


class ConversationOrchestrator:
    """Coordinates full turn lifecycle across state, policy, compliance, and execution."""

    def process_borrower_message(self, message: BorrowerMessage) -> ConversationTurn:
        """Run end-to-end processing for a borrower message turn."""
        raise NotImplementedError

    def process_system_event(self, event: SystemEvent) -> ConversationTurn:
        """Run end-to-end processing for a system event turn."""
        raise NotImplementedError

    def recover_from_retry_state(self, conversation_id: str) -> ConversationTurn | None:
        """Retry a conversation that previously failed mid-pipeline."""
        raise NotImplementedError


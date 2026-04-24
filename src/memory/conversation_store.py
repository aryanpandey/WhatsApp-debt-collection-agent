"""Conversation history storage contracts."""

from __future__ import annotations

from src.domain.models import ConversationTurn


class ConversationStore:
    """Stores turn-level conversation history and retrieval views."""

    def append_turn(self, turn: ConversationTurn) -> None:
        """Persist a normalized conversation turn."""
        raise NotImplementedError

    def get_recent_turns(self, conversation_id: str, limit: int) -> list[ConversationTurn]:
        """Return most recent conversation turns for context assembly."""
        raise NotImplementedError

    def get_full_conversation(self, conversation_id: str) -> list[ConversationTurn]:
        """Return full turn history for evaluation or analytics."""
        raise NotImplementedError


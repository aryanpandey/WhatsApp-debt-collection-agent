"""Structured event logging contracts for auditability."""

from __future__ import annotations

from datetime import datetime
from typing import Any


class EventLogStore:
    """Writes immutable audit logs for all key decisions and actions."""

    def log_classification(self, conversation_id: str, payload: dict[str, Any]) -> None:
        """Log borrower classification output and metadata."""
        raise NotImplementedError

    def log_transition(
        self,
        conversation_id: str,
        from_state: str,
        to_state: str,
        timestamp: datetime,
    ) -> None:
        """Log a state transition for invariant and trace checks."""
        raise NotImplementedError

    def log_action(self, conversation_id: str, action_type: str, payload: dict[str, Any]) -> None:
        """Log action request/execution details."""
        raise NotImplementedError

    def log_compliance(self, conversation_id: str, payload: dict[str, Any]) -> None:
        """Log compliance decision flags and rationale."""
        raise NotImplementedError


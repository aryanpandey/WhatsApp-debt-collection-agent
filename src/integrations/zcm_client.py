"""ZCM integration contracts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SettlementQuote:
    """Settlement quote payload returned by ZCM system."""

    approved_amount: float
    currency: str
    quote_id: str


class ZCMClient:
    """Communicates with ZCM for settlement approvals and escalations."""

    def request_settlement_quote(
        self,
        conversation_id: str,
        pos: float,
        tos: float,
        dpd: int,
    ) -> str:
        """Submit settlement request and return request identifier."""
        raise NotImplementedError

    def fetch_settlement_quote(self, request_id: str) -> SettlementQuote | None:
        """Fetch approved settlement quote or None if still pending."""
        raise NotImplementedError

    def escalate_conversation(self, conversation_id: str, reason: str) -> str:
        """Escalate conversation to human handler and return ticket identifier."""
        raise NotImplementedError


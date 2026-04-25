"""Payment system integration contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(slots=True)
class PaymentRecord:
    """Payment information returned by payments system."""

    payment_id: str
    conversation_id: str
    amount: float
    currency: str
    paid_at: datetime


class PaymentClient:
    """Fetches payment status and records linked to conversation/account."""

    def has_payment(self, conversation_id: str) -> bool:
        """Return whether any payment has been received for conversation."""
        raise NotImplementedError

    def fetch_latest_payment(self, conversation_id: str) -> PaymentRecord | None:
        """Return latest payment record or None if unavailable."""
        raise NotImplementedError


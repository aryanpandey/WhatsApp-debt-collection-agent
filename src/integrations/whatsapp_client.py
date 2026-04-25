"""WhatsApp transport client contracts."""

from __future__ import annotations


class WhatsAppClient:
    """Sends outbound WhatsApp messages to borrowers."""

    def send_message(self, conversation_id: str, borrower_id: str, text: str) -> str:
        """Send outbound message and return provider message identifier."""
        raise NotImplementedError


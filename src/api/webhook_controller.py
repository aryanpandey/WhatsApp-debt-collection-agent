"""Webhook controller interfaces for borrower and system inputs."""

from __future__ import annotations

from src.api.dto import BorrowerMessageRequest, SystemEventRequest, WebhookResponse


class WebhookController:
    """Receives transport requests and delegates to orchestrator."""

    def handle_borrower_message(self, request: BorrowerMessageRequest) -> WebhookResponse:
        """Validate borrower payload and enqueue/process a borrower turn."""
        raise NotImplementedError

    def handle_system_event(self, request: SystemEventRequest) -> WebhookResponse:
        """Validate system event payload and enqueue/process event turn."""
        raise NotImplementedError

    def health_check(self) -> dict[str, str]:
        """Return controller health and readiness metadata."""
        raise NotImplementedError


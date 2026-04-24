"""Action execution contracts for external side effects."""

from __future__ import annotations

from src.actions.action_models import ActionRequest, ActionResult


class ActionExecutor:
    """Executes action requests by calling integration clients."""

    def execute(self, request: ActionRequest) -> ActionResult:
        """Execute action and return a structured result object."""
        raise NotImplementedError

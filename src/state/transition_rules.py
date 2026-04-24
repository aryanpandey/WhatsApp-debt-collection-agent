"""Transition policy contracts linking inputs to candidate spec transitions."""

from __future__ import annotations

from src.state.spec_states import (
    BorrowerClassification,
    ConfidenceLevel,
    SpecState,
    SystemEventType,
)


class TransitionResolver:
    """Resolves candidate next spec state before policy/compliance overrides."""

    def from_borrower_signal(
        self,
        current_state: SpecState,
        classification: BorrowerClassification,
        confidence: ConfidenceLevel,
    ) -> SpecState:
        """Map classification signal to candidate next spec state."""
        raise NotImplementedError

    def from_system_event(
        self,
        current_state: SpecState,
        event_type: SystemEventType,
    ) -> SpecState:
        """Map system event to candidate next spec state."""
        raise NotImplementedError


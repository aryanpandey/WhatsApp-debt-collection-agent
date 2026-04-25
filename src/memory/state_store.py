"""State persistence contracts for spec, micro, and execution states."""

from __future__ import annotations

from src.state.execution_states import ExecutionState
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState


class StateStore:
    """Persists state layers for each conversation."""

    def get_spec_state(self, conversation_id: str) -> SpecState:
        """Load current spec state for conversation."""
        raise NotImplementedError

    def set_spec_state(self, conversation_id: str, state: SpecState) -> None:
        """Persist current spec state for conversation."""
        raise NotImplementedError

    def get_micro_state(self, conversation_id: str) -> ProbabilisticMicroState | None:
        """Load latest persisted probabilistic negotiation micro-state."""
        raise NotImplementedError

    def set_micro_state(self, conversation_id: str, micro_state: ProbabilisticMicroState) -> None:
        """Persist latest full negotiation belief-state snapshot."""
        raise NotImplementedError

    def get_execution_state(self, conversation_id: str) -> ExecutionState:
        """Load current internal execution state for pipeline control."""
        raise NotImplementedError

    def set_execution_state(self, conversation_id: str, state: ExecutionState) -> None:
        """Persist current internal execution state."""
        raise NotImplementedError

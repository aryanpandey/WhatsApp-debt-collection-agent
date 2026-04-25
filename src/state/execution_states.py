"""Internal execution states for turn-level orchestration control."""

from enum import Enum


class ExecutionState(str, Enum):
    """Pipeline control states not exposed as external conversation states."""

    CLASSIFICATION_PENDING = "classification_pending"
    POLICY_DECISION_PENDING = "policy_decision_pending"
    COMPLIANCE_CHECK_PENDING = "compliance_check_pending"
    RESPONSE_GENERATION_PENDING = "response_generation_pending"
    ACTION_EXECUTION_PENDING = "action_execution_pending"
    AWAITING_EXTERNAL_EVENT = "awaiting_external_event"
    RETRY_STATE = "retry_state"


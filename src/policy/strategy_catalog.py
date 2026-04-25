"""Policy strategy taxonomy."""

from enum import Enum


class MessageStrategy(str, Enum):
    """Named message strategy options available to policy engine."""

    VERIFY_IDENTITY = "verify_identity"
    DISCOVERY_PROBING = "discovery_probing"
    SETTLEMENT_POSITIONING = "settlement_positioning"
    NEGOTIATION_PUSH = "negotiation_push"
    EMPATHY_SUPPORT = "empathy_support"
    COMMITMENT_LOCK = "commitment_lock"
    ESCALATION_HANDOFF = "escalation_handoff"
    FOLLOWUP_REMINDER = "followup_reminder"


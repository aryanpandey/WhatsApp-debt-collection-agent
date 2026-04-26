"""Domain-level data contracts for conversations and decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(slots=True)
class BorrowerMessage:
    """Represents an inbound borrower message from WhatsApp."""

    conversation_id: str
    borrower_id: str
    text: str
    received_at: datetime
    channel: str = "whatsapp"


@dataclass(slots=True)
class SystemEvent:
    """Represents a non-message system event (payment, timeout, ZCM response)."""

    conversation_id: str
    event_type: str
    payload: dict[str, Any]
    occurred_at: datetime


@dataclass(slots=True)
class ClassificationResult:
    """Holds primary borrower intent classification with confidence."""

    label: str
    confidence: str
    rationale: str | None = None


@dataclass(slots=True)
class MicroStateSnapshot:
    """Stores inferred negotiation micro-state dimensions for a single turn."""

    belief_state: dict[str, Any] = field(default_factory=dict)
    projected_labels: dict[str, str] = field(default_factory=dict)
    ability_to_pay: str = "unknown"
    willingness_to_pay: str = "unknown"
    trust_level: str = "unknown"
    cooperation_level: str = "unknown"
    urgency_sensitivity: str = "unknown"
    negotiation_phase: str = "unknown"
    settlement_state: str | None = None
    amount_response_state: str | None = None
    commitment_state: str | None = None


@dataclass(slots=True)
class ComplianceDecision:
    """Represents compliance assessment outcome and escalation requirement."""

    requires_escalation: bool
    reasons: list[str] = field(default_factory=list)
    dnc_detected: bool = False
    legal_threat_detected: bool = False
    abuse_detected: bool = False
    severe_hardship_detected: bool = False
    financial_hardship_detected: bool = False


@dataclass(slots=True)
class PolicyDecision:
    """Represents the policy-selected strategy and candidate next state."""

    strategy: str
    candidate_next_spec_state: str
    policy_notes: str | None = None


@dataclass(slots=True)
class ActionDecision:
    """Represents action selected for a transition, if any."""

    action_type: str | None
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ResponsePlan:
    """Represents response generation inputs and generated borrower text."""

    language: str
    style_guardrails: list[str]
    message_text: str
    regenerated_for_compliance: bool = False
    compliance_mismatch_type: str | None = None


@dataclass(slots=True)
class ConversationTurn:
    """Normalized event logged for each orchestrator cycle."""

    conversation_id: str
    timestamp: datetime
    inbound_type: str
    inbound_payload: dict[str, Any]
    spec_state_before: str
    spec_state_after: str
    micro_state: MicroStateSnapshot | None
    classification: ClassificationResult | None
    compliance: ComplianceDecision | None
    policy: PolicyDecision | None
    action: ActionDecision | None
    outbound_message: str | None


@dataclass(slots=True)
class ConversationContext:
    """Aggregated context required to make a turn-level decision."""

    conversation_id: str
    borrower_id: str
    spec_state: str
    execution_state: str
    micro_state: MicroStateSnapshot | None
    pos: float | None
    tos: float | None
    settlement_floor: float | None
    metadata: dict[str, Any] = field(default_factory=dict)

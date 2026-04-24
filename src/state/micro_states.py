"""Negotiation micro-state taxonomy used for policy intelligence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.state.spec_states import SpecState


class AbilityToPay(str, Enum):
    """Ability-to-pay inference labels."""

    CAN_PAY_FULL = "can_pay_full"
    CAN_PAY_PARTIAL = "can_pay_partial"
    CANNOT_PAY = "cannot_pay"
    UNKNOWN = "unknown"


class WillingnessToPay(str, Enum):
    """Willingness-to-pay inference labels."""

    WILLING = "willing"
    HESITANT = "hesitant"
    REFUSING = "refusing"
    UNKNOWN = "unknown"


class TrustLevel(str, Enum):
    """Borrower trust in the process."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class CooperationLevel(str, Enum):
    """Borrower cooperation behavior."""

    COOPERATIVE = "cooperative"
    EVASIVE = "evasive"
    HOSTILE = "hostile"


class UrgencySensitivity(str, Enum):
    """Urgency inferred from account risk and borrower behavior."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class NegotiationPhase(str, Enum):
    """Current phase of negotiation progression."""

    DISCOVERY = "discovery"
    ALIGNMENT = "alignment"
    NEGOTIATION = "negotiation"
    COMMITMENT = "commitment"


class SettlementState(str, Enum):
    """Micro-states inside settlement_explained."""

    UNDERSTANDS_OPTIONS = "understands_options"
    CONFUSED = "confused"
    SKEPTICAL = "skeptical"
    NEGOTIATING = "negotiating"


class AmountResponseState(str, Enum):
    """Micro-states inside amount_sent."""

    ACCEPTS_AMOUNT = "accepts_amount"
    COUNTERS_LOWER = "counters_lower"
    ASKS_TIME = "asks_time"
    REJECTS = "rejects"


class CommitmentState(str, Enum):
    """Micro-states inside date_amount_asked."""

    STRONG_COMMITMENT = "strong_commitment"
    WEAK_COMMITMENT = "weak_commitment"
    VAGUE_COMMITMENT = "vague_commitment"


@dataclass(slots=True)
class NegotiationMicroState:
    """Composite negotiation micro-state used as policy input."""

    ability_to_pay: AbilityToPay
    willingness_to_pay: WillingnessToPay
    trust_level: TrustLevel
    cooperation_level: CooperationLevel
    urgency_sensitivity: UrgencySensitivity
    negotiation_phase: NegotiationPhase
    settlement_state: SettlementState | None = None
    amount_response_state: AmountResponseState | None = None
    commitment_state: CommitmentState | None = None


class MicroStateTaxonomy:
    """Validates and scopes micro-states by current spec state."""

    def validate_for_spec_state(
        self,
        spec_state: SpecState,
        micro_state: NegotiationMicroState,
    ) -> bool:
        """Return whether a micro-state combination is valid for a spec state."""
        raise NotImplementedError

    def required_dimensions(self, spec_state: SpecState) -> set[str]:
        """Return required micro-state dimensions for a given spec state."""
        raise NotImplementedError


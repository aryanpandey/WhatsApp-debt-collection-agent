"""Policy decisions conditioned on spec state and probabilistic micro-state."""

from __future__ import annotations

from dataclasses import dataclass, fields

from src.domain.models import ClassificationResult, ConversationContext, PolicyDecision
from src.policy.strategy_catalog import MessageStrategy
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState, SpecStateMachine


@dataclass(frozen=True, slots=True)
class PolicyThresholds:
    """Probability thresholds for micro-state-conditioned policy decisions."""

    settlement_atp: float = 0.50
    settlement_wtp: float = 0.25
    closure_atp: float = 0.55
    refusal_wtp: float = 0.50
    hostile_cooperation: float = 0.50
    hardship_atp: float = 0.45
    low_trust: float = 0.25
    willing_commitment: float = 0.25
    high_trust: float = 0.50

    def __post_init__(self) -> None:
        """Validate all thresholds are probabilities."""
        for field in fields(self):
            name = field.name
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")


class PolicyEngine:
    """Selects strategy and candidate next state from spec+micro context."""

    def __init__(
        self,
        *,
        thresholds: PolicyThresholds | None = None,
        state_machine: SpecStateMachine | None = None,
    ) -> None:
        """Configure policy thresholds and state-transition guardrails."""
        self.thresholds = thresholds or PolicyThresholds()
        self.state_machine = state_machine or SpecStateMachine()

    def decide(
        self,
        context: ConversationContext,
        current_state: SpecState,
        classification: ClassificationResult | None,
        micro_state: ProbabilisticMicroState | None,
    ) -> PolicyDecision:
        """Return policy output using probability thresholds from micro-state beliefs.

        Priority order
        --------------
        1. Terminal states → canned handoff
        2. ``disputes`` classification → always escalate (hard signal)
        3. ``INTENT_ASKED`` consolidated block — handles resolution intent,
           misclassified ``refuses``, empathy, and discovery in one place so
           that cooperative borrowers are never prematurely escalated
        4. ``refuses`` classification outside ``INTENT_ASKED`` → escalate
        5. Micro-state escalation risk (hostility / refusal probability)
        6. Early-state routing (NEW / VERIFICATION)
        7. Empathy / trust-repair guards
        8. State-specific policies (settlement, amount, commitment …)
        """
        if self.state_machine.is_terminal_state(current_state):
            return PolicyDecision(
                strategy=MessageStrategy.ESCALATION_HANDOFF.value,
                candidate_next_spec_state=current_state.value,
                policy_notes="terminal_state_no_automated_progression",
            )

        if _classification_label(classification) == "disputes":
            return self._decision(
                current_state,
                SpecState.ESCALATED,
                MessageStrategy.ESCALATION_HANDOFF,
                "dispute_classification",
            )

        if current_state == SpecState.INTENT_ASKED:
            return self._intent_asked_policy(context, current_state, classification, micro_state)

        if _is_high_risk_classification(classification):
            return self._decision(
                current_state,
                SpecState.ESCALATED,
                MessageStrategy.ESCALATION_HANDOFF,
                "refusal_or_dispute_classification",
            )

        if self._escalation_risk(micro_state):
            return self._decision(
                current_state,
                SpecState.ESCALATED,
                MessageStrategy.ESCALATION_HANDOFF,
                "micro_state_hostility_or_refusal_risk",
            )

        if current_state in {SpecState.NEW, SpecState.MESSAGE_RECEIVED, SpecState.VERIFICATION}:
            return self._early_state_policy(context, current_state)

        if self._empathy_needed(micro_state):
            return self._decision(
                current_state,
                current_state,
                MessageStrategy.EMPATHY_SUPPORT,
                "cannot_pay_probability_crossed_empathy_threshold",
            )

        if self._trust_repair_needed(micro_state):
            return self._decision(
                current_state,
                current_state,
                MessageStrategy.DISCOVERY_PROBING,
                "low_trust_probability_requires_trust_repair",
            )

        if current_state == SpecState.SETTLEMENT_EXPLAINED:
            return self._settlement_policy(current_state, micro_state)

        if current_state == SpecState.AMOUNT_PENDING:
            return self._amount_pending_policy(current_state, classification, micro_state)

        if current_state == SpecState.AMOUNT_SENT:
            return self._amount_sent_policy(current_state, micro_state)

        if current_state == SpecState.DATE_AMOUNT_ASKED:
            return self._decision(
                current_state,
                SpecState.DATE_AMOUNT_ASKED,
                MessageStrategy.COMMITMENT_LOCK,
                "capture_specific_payment_date_and_amount",
            )

        if current_state == SpecState.PAYMENT_CONFIRMED:
            return self._payment_confirmed_policy(current_state, classification)

        return self._decision(
            current_state,
            current_state,
            MessageStrategy.DISCOVERY_PROBING,
            "default_policy_hold_state",
        )

    def apply_compliance_override(
        self,
        decision: PolicyDecision,
        requires_escalation: bool,
    ) -> PolicyDecision:
        """Override policy decision when compliance requires immediate escalation."""
        if not requires_escalation:
            return decision
        return PolicyDecision(
            strategy=MessageStrategy.ESCALATION_HANDOFF.value,
            candidate_next_spec_state=SpecState.ESCALATED.value,
            policy_notes="compliance_override_requires_escalation",
        )

    def _early_state_policy(self, context: ConversationContext, current_state: SpecState) -> PolicyDecision:
        """Return policy for pre-intent verification states."""
        if current_state == SpecState.NEW:
            return self._decision(
                current_state,
                SpecState.MESSAGE_RECEIVED,
                MessageStrategy.DISCOVERY_PROBING,
                "borrower_message_received",
            )
        if context.metadata.get("identity_verified") is True:
            return self._decision(
                current_state,
                SpecState.INTENT_ASKED,
                MessageStrategy.FULL_PAYMENT_REQUEST,
                "identity_verified_request_full_payment",
            )
        if current_state == SpecState.MESSAGE_RECEIVED:
            return self._decision(
                current_state,
                SpecState.VERIFICATION,
                MessageStrategy.VERIFY_IDENTITY,
                "identity_verification_required",
            )
        return self._decision(
            current_state,
            SpecState.VERIFICATION,
            MessageStrategy.VERIFY_IDENTITY,
            "identity_not_verified_hold_verification",
        )

    def _intent_asked_policy(
        self,
        context: ConversationContext,
        current_state: SpecState,
        classification: ClassificationResult | None,
        micro_state: ProbabilisticMicroState | None,
    ) -> PolicyDecision:
        """Consolidated policy for the INTENT_ASKED state.

        The BiLSTM classifier's ``refuses`` label conflates "refuses full
        payment but open to settlement" with "refuses all engagement".  To
        avoid premature escalation of cooperative borrowers, ``refuses``
        only triggers escalation here when the micro-state *also* shows
        hostility or refusal.  Otherwise the borrower gets the benefit of
        the doubt and is routed through the normal intent flow.

        Micro-state escalation risk alone (without a ``refuses``
        classification) still escalates provided no resolution intent is
        present — genuinely hostile borrowers are caught even if the
        classifier returns ``unclear`` or ``None``.
        """
        if (
            _classification_label(classification) == "refuses"
            and self._escalation_risk(micro_state)
        ):
            return self._decision(
                current_state,
                SpecState.ESCALATED,
                MessageStrategy.ESCALATION_HANDOFF,
                "refuses_classification_corroborated_by_hostile_micro_state",
            )

        if self._escalation_risk(micro_state) and not _has_resolution_intent(classification):
            return self._decision(
                current_state,
                SpecState.ESCALATED,
                MessageStrategy.ESCALATION_HANDOFF,
                "micro_state_hostility_or_refusal_risk",
            )

        return self._intent_policy(context, current_state, classification, micro_state)

    def _intent_policy(
        self,
        context: ConversationContext,
        current_state: SpecState,
        classification: ClassificationResult | None,
        micro_state: ProbabilisticMicroState | None,
    ) -> PolicyDecision:
        """Return policy for intent discovery.

        Flow priority:
        1. If borrower explicitly asks for settlement/closure → move to settlement
        2. If borrower signals hardship → empathy path (not escalation)
        3. Otherwise → request full payment of POS first
        """
        label = _classification_label(classification)

        if label in {"wants_settlement", "wants_closure"}:
            return self._decision(
                current_state,
                SpecState.SETTLEMENT_EXPLAINED,
                MessageStrategy.SETTLEMENT_POSITIONING,
                "explicit_resolution_intent_detected",
            )

        if label == "hardship":
            return self._decision(
                current_state,
                SpecState.SETTLEMENT_EXPLAINED,
                MessageStrategy.HARDSHIP_SETTLEMENT,
                "borrower_raised_hardship_offer_settlement",
            )

        if not context.metadata.get("full_payment_requested"):
            return self._decision(
                current_state,
                SpecState.INTENT_ASKED,
                MessageStrategy.FULL_PAYMENT_REQUEST,
                "request_full_payment_before_settlement",
            )

        if label == "asks_time":
            return self._decision(
                current_state,
                SpecState.INTENT_ASKED,
                MessageStrategy.DISCOVERY_PROBING,
                "borrower_asking_for_time_continue_discovery",
            )

        return self._decision(
            current_state,
            SpecState.SETTLEMENT_EXPLAINED,
            MessageStrategy.SETTLEMENT_POSITIONING,
            "borrower_responded_after_full_payment_advance_to_settlement",
        )

    def _settlement_policy(
        self,
        current_state: SpecState,
        micro_state: ProbabilisticMicroState | None,
    ) -> PolicyDecision:
        """Return policy after settlement options are explained."""
        if micro_state and self._prob(micro_state, "wtp", "willing") >= self.thresholds.settlement_wtp:
            return self._decision(
                current_state,
                SpecState.AMOUNT_PENDING,
                MessageStrategy.NEGOTIATION_PUSH,
                "borrower_willing_after_options_request_amount",
            )
        return self._decision(
            current_state,
            SpecState.SETTLEMENT_EXPLAINED,
            MessageStrategy.SETTLEMENT_POSITIONING,
            "options_need_reinforcement_or_clarification",
        )

    def _amount_pending_policy(
        self,
        current_state: SpecState,
        classification: ClassificationResult | None,
        micro_state: ProbabilisticMicroState | None,
    ) -> PolicyDecision:
        """Return policy when settlement amount is pending.

        Checks for borrower closure signals before defaulting to negotiation.
        A borrower who explicitly asks to end the conversation or says goodbye
        should be moved to dormant rather than looped indefinitely.
        """
        label = _classification_label(classification)

        if label == "wants_closure" or self._borrower_disengaging(micro_state):
            return self._decision(
                current_state,
                SpecState.DORMANT,
                MessageStrategy.GRACEFUL_CLOSE,
                "borrower_requested_conversation_end_after_settlement_agreement",
            )

        return self._decision(
            current_state,
            SpecState.AMOUNT_PENDING,
            MessageStrategy.NEGOTIATION_PUSH,
            "waiting_for_settlement_amount_action_or_external_response",
        )

    def _amount_sent_policy(
        self,
        current_state: SpecState,
        micro_state: ProbabilisticMicroState | None,
    ) -> PolicyDecision:
        """Return policy after approved amount has been sent."""
        if micro_state and (
            self._prob(micro_state, "wtp", "willing") >= self.thresholds.willing_commitment
            and self._prob(micro_state, "trust", "high") >= self.thresholds.high_trust
        ):
            return self._decision(
                current_state,
                SpecState.DATE_AMOUNT_ASKED,
                MessageStrategy.COMMITMENT_LOCK,
                "high_trust_willing_borrower_ready_for_commitment",
            )
        return self._decision(
            current_state,
            SpecState.AMOUNT_SENT,
            MessageStrategy.NEGOTIATION_PUSH,
            "amount_response_not_ready_for_commitment",
        )

    def _payment_confirmed_policy(
        self,
        current_state: SpecState,
        classification: ClassificationResult | None,
    ) -> PolicyDecision:
        """Return policy after payment has been confirmed.

        Advances to dormant when the borrower signals closure or gives a
        clear cooperative response (e.g. "thank you"), ending the conversation
        gracefully. Otherwise holds state with a follow-up reminder.
        """
        label = _classification_label(classification)
        if label in {"wants_closure", "clear_response"}:
            return self._decision(
                current_state,
                SpecState.DORMANT,
                MessageStrategy.GRACEFUL_CLOSE,
                "payment_confirmed_borrower_closing_conversation",
            )
        return self._decision(
            current_state,
            SpecState.PAYMENT_CONFIRMED,
            MessageStrategy.FOLLOWUP_REMINDER,
            "payment_confirmed_no_further_collection_push",
        )

    def _decision(
        self,
        current_state: SpecState,
        candidate_next_state: SpecState,
        strategy: MessageStrategy,
        notes: str,
    ) -> PolicyDecision:
        """Create a policy decision guarded by spec transition legality."""
        if not self.state_machine.validate_transition(current_state, candidate_next_state):
            candidate_next_state = current_state
            notes = f"{notes}; candidate_blocked_by_spec_state_machine"
        return PolicyDecision(
            strategy=strategy.value,
            candidate_next_spec_state=candidate_next_state.value,
            policy_notes=notes,
        )

    def _escalation_risk(self, micro_state: ProbabilisticMicroState | None) -> bool:
        """Return whether micro-state probabilities indicate escalation risk."""
        return bool(
            micro_state
            and (
                self._prob(micro_state, "wtp", "refusing") >= self.thresholds.refusal_wtp
                or self._prob(micro_state, "cooperation", "hostile") >= self.thresholds.hostile_cooperation
            )
        )

    def _empathy_needed(self, micro_state: ProbabilisticMicroState | None) -> bool:
        """Return whether cannot-pay belief requires empathy-first strategy."""
        return bool(micro_state and self._prob(micro_state, "atp", "cannot_pay") >= self.thresholds.hardship_atp)

    def _trust_repair_needed(self, micro_state: ProbabilisticMicroState | None) -> bool:
        """Return whether low trust should hold state for trust repair."""
        return bool(micro_state and self._prob(micro_state, "trust", "low") >= self.thresholds.low_trust)

    def _borrower_disengaging(self, micro_state: ProbabilisticMicroState | None) -> bool:
        """Return whether micro-state signals the borrower wants to end the conversation.

        Detects cooperative-but-disengaging borrowers: not hostile/refusing (they
        already agreed to pay) but signaling they want to stop chatting. Typical
        pattern: hesitant WTP + non-hostile cooperation + negotiation phase past
        discovery.
        """
        if micro_state is None:
            return False
        hesitant = self._prob(micro_state, "wtp", "hesitant")
        willing = self._prob(micro_state, "wtp", "willing")
        hostile = self._prob(micro_state, "cooperation", "hostile")
        commitment_phase = self._prob(micro_state, "phase", "commitment")
        negotiation_phase = self._prob(micro_state, "phase", "negotiation")
        return (
            hesitant >= 0.40
            and willing < 0.25
            and hostile < 0.30
            and (commitment_phase + negotiation_phase) >= 0.40
        )

    @staticmethod
    def _prob(micro_state: ProbabilisticMicroState, dimension: str, label: str) -> float:
        """Read a micro-state probability."""
        return micro_state.probability(dimension, label)


def _classification_label(classification: ClassificationResult | None) -> str | None:
    """Return normalized classification label."""
    return classification.label if classification else None


def _has_resolution_intent(classification: ClassificationResult | None) -> bool:
    """Return whether the classifier detected explicit settlement, closure, or hardship intent.

    These labels indicate a cooperative borrower who wants to resolve the debt
    through negotiation. They must be routed to the intent policy before
    micro-state guards (escalation risk, empathy) can block them.
    """
    return _classification_label(classification) in {"wants_settlement", "wants_closure", "hardship"}


def _is_high_risk_classification(classification: ClassificationResult | None) -> bool:
    """Return whether the classifier produced a hard escalation signal.

    Hardship is handled with empathy in the intent policy, not as an
    immediate escalation trigger.
    """
    return _classification_label(classification) in {"refuses", "disputes"}

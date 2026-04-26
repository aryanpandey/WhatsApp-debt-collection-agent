"""Unit tests for Block 4 micro-state-conditioned policy engine."""

from __future__ import annotations

import pytest

from src.domain.models import ClassificationResult, ConversationContext
from src.policy.policy_engine import PolicyEngine, PolicyThresholds
from src.policy.strategy_catalog import MessageStrategy
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState


@pytest.fixture
def context() -> ConversationContext:
    """Create a minimal policy context."""
    return ConversationContext(
        conversation_id="c1",
        borrower_id="b1",
        spec_state="intent_asked",
        execution_state="policy_decision_pending",
        micro_state=None,
        pos=50000,
        tos=65000,
        settlement_floor=30000,
        metadata={},
    )


def belief(
    *,
    atp: dict[str, float] | None = None,
    wtp: dict[str, float] | None = None,
    trust: dict[str, float] | None = None,
    cooperation: dict[str, float] | None = None,
) -> ProbabilisticMicroState:
    """Create a policy-focused probabilistic micro-state."""
    return ProbabilisticMicroState.from_likelihoods(
        atp=atp or {"unknown": 1.0},
        wtp=wtp or {"unknown": 1.0},
        trust=trust or {"medium": 1.0},
        cooperation=cooperation or {"cooperative": 1.0},
        urgency={"medium": 1.0},
        phase={"discovery": 1.0},
    )


def test_intent_policy_requests_full_payment_before_settlement(
    context: ConversationContext,
) -> None:
    """Micro-state probabilities alone should NOT trigger settlement; ask for full payment first."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=None,
        micro_state=belief(
            atp={"can_pay_partial": 0.7},
            wtp={"willing": 0.6},
        ),
    )

    assert decision.strategy == MessageStrategy.FULL_PAYMENT_REQUEST.value
    assert decision.candidate_next_spec_state == SpecState.INTENT_ASKED.value
    assert "full_payment" in decision.policy_notes


def test_explicit_settlement_classification_can_move_to_settlement_without_micro_state(
    context: ConversationContext,
) -> None:
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="wants_settlement", confidence="high"),
        micro_state=None,
    )

    assert decision.strategy == MessageStrategy.SETTLEMENT_POSITIONING.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value


def test_refusal_probability_escalates_from_intent(
    context: ConversationContext,
) -> None:
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=None,
        micro_state=belief(wtp={"refusing": 0.8}),
    )

    assert decision.strategy == MessageStrategy.ESCALATION_HANDOFF.value
    assert decision.candidate_next_spec_state == SpecState.ESCALATED.value


def test_hardship_probability_in_intent_asked_delegates_to_intent_policy(
    context: ConversationContext,
) -> None:
    """High cannot_pay probability in INTENT_ASKED should delegate to the
    intent policy (which requests full payment first) rather than returning
    a bare empathy response that blocks the settlement flow."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=None,
        micro_state=belief(atp={"cannot_pay": 0.6}),
    )

    assert decision.strategy == MessageStrategy.FULL_PAYMENT_REQUEST.value
    assert decision.candidate_next_spec_state == SpecState.INTENT_ASKED.value


def test_hardship_classification_routes_to_settlement(
    context: ConversationContext,
) -> None:
    """When the classifier labels a message as hardship, the policy should offer settlement."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="hardship", confidence="high"),
        micro_state=None,
    )

    assert decision.strategy == MessageStrategy.HARDSHIP_SETTLEMENT.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value
    assert "hardship" in decision.policy_notes


def test_low_trust_holds_state_for_trust_repair(
    context: ConversationContext,
) -> None:
    decision = PolicyEngine().decide(
        context,
        SpecState.SETTLEMENT_EXPLAINED,
        classification=None,
        micro_state=belief(
            wtp={"willing": 0.8},
            trust={"low": 0.7},
        ),
    )

    assert decision.strategy == MessageStrategy.DISCOVERY_PROBING.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value
    assert "low_trust" in (decision.policy_notes or "")


def test_settlement_explained_requests_amount_when_willing(
    context: ConversationContext,
) -> None:
    decision = PolicyEngine().decide(
        context,
        SpecState.SETTLEMENT_EXPLAINED,
        classification=None,
        micro_state=belief(wtp={"willing": 0.8}),
    )

    assert decision.strategy == MessageStrategy.NEGOTIATION_PUSH.value
    assert decision.candidate_next_spec_state == SpecState.AMOUNT_PENDING.value


def test_amount_sent_moves_to_commitment_when_trust_and_willingness_are_high(
    context: ConversationContext,
) -> None:
    decision = PolicyEngine().decide(
        context,
        SpecState.AMOUNT_SENT,
        classification=None,
        micro_state=belief(
            wtp={"willing": 0.7},
            trust={"high": 0.8},
        ),
    )

    assert decision.strategy == MessageStrategy.COMMITMENT_LOCK.value
    assert decision.candidate_next_spec_state == SpecState.DATE_AMOUNT_ASKED.value


def test_verification_holds_until_identity_verified(context: ConversationContext) -> None:
    engine = PolicyEngine()

    held = engine.decide(context, SpecState.VERIFICATION, classification=None, micro_state=None)
    assert held.candidate_next_spec_state == SpecState.VERIFICATION.value

    context.metadata["identity_verified"] = True
    advanced = engine.decide(context, SpecState.VERIFICATION, classification=None, micro_state=None)
    assert advanced.candidate_next_spec_state == SpecState.INTENT_ASKED.value


def test_compliance_override_replaces_policy_decision(context: ConversationContext) -> None:
    engine = PolicyEngine()
    original = engine.decide(
        context,
        SpecState.INTENT_ASKED,
        classification=None,
        micro_state=belief(atp={"can_pay_partial": 0.7}, wtp={"willing": 0.7}),
    )

    overridden = engine.apply_compliance_override(original, requires_escalation=True)

    assert overridden.strategy == MessageStrategy.ESCALATION_HANDOFF.value
    assert overridden.candidate_next_spec_state == SpecState.ESCALATED.value
    assert overridden.policy_notes == "compliance_override_requires_escalation"


def test_amount_pending_defaults_to_negotiation_push(
    context: ConversationContext,
) -> None:
    """Without closure signals, amount_pending should keep pushing negotiation."""
    decision = PolicyEngine().decide(
        context,
        SpecState.AMOUNT_PENDING,
        classification=ClassificationResult(label="clear_response", confidence="high"),
        micro_state=belief(wtp={"willing": 0.8}),
    )

    assert decision.strategy == MessageStrategy.NEGOTIATION_PUSH.value
    assert decision.candidate_next_spec_state == SpecState.AMOUNT_PENDING.value


def test_amount_pending_moves_to_dormant_on_wants_closure_classification(
    context: ConversationContext,
) -> None:
    """When borrower explicitly asks to end the conversation from amount_pending."""
    decision = PolicyEngine().decide(
        context,
        SpecState.AMOUNT_PENDING,
        classification=ClassificationResult(label="wants_closure", confidence="high"),
        micro_state=belief(wtp={"willing": 0.5}),
    )

    assert decision.strategy == MessageStrategy.GRACEFUL_CLOSE.value
    assert decision.candidate_next_spec_state == SpecState.DORMANT.value
    assert "conversation_end" in decision.policy_notes


def test_amount_pending_moves_to_dormant_on_disengaging_micro_state(
    context: ConversationContext,
) -> None:
    """When micro-state signals borrower is disengaging (hesitant + cooperative + late phase)."""
    disengaging = ProbabilisticMicroState.from_likelihoods(
        atp={"can_pay_partial": 0.7},
        wtp={"hesitant": 0.50, "willing": 0.15, "refusing": 0.10, "unknown": 0.25},
        trust={"medium": 0.6},
        cooperation={"cooperative": 0.6, "evasive": 0.3, "hostile": 0.1},
        urgency={"medium": 1.0},
        phase={"negotiation": 0.5, "commitment": 0.3},
    )
    decision = PolicyEngine().decide(
        context,
        SpecState.AMOUNT_PENDING,
        classification=ClassificationResult(label="unclear", confidence="high"),
        micro_state=disengaging,
    )

    assert decision.strategy == MessageStrategy.GRACEFUL_CLOSE.value
    assert decision.candidate_next_spec_state == SpecState.DORMANT.value


def test_amount_pending_does_not_close_when_borrower_is_willing(
    context: ConversationContext,
) -> None:
    """A willing borrower in amount_pending should NOT be moved to dormant."""
    willing = ProbabilisticMicroState.from_likelihoods(
        atp={"can_pay_partial": 0.7},
        wtp={"willing": 0.6, "hesitant": 0.2},
        trust={"medium": 0.6},
        cooperation={"cooperative": 0.8},
        urgency={"medium": 1.0},
        phase={"negotiation": 0.6, "commitment": 0.3},
    )
    decision = PolicyEngine().decide(
        context,
        SpecState.AMOUNT_PENDING,
        classification=ClassificationResult(label="unclear", confidence="high"),
        micro_state=willing,
    )

    assert decision.strategy == MessageStrategy.NEGOTIATION_PUSH.value
    assert decision.candidate_next_spec_state == SpecState.AMOUNT_PENDING.value


def test_settlement_intent_bypasses_micro_state_escalation_risk(
    context: ConversationContext,
) -> None:
    """A borrower who explicitly wants settlement should not be escalated even
    when micro-state wtp.refusing is high (which conflates 'refuses full
    payment' with 'refuses all engagement')."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="wants_settlement", confidence="high"),
        micro_state=belief(wtp={"refusing": 0.8}),
    )

    assert decision.strategy == MessageStrategy.SETTLEMENT_POSITIONING.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value


def test_hardship_intent_bypasses_empathy_guard_to_offer_settlement(
    context: ConversationContext,
) -> None:
    """A hardship classification should route to settlement even when
    atp.cannot_pay is high enough to trigger the empathy guard."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="hardship", confidence="high"),
        micro_state=belief(atp={"cannot_pay": 0.9}),
    )

    assert decision.strategy == MessageStrategy.HARDSHIP_SETTLEMENT.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value


def test_wants_closure_bypasses_escalation_risk_in_intent_asked(
    context: ConversationContext,
) -> None:
    """A wants_closure classification in INTENT_ASKED should move to
    settlement, not escalate on micro-state signals."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="wants_closure", confidence="high"),
        micro_state=belief(
            wtp={"refusing": 0.7},
            cooperation={"hostile": 0.4},
        ),
    )

    assert decision.strategy == MessageStrategy.SETTLEMENT_POSITIONING.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value


def test_empathy_in_intent_asked_delegates_to_intent_policy(
    context: ConversationContext,
) -> None:
    """When empathy triggers in INTENT_ASKED state but no explicit label is
    present, the intent policy should still delegate to intent policy (not
    return bare empathy). After full payment has been requested, the intent
    policy advances cooperative responses to settlement."""
    context.metadata["full_payment_requested"] = True
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="unclear", confidence="low"),
        micro_state=belief(atp={"cannot_pay": 0.7}),
    )

    assert decision.strategy != MessageStrategy.EMPATHY_SUPPORT.value
    assert decision.strategy == MessageStrategy.SETTLEMENT_POSITIONING.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value


def test_refuses_classification_without_hostile_micro_state_does_not_escalate(
    context: ConversationContext,
) -> None:
    """In INTENT_ASKED, 'refuses' alone should NOT escalate because the
    BiLSTM conflates 'refuses full payment' with 'refuses all engagement'.
    Without hostile micro-state corroboration, route through intent policy."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="refuses", confidence="high"),
        micro_state=belief(wtp={"willing": 0.5}),
    )

    assert decision.strategy != MessageStrategy.ESCALATION_HANDOFF.value
    assert decision.candidate_next_spec_state == SpecState.INTENT_ASKED.value


def test_refuses_classification_with_hostile_micro_state_escalates(
    context: ConversationContext,
) -> None:
    """In INTENT_ASKED, 'refuses' corroborated by hostile micro-state
    SHOULD escalate — this is a genuine refusal."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="refuses", confidence="high"),
        micro_state=belief(
            wtp={"refusing": 0.8},
            cooperation={"hostile": 0.6},
        ),
    )

    assert decision.strategy == MessageStrategy.ESCALATION_HANDOFF.value
    assert decision.candidate_next_spec_state == SpecState.ESCALATED.value


def test_empathy_fires_normally_outside_intent_asked(
    context: ConversationContext,
) -> None:
    """In non-INTENT_ASKED states the empathy guard should still return
    EMPATHY_SUPPORT as before."""
    decision = PolicyEngine().decide(
        context,
        SpecState.SETTLEMENT_EXPLAINED,
        classification=None,
        micro_state=belief(atp={"cannot_pay": 0.7}),
    )

    assert decision.strategy == MessageStrategy.EMPATHY_SUPPORT.value
    assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value


def test_cooperative_response_advances_to_settlement_after_full_payment_requested(
    context: ConversationContext,
) -> None:
    """After full payment has been requested, any cooperative borrower response
    (clear_response, unclear, etc.) should advance to settlement_explained
    instead of looping in discovery_probing."""
    context.metadata["full_payment_requested"] = True

    for label in ("clear_response", "unclear"):
        decision = PolicyEngine().decide(
            context,
            SpecState.INTENT_ASKED,
            classification=ClassificationResult(label=label, confidence="medium"),
            micro_state=None,
        )
        assert decision.strategy == MessageStrategy.SETTLEMENT_POSITIONING.value, f"failed for {label}"
        assert decision.candidate_next_spec_state == SpecState.SETTLEMENT_EXPLAINED.value, f"failed for {label}"


def test_asks_time_stays_in_intent_asked_after_full_payment_requested(
    context: ConversationContext,
) -> None:
    """asks_time is the only label that should keep the conversation in
    intent_asked after full payment has been requested."""
    context.metadata["full_payment_requested"] = True
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="asks_time", confidence="high"),
        micro_state=None,
    )

    assert decision.strategy == MessageStrategy.DISCOVERY_PROBING.value
    assert decision.candidate_next_spec_state == SpecState.INTENT_ASKED.value


def test_before_full_payment_requested_does_not_advance(
    context: ConversationContext,
) -> None:
    """Before full payment has been requested, cooperative responses should
    trigger the full payment request — not advance to settlement."""
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=ClassificationResult(label="clear_response", confidence="medium"),
        micro_state=None,
    )

    assert decision.strategy == MessageStrategy.FULL_PAYMENT_REQUEST.value
    assert decision.candidate_next_spec_state == SpecState.INTENT_ASKED.value


def test_policy_thresholds_reject_invalid_probabilities() -> None:
    with pytest.raises(ValueError):
        PolicyThresholds(settlement_atp=1.5)

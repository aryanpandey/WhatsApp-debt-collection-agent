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


def test_hardship_probability_holds_state_with_empathy_strategy(
    context: ConversationContext,
) -> None:
    decision = PolicyEngine().decide(
        context,
        SpecState.INTENT_ASKED,
        classification=None,
        micro_state=belief(atp={"cannot_pay": 0.6}),
    )

    assert decision.strategy == MessageStrategy.EMPATHY_SUPPORT.value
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


def test_policy_thresholds_reject_invalid_probabilities() -> None:
    with pytest.raises(ValueError):
        PolicyThresholds(settlement_atp=1.5)

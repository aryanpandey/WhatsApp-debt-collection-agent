"""Unit tests for Block 7 conversation orchestrator integration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import pytest

from src.actions.action_engine import ActionEngine
from src.domain.models import (
    BorrowerMessage,
    ClassificationResult,
    ComplianceDecision,
    ConversationContext,
    ResponsePlan,
    SystemEvent,
)
from src.memory.sqlite_conversation_store import SQLiteConversationStore
from src.memory.sqlite_event_log_store import SQLiteEventLogStore
from src.memory.sqlite_state_store import SQLiteStateStore
from src.memory.sqlite_trace_store import SQLiteTraceStore
from src.nlp.micro_state_engine import MicroStateEngine
from src.orchestrator.conversation_orchestrator import ConversationOrchestrator
from src.policy.policy_engine import PolicyEngine
from src.state.execution_states import ExecutionState
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState


@pytest.fixture
def stores(tmp_path):
    """Create SQLite stores for orchestrator tests."""
    db_path = tmp_path / "orchestrator.sqlite3"
    return {
        "state": SQLiteStateStore(db_path),
        "conversation": SQLiteConversationStore(db_path),
        "events": SQLiteEventLogStore(db_path),
        "traces": SQLiteTraceStore(db_path),
    }


def test_orchestrator_processes_borrower_message_and_persists_turn(stores) -> None:
    orchestrator = build_orchestrator(stores)

    turn = orchestrator.process_borrower_message(message("I want settlement"))

    assert turn.spec_state_before == "new"
    assert turn.spec_state_after == "message_received"
    assert turn.classification is not None
    assert turn.micro_state is not None
    assert turn.compliance is not None
    assert turn.policy is not None
    assert turn.outbound_message == "agent response"
    assert stores["state"].get_spec_state("c1") == SpecState.MESSAGE_RECEIVED
    assert stores["state"].get_execution_state("c1") == ExecutionState.AWAITING_EXTERNAL_EVENT
    assert stores["conversation"].get_full_conversation("c1") == [turn]
    assert [event.event_type for event in stores["events"].list_events("c1")] == [
        "classification",
        "compliance",
        "transition",
    ]
    trace = stores["traces"].list_traces("c1")[0]
    assert [step.name for step in trace.steps] == [
        "classification",
        "micro_state_inference",
        "compliance",
        "policy",
        "action_decision",
        "response_generation",
    ]


def test_orchestrator_can_start_with_agent_first_message(stores) -> None:
    orchestrator = build_orchestrator(stores)

    turn = orchestrator.ensure_agent_first_message(
        conversation_id="c1",
        borrower_id="b1",
        channel="localhost",
        borrower_name="Aryan Pandey",
        started_at=datetime(2026, 4, 24, tzinfo=UTC),
    )

    assert turn.inbound_type == "agent_initiated"
    assert turn.spec_state_before == "new"
    assert turn.spec_state_after == "new"
    assert turn.outbound_message == ConversationOrchestrator.initial_outbound_message("Aryan Pandey")
    assert "Riverline Financial Services" in turn.outbound_message
    assert "pending" in turn.outbound_message
    assert turn.classification is None
    assert turn.micro_state is None
    assert turn.compliance is None
    assert turn.action is None
    assert turn.policy is not None
    assert turn.policy.strategy == "initial_outreach"
    assert stores["state"].get_spec_state("c1") == SpecState.NEW
    assert stores["conversation"].get_full_conversation("c1") == [turn]
    assert [event.event_type for event in stores["events"].list_events("c1")] == []
    assert stores["traces"].list_traces("c1")[0].steps[0].name == "initial_outreach"


def test_orchestrator_applies_compliance_override_to_escalate(stores) -> None:
    orchestrator = build_orchestrator(stores, compliance=ComplianceDecision(requires_escalation=True, dnc_detected=True))

    turn = orchestrator.process_borrower_message(message("stop contacting me"))

    assert turn.spec_state_after == "escalated"
    assert turn.policy is not None
    assert turn.policy.strategy == "escalation_handoff"
    assert turn.action is not None
    assert turn.action.action_type == "escalate"
    assert stores["state"].get_spec_state("c1") == SpecState.ESCALATED


def test_orchestrator_processes_system_event(stores) -> None:
    orchestrator = build_orchestrator(stores)
    stores["state"].set_spec_state("c1", SpecState.AMOUNT_PENDING)
    event = SystemEvent(
        conversation_id="c1",
        event_type="zcm_response",
        payload={"settlement_amount": 42000},
        occurred_at=datetime(2026, 4, 24, tzinfo=UTC),
    )

    turn = orchestrator.process_system_event(event)

    assert turn.spec_state_before == "amount_pending"
    assert turn.spec_state_after == "amount_sent"
    assert turn.action is not None
    assert turn.action.action_type == "send_settlement_amount"
    assert stores["state"].get_spec_state("c1") == SpecState.AMOUNT_SENT


def test_financial_hardship_does_not_escalate(stores) -> None:
    """A 'medical emergency' message should route to settlement, not escalation."""
    stores["state"].set_spec_state("c1", SpecState.INTENT_ASKED)
    orchestrator = build_orchestrator(
        stores,
        classifier=HardshipClassifier(),
        compliance=ComplianceDecision(
            requires_escalation=False,
            financial_hardship_detected=True,
        ),
    )

    turn = orchestrator.process_borrower_message(
        message("I have a medical emergency and can't pay the full amount"),
    )

    assert turn.spec_state_after != "escalated"
    assert turn.policy is not None
    assert turn.policy.strategy == "hardship_settlement"
    assert turn.policy.candidate_next_spec_state == "settlement_explained"
    assert stores["state"].get_spec_state("c1") == SpecState.SETTLEMENT_EXPLAINED


def test_orchestrator_sets_retry_state_on_failure(stores) -> None:
    orchestrator = build_orchestrator(stores, classifier=FailingClassifier())

    with pytest.raises(RuntimeError):
        orchestrator.process_borrower_message(message("hello"))

    assert stores["state"].get_execution_state("c1") == ExecutionState.RETRY_STATE
    assert orchestrator.recover_from_retry_state("c1") is None
    assert stores["state"].get_execution_state("c1") == ExecutionState.AWAITING_EXTERNAL_EVENT


def build_orchestrator(
    stores,
    *,
    classifier=None,
    compliance: ComplianceDecision | None = None,
) -> ConversationOrchestrator:
    """Build orchestrator with fake dependencies."""
    return ConversationOrchestrator(
        state_store=stores["state"],
        conversation_store=stores["conversation"],
        event_log_store=stores["events"],
        trace_store=stores["traces"],
        classification_engine=classifier or FakeClassifier(),
        micro_state_engine=FakeMicroStateEngine(),
        compliance_engine=FakeComplianceEngine(compliance or ComplianceDecision(requires_escalation=False)),
        policy_engine=PolicyEngine(),
        response_generator=FakeResponseGenerator(),
        action_engine=ActionEngine(),
    )


def message(text: str) -> BorrowerMessage:
    """Create borrower message."""
    return BorrowerMessage(
        conversation_id="c1",
        borrower_id="b1",
        text=text,
        received_at=datetime(2026, 4, 24, tzinfo=UTC),
        channel="localhost",
    )


class FakeClassifier:
    """Fake classifier."""

    def classify(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Return settlement label."""
        return ClassificationResult(label="wants_settlement", confidence="high")


class HardshipClassifier:
    """Classifier that returns hardship label."""

    def classify(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Return hardship label."""
        return ClassificationResult(label="hardship", confidence="high")


class FailingClassifier:
    """Classifier that fails for retry tests."""

    def classify(self, message: BorrowerMessage, context: ConversationContext) -> ClassificationResult:
        """Raise runtime failure."""
        raise RuntimeError("classification failed")


class FakeMicroStateEngine(MicroStateEngine):
    """Fake micro-state engine."""

    def __init__(self) -> None:
        """Avoid parent Ollama client construction."""

    def infer(self, message: BorrowerMessage, context: ConversationContext) -> ProbabilisticMicroState:
        """Return settlement-ready micro-state."""
        return ProbabilisticMicroState.from_likelihoods(
            atp={"can_pay_partial": 1.0},
            wtp={"willing": 1.0},
            trust={"high": 1.0},
            cooperation={"cooperative": 1.0},
            urgency={"medium": 1.0},
            phase={"discovery": 1.0},
        )


@dataclass(slots=True)
class FakeComplianceEngine:
    """Fake compliance engine."""

    decision: ComplianceDecision

    def evaluate(self, text: str, context: ConversationContext) -> ComplianceDecision:
        """Return configured compliance decision."""
        return self.decision


class FakeResponseGenerator:
    """Fake response generator."""

    def generate(self, **kwargs) -> ResponsePlan:
        """Return static response."""
        return ResponsePlan(language="english", style_guardrails=[], message_text="agent response")

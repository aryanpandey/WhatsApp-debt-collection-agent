"""Unit tests for Block 2 persistence and audit stores."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from src.domain.models import ClassificationResult, ComplianceDecision, ConversationTurn, ResponsePlan
from src.integrations.ollama_client import DEFAULT_QWEN_LLM_MODEL
from src.local_runtime.orchestrator_runtime import OrchestratorLocalRuntime
from src.memory.sqlite_conversation_store import SQLiteConversationStore
from src.memory.sqlite_event_log_store import SQLiteEventLogStore
from src.memory.sqlite_model_registry import SQLiteModelRegistry
from src.memory.sqlite_state_store import SQLiteStateStore
from src.memory.sqlite_trace_store import SQLiteTraceStore
from src.memory.sqlite_vector_store import SQLiteComplianceVectorStore
from src.state.execution_states import ExecutionState
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState


@pytest.fixture
def micro_state() -> ProbabilisticMicroState:
    """Create a representative probabilistic micro-state."""
    return ProbabilisticMicroState.from_likelihoods(
        atp={"can_pay_partial": 0.7, "unknown": 0.3},
        wtp={"willing": 0.6, "hesitant": 0.4},
        trust={"medium": 0.8, "low": 0.2},
        cooperation={"cooperative": 0.7, "evasive": 0.3},
        urgency={"medium": 1.0},
        phase={"discovery": 1.0},
        updated_at=datetime(2026, 4, 24, tzinfo=UTC),
    )


@pytest.fixture
def conversation_turn() -> ConversationTurn:
    """Create a minimal normalized turn."""
    return ConversationTurn(
        conversation_id="c1",
        timestamp=datetime(2026, 4, 24, tzinfo=UTC),
        inbound_type="borrower_message",
        inbound_payload={"text": "hello"},
        spec_state_before="new",
        spec_state_after="message_received",
        micro_state=None,
        classification=None,
        compliance=None,
        policy=None,
        action=None,
        outbound_message="Thanks for your response.",
    )


def test_sqlite_state_store_persists_across_instances(
    tmp_path, micro_state: ProbabilisticMicroState
) -> None:
    db_path = tmp_path / "conversation_agent.sqlite3"
    writer = SQLiteStateStore(db_path)
    writer.set_spec_state("c1", SpecState.INTENT_ASKED)
    writer.set_execution_state("c1", ExecutionState.POLICY_DECISION_PENDING)
    writer.set_micro_state("c1", micro_state)
    writer.close()

    reader = SQLiteStateStore(db_path)
    assert reader.get_spec_state("c1") == SpecState.INTENT_ASKED
    assert reader.get_execution_state("c1") == ExecutionState.POLICY_DECISION_PENDING
    assert reader.get_micro_state("c1") == micro_state
    reader.close()


def test_sqlite_conversation_store_persists_turn_history(tmp_path, conversation_turn: ConversationTurn) -> None:
    db_path = tmp_path / "conversation_agent.sqlite3"
    writer = SQLiteConversationStore(db_path)
    writer.append_turn(conversation_turn)
    writer.append_turn(
        ConversationTurn(
            conversation_id="c1",
            timestamp=datetime(2026, 4, 24, 0, 1, tzinfo=UTC),
            inbound_type="borrower_message",
            inbound_payload={"text": "I can pay some amount"},
            spec_state_before="message_received",
            spec_state_after="verification",
            micro_state=None,
            classification=None,
            compliance=None,
            policy=None,
            action=None,
            outbound_message="Let me verify your account.",
        )
    )
    writer.close()

    reader = SQLiteConversationStore(db_path)
    assert len(reader.get_full_conversation("c1")) == 2
    recent = reader.get_recent_turns("c1", 1)
    assert len(recent) == 1
    assert recent[0].spec_state_after == "verification"
    with pytest.raises(ValueError):
        reader.get_recent_turns("c1", -1)
    reader.close()


def test_sqlite_event_log_store_persists_audit_events(tmp_path) -> None:
    db_path = tmp_path / "conversation_agent.sqlite3"
    writer = SQLiteEventLogStore(db_path)
    ts = datetime(2026, 4, 24, tzinfo=UTC)
    writer.log_classification("c1", {"label": "unclear"})
    writer.log_transition("c1", "new", "message_received", ts)
    writer.log_action("c1", "escalate", {"reason": "dnc"})
    writer.log_compliance("c1", {"dnc": True})
    writer.close()

    reader = SQLiteEventLogStore(db_path)
    events = reader.list_events("c1")
    assert [event.event_type for event in events] == [
        "classification",
        "transition",
        "action",
        "compliance",
    ]
    assert events[1].payload == {"from_state": "new", "to_state": "message_received"}
    assert reader.list_all_events() == events
    reader.close()


def test_sqlite_trace_store_persists_steps_and_completion(tmp_path) -> None:
    db_path = tmp_path / "conversation_agent.sqlite3"
    started = datetime(2026, 4, 24, tzinfo=UTC)
    completed = datetime(2026, 4, 24, 0, 1, tzinfo=UTC)
    writer = SQLiteTraceStore(db_path)
    trace_id = writer.start_trace("c1", 3, started_at=started)
    writer.add_step(
        trace_id,
        "classification",
        input_payload={"text": "hello"},
        output_payload={"label": "unclear"},
        timestamp=started,
    )
    writer.complete_trace(trace_id, completed_at=completed)
    writer.close()

    reader = SQLiteTraceStore(db_path)
    trace = reader.get_trace(trace_id)
    assert trace.conversation_id == "c1"
    assert trace.turn == 3
    assert trace.completed_at == completed
    assert trace.steps[0].name == "classification"
    assert reader.list_traces("c1") == [trace]
    with pytest.raises(KeyError):
        reader.add_step("missing", "classification")
    reader.close()


def test_sqlite_model_registry_persists_versions_and_updates(tmp_path) -> None:
    db_path = tmp_path / "conversation_agent.sqlite3"
    writer = SQLiteModelRegistry(db_path)
    update = writer.set_version(
        "pipeline_llm",
        DEFAULT_QWEN_LLM_MODEL,
        description="Initial local model.",
        metadata={"provider": "ollama"},
        timestamp=datetime(2026, 4, 24, tzinfo=UTC),
    )
    writer.close()

    reader = SQLiteModelRegistry(db_path)
    assert reader.get_version("pipeline_llm") == DEFAULT_QWEN_LLM_MODEL
    assert reader.list_versions() == {"pipeline_llm": DEFAULT_QWEN_LLM_MODEL}
    assert reader.list_updates() == [update]
    with pytest.raises(ValueError):
        reader.list_updates(limit=-1)
    reader.close()


def test_sqlite_vector_store_persists_examples_and_scores(tmp_path) -> None:
    db_path = tmp_path / "conversation_agent.sqlite3"
    writer = SQLiteComplianceVectorStore(db_path)
    writer.upsert_example("dnc", "please stop contacting me")
    writer.upsert_example("legal", "I will file a legal complaint")
    writer.close()

    reader = SQLiteComplianceVectorStore(db_path)
    assert reader.top_similarity("dnc", "stop contacting me now") > 0.0
    scores = reader.score_all_categories("stop contacting me now")
    assert set(scores) == {"dnc", "legal"}
    assert scores["dnc"] > scores["legal"]
    assert reader.list_examples("dnc") == ["please stop contacting me"]
    with pytest.raises(ValueError):
        reader.upsert_example("", "stop contacting me")
    with pytest.raises(ValueError):
        reader.upsert_example("dnc", " ")
    reader.close()


def test_local_runtime_persists_chat_turn_to_sqlite(tmp_path) -> None:
    db_path = tmp_path / "conversation_agent.sqlite3"
    runtime = OrchestratorLocalRuntime(
        db_path,
        classification_engine=FakeClassificationEngine(),
        micro_state_engine=FakeMicroStateEngine(),
        compliance_engine=FakeComplianceEngine(),
        response_generator=FakeResponseGenerator(),
    )

    result = runtime.process_user_message("c-local", "hello")
    assert result["reply"]

    state_store = SQLiteStateStore(db_path)
    conversation_store = SQLiteConversationStore(db_path)
    event_store = SQLiteEventLogStore(db_path)
    trace_store = SQLiteTraceStore(db_path)
    model_registry = SQLiteModelRegistry(db_path)

    assert state_store.get_spec_state("c-local") == SpecState.VERIFICATION
    turns = conversation_store.get_full_conversation("c-local")
    assert turns[0].inbound_type == "agent_initiated"
    assert turns[0].outbound_message
    assert turns[1].inbound_type == "borrower_message"
    assert turns[1].outbound_message == result["reply"]
    assert [event.event_type for event in event_store.list_events("c-local")] == [
        "transition",
        "classification",
        "compliance",
        "transition",
    ]
    assert trace_store.list_traces("c-local")[0].steps[0].name == "initial_outreach"
    assert trace_store.list_traces("c-local")[1].steps[0].name == "classification"
    assert model_registry.get_version("pipeline_llm") == DEFAULT_QWEN_LLM_MODEL

    reloaded = OrchestratorLocalRuntime(
        db_path,
        classification_engine=FakeClassificationEngine(),
        micro_state_engine=FakeMicroStateEngine(),
        compliance_engine=FakeComplianceEngine(),
        response_generator=FakeResponseGenerator(),
    )
    snapshot = reloaded.snapshot("c-local")
    assert snapshot["messages"][0]["role"] == "agent"
    assert snapshot["messages"][1]["text"] == "hello"
    assert snapshot["execution_flow"][0]["state_after"] == "message_received"
    assert snapshot["execution_flow"][1]["state_after"] == "verification"
    assert snapshot["traces"][0]["steps"][0]["step"] == "initial_outreach"
    assert snapshot["traces"][1]["steps"][0]["step"] == "classification"
    assert snapshot["eval_history"][0]["summary"] == "No violations."

    state_store.close()
    conversation_store.close()
    event_store.close()
    trace_store.close()
    model_registry.close()


class FakeClassificationEngine:
    """Fake model-backed classification engine for runtime tests."""

    def classify(self, message, context):
        """Return deterministic classification result."""
        return ClassificationResult(label="unclear", confidence="low")


class FakeMicroStateEngine:
    """Fake model-backed micro-state engine for runtime tests."""

    def infer(self, message, context):
        """Return deterministic micro-state belief."""
        return ProbabilisticMicroState.from_likelihoods(
            atp={"unknown": 1.0},
            wtp={"unknown": 1.0},
            trust={"medium": 1.0},
            cooperation={"cooperative": 1.0},
            urgency={"medium": 1.0},
            phase={"discovery": 1.0},
        )


class FakeComplianceEngine:
    """Fake compliance engine for runtime tests."""

    def evaluate(self, text, context):
        """Return non-escalating compliance decision."""
        return ComplianceDecision(requires_escalation=False)


class FakeResponseGenerator:
    """Fake response generator for runtime tests."""

    def generate(self, **kwargs):
        """Return deterministic response."""
        return ResponsePlan(language="english", style_guardrails=[], message_text="agent response")

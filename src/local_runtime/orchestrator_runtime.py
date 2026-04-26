"""Localhost runtime backed by the real conversation orchestrator."""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.actions.action_engine import ActionEngine
from src.compliance.compliance_engine import ComplianceEngine
from src.compliance.embedding_layer import EmbeddingComplianceLayer
from src.compliance.llm_judge import ComplianceJudge
from src.compliance.rule_layer import RuleLayer
from src.domain.models import BorrowerMessage, SystemEvent
from src.integrations.ollama_client import (
    DEFAULT_AGENT_LLM_MODEL,
    DEFAULT_JUDGE_LLM_MODEL,
    DEFAULT_QWEN_EMBEDDING_MODEL,
)
from src.local_runtime.demo_profiles import (
    DEFAULT_DEMO_CONVERSATION_ID,
    SQLiteDemoProfileStore,
    generate_random_profile,
)
from src.memory.sqlite_conversation_store import SQLiteConversationStore
from src.memory.sqlite_event_log_store import SQLiteEventLogStore
from src.memory.sqlite_model_registry import SQLiteModelRegistry
from src.memory.sqlite_state_store import SQLiteStateStore
from src.memory.sqlite_trace_store import SQLiteTraceStore
from src.memory.sqlite_vector_store import SQLiteComplianceVectorStore
from src.nlp.classification_engine import ClassificationEngine
from src.nlp.micro_state_engine import MicroStateEngine
from src.nlp.response_generator import ResponseGenerator
from src.orchestrator.conversation_orchestrator import ConversationOrchestrator
from src.policy.policy_engine import PolicyEngine


class OrchestratorLocalRuntime:
    """Local chat runtime that uses the production orchestrator path."""

    def __init__(
        self,
        db_path: str | Path = Path("data/conversation_agent.sqlite3"),
        *,
        classification_engine: ClassificationEngine | None = None,
        micro_state_engine: MicroStateEngine | None = None,
        compliance_engine: ComplianceEngine | None = None,
        policy_engine: PolicyEngine | None = None,
        response_generator: ResponseGenerator | None = None,
    ) -> None:
        """Initialize SQLite stores, model registry, and orchestrator dependencies."""
        self.db_path = Path(db_path)
        self.state_store = SQLiteStateStore(self.db_path)
        self.conversation_store = SQLiteConversationStore(self.db_path)
        self.event_store = SQLiteEventLogStore(self.db_path)
        self.trace_store = SQLiteTraceStore(self.db_path)
        self.model_registry = SQLiteModelRegistry(self.db_path)
        self.vector_store = SQLiteComplianceVectorStore(self.db_path)
        self.profile_store = SQLiteDemoProfileStore(self.db_path)
        self.profile_store.seed_defaults()
        self._bootstrap_model_registry()
        self._bootstrap_compliance_examples()
        compliance = compliance_engine or ComplianceEngine(
            rule_layer=RuleLayer(),
            embedding_layer=EmbeddingComplianceLayer(self.vector_store),
            judge=ComplianceJudge(),
        )
        self.orchestrator = ConversationOrchestrator(
            state_store=self.state_store,
            conversation_store=self.conversation_store,
            event_log_store=self.event_store,
            trace_store=self.trace_store,
            classification_engine=classification_engine or ClassificationEngine(),
            micro_state_engine=micro_state_engine or MicroStateEngine(),
            compliance_engine=compliance,
            policy_engine=policy_engine or PolicyEngine(),
            response_generator=response_generator or ResponseGenerator(),
            action_engine=ActionEngine(),
        )

    def list_conversations(self) -> list[str]:
        """Return known conversation ids."""
        ids = {event.conversation_id for event in self.event_store.list_all_events()}
        ids.update(self.profile_store.list_conversation_ids())
        ids.update(
            turn.conversation_id
            for event_id in list(ids)
            for turn in self.conversation_store.get_full_conversation(event_id)
        )
        ids.add(DEFAULT_DEMO_CONVERSATION_ID)
        return sorted(ids)

    def list_conversation_summaries(self) -> list[dict[str, Any]]:
        """Return summaries for all conversations, ordered by most recent activity."""
        summaries: list[dict[str, Any]] = []
        for cid in self.list_conversations():
            turns = self.conversation_store.get_full_conversation(cid)
            profile = self.profile_store.get(cid)
            spec_state = self.state_store.get_spec_state(cid).value
            execution_state = self.state_store.get_execution_state(cid).value

            last_message_text = ""
            last_message_role = ""
            last_activity = ""
            if turns:
                last_turn = turns[-1]
                last_activity = last_turn.timestamp.isoformat()
                if last_turn.outbound_message:
                    last_message_text = last_turn.outbound_message
                    last_message_role = "agent"
                elif last_turn.inbound_payload.get("text"):
                    last_message_text = last_turn.inbound_payload["text"]
                    last_message_role = "user"

            summaries.append({
                "conversation_id": cid,
                "borrower_name": profile.full_name if profile else "-",
                "spec_state": spec_state,
                "execution_state": execution_state,
                "turn_count": len(turns),
                "last_message": last_message_text[:120],
                "last_message_role": last_message_role,
                "last_activity": last_activity,
            })

        summaries.sort(key=lambda s: s["last_activity"] or "", reverse=True)
        return summaries

    def reset_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Reset durable local state for one conversation."""
        self.state_store.reset(conversation_id)
        self.conversation_store.reset(conversation_id)
        self.event_store.reset(conversation_id)
        self.trace_store.reset(conversation_id)
        self._ensure_agent_first_message(conversation_id)
        return self.snapshot(conversation_id)

    def process_user_message(self, conversation_id: str, message: str) -> dict[str, Any]:
        """Process a local chat message through the real orchestrator."""
        self._ensure_agent_first_message(conversation_id)
        profile = self.profile_store.get(conversation_id)
        turn = self.orchestrator.process_borrower_message(
            BorrowerMessage(
                conversation_id=conversation_id,
                borrower_id=profile.borrower_id if profile else f"borrower-{conversation_id}",
                text=message,
                received_at=datetime.now(UTC),
                channel="localhost",
            )
        )
        return {
            "reply": turn.outbound_message or "",
            "snapshot": self.snapshot(conversation_id),
        }

    def confirm_payment(self, conversation_id: str) -> dict[str, Any]:
        """Fire a PAYMENT_RECEIVED system event for operator-confirmed payment."""
        self._ensure_agent_first_message(conversation_id)
        event = SystemEvent(
            conversation_id=conversation_id,
            event_type="payment_received",
            payload={"source": "operator_ui"},
            occurred_at=datetime.now(UTC),
        )
        self.orchestrator.process_system_event(event)
        return self.snapshot(conversation_id)

    def snapshot(self, conversation_id: str) -> dict[str, Any]:
        """Return UI-compatible state snapshot."""
        self._ensure_agent_first_message(conversation_id)
        turns = self.conversation_store.get_full_conversation(conversation_id)
        profile = self.profile_store.get(conversation_id)
        spec_state = self.state_store.get_spec_state(conversation_id).value
        execution_state = self.state_store.get_execution_state(conversation_id).value
        return {
            "conversation": {
                "conversation_id": conversation_id,
                "borrower_id": profile.borrower_id if profile else f"borrower-{conversation_id}",
                "borrower_name": profile.full_name if profile else "-",
                "spec_state": spec_state,
                "execution_state": execution_state,
                "dpd": profile.dpd if profile else "-",
                "pos": profile.pos if profile else "-",
                "tos": profile.tos if profile else "-",
                "settlement_floor": profile.settlement_floor if profile else "-",
                "quoted_amount": "-",
                "turn_counter": len(turns),
            },
            "messages": _messages_from_turns(turns),
            "execution_flow": _execution_flow_from_turns(turns),
            "traces": [_trace_to_ui(trace) for trace in self.trace_store.list_traces(conversation_id)],
            "eval_history": _eval_history(turns),
            "metrics": _metrics(turns, spec_state),
            "model_versions": self.model_registry.list_versions(),
            "model_updates": [_model_update_to_ui(update) for update in self.model_registry.list_updates(limit=120)],
            "conversations": self.list_conversations(),
        }

    def _bootstrap_model_registry(self) -> None:
        """Register local model versions once."""
        versions = {
            "pipeline_llm": DEFAULT_AGENT_LLM_MODEL,
            "judge_llm": DEFAULT_JUDGE_LLM_MODEL,
            "classification_model": "bilstm-intent-epoch150",
            "micro_state_model": DEFAULT_AGENT_LLM_MODEL,
            "response_model": DEFAULT_AGENT_LLM_MODEL,
            "compliance_embedding": DEFAULT_QWEN_EMBEDDING_MODEL,
            "policy_model": "policy-rules-v0.1.0",
        }
        for component, version in versions.items():
            if self.model_registry.get_version(component) != version:
                self.model_registry.set_version(
                    component,
                    version,
                    description="Initialized for orchestrator-backed localhost runtime.",
                    metadata={"runtime": "localhost"},
                )

    def _bootstrap_compliance_examples(self) -> None:
        """Seed reviewed compliance examples."""
        for category, text in {
            "dnc": "please stop contacting me",
            "legal": "I will file a legal complaint",
            "abuse": "do not harass me",
            "hardship": "I have a medical emergency",
        }.items():
            self.vector_store.upsert_example(category, text)

    def _ensure_agent_first_message(self, conversation_id: str) -> None:
        """Start a local conversation with the agent-authored first message.

        When no profile exists for the conversation_id, a synthetic borrower
        with randomised debt details is created and persisted so the agent
        always has realistic financial context to work with.
        """
        profile = self.profile_store.get(conversation_id)
        if profile is None:
            profile = generate_random_profile(conversation_id)
            self.profile_store.upsert(profile)
        metadata = _profile_metadata(profile)
        self.orchestrator.ensure_agent_first_message(
            conversation_id=conversation_id,
            borrower_id=profile.borrower_id,
            channel="localhost",
            borrower_name=profile.full_name,
            metadata=metadata,
        )


def _messages_from_turns(turns) -> list[dict[str, Any]]:
    """Convert persisted turns into UI chat messages."""
    messages: list[dict[str, Any]] = []
    for index, turn in enumerate(turns, start=1):
        if turn.inbound_type == "borrower_message":
            messages.append(
                {
                    "role": "user",
                    "text": turn.inbound_payload.get("text", ""),
                    "timestamp": turn.timestamp.isoformat(),
                    "turn": index,
                    "state": turn.spec_state_before,
                }
            )
        if turn.outbound_message:
            messages.append(
                {
                    "role": "agent",
                    "text": turn.outbound_message,
                    "timestamp": turn.timestamp.isoformat(),
                    "turn": index,
                    "state": turn.spec_state_after,
                }
            )
    return messages


def _profile_metadata(profile) -> dict[str, Any]:
    """Return profile fields stored on the initial outreach turn."""
    if profile is None:
        return {}
    return {
        "borrower_name": profile.full_name,
        "preferred_language": profile.preferred_language,
        "zone": profile.zone,
        "dpd": profile.dpd,
        "pos": profile.pos,
        "tos": profile.tos,
        "settlement_floor": profile.settlement_floor,
        "registered_mobile_last4": profile.registered_mobile_last4,
        "aadhaar_last4": profile.aadhaar_last4,
        **profile.metadata,
    }


def _execution_flow_from_turns(turns) -> list[dict[str, Any]]:
    """Convert persisted turns into UI execution flow rows."""
    flow = []
    for index, turn in enumerate(turns, start=1):
        flow.append(
            {
                "turn": index,
                "timestamp": turn.timestamp.isoformat(),
                "state_before": turn.spec_state_before,
                "state_after": turn.spec_state_after,
                "classification": asdict(turn.classification) if turn.classification else None,
                "micro_state": asdict(turn.micro_state) if turn.micro_state else None,
                "compliance": asdict(turn.compliance) if turn.compliance else None,
                "policy": asdict(turn.policy) if turn.policy else None,
                "transitions": [
                    {
                        "from_state": turn.spec_state_before,
                        "to_state": turn.spec_state_after,
                        "reason": turn.policy.policy_notes if turn.policy else turn.inbound_type,
                    }
                ],
                "actions": [_action_to_ui(turn.action)] if turn.action else [],
                "response": turn.outbound_message,
            }
        )
    return flow


def _action_to_ui(action) -> dict[str, Any]:
    """Convert action decision to UI shape."""
    return {
        "action": action.action_type,
        "params": action.parameters,
    }


def _trace_to_ui(trace) -> dict[str, Any]:
    """Convert execution trace to UI shape."""
    return {
        "trace_id": trace.trace_id,
        "turn": trace.turn,
        "started_at": trace.started_at.isoformat(),
        "completed_at": trace.completed_at.isoformat() if trace.completed_at else None,
        "steps": [
            {
                "step": step.name,
                "input": step.input_payload,
                "output": step.output_payload,
                "timestamp": step.timestamp.isoformat(),
            }
            for step in trace.steps
        ],
    }


def _metrics(turns, spec_state: str) -> dict[str, Any]:
    """Compute lightweight runtime metrics from persisted turns."""
    escalations = sum(1 for turn in turns if turn.spec_state_after == "escalated")
    payments = sum(1 for turn in turns if turn.spec_state_after == "payment_confirmed")
    compliance_hits = sum(1 for turn in turns if turn.compliance and turn.compliance.requires_escalation)
    return {
        "total_turns": len(turns),
        "current_state": spec_state,
        "escalations": escalations,
        "payment_confirmed": payments > 0,
        "compliance_escalation_turns": compliance_hits,
    }


def _eval_history(turns) -> list[dict[str, Any]]:
    """Create lightweight evaluator rows for the observability tab."""
    rows = []
    for index, turn in enumerate(turns, start=1):
        violations = []
        if turn.compliance and turn.compliance.requires_escalation and turn.spec_state_after != "escalated":
            violations.append(
                {
                    "rule": "compliance_not_escalated",
                    "severity": 1.0,
                    "explanation": "Compliance required escalation but final state was not escalated.",
                }
            )
        rows.append(
            {
                "turn": index,
                "quality_score": 1.0 if not violations else 0.0,
                "risk_score": 0.1 + 0.3 * len(violations),
                "violations": violations,
                "summary": "No violations." if not violations else f"{len(violations)} violation(s) detected.",
            }
        )
    return rows


def _model_update_to_ui(update) -> dict[str, Any]:
    """Convert model update record for UI."""
    return {
        "update_id": update.update_id,
        "component": update.component,
        "version": update.version,
        "timestamp": update.timestamp.isoformat(),
        "description": update.description,
        "metadata": update.metadata,
    }

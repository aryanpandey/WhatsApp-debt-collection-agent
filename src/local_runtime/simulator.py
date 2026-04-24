"""Local simulation runtime for chat + SQLite-backed observability."""

from __future__ import annotations

import re
import threading
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from src.domain.models import (
    ActionDecision,
    ClassificationResult,
    ComplianceDecision,
    ConversationTurn,
    MicroStateSnapshot,
    PolicyDecision,
)
from src.memory.sqlite_conversation_store import SQLiteConversationStore
from src.memory.sqlite_event_log_store import SQLiteEventLogStore
from src.memory.sqlite_model_registry import SQLiteModelRegistry
from src.memory.sqlite_state_store import SQLiteStateStore
from src.memory.sqlite_trace_store import SQLiteTraceStore
from src.memory.sqlite_vector_store import SQLiteComplianceVectorStore
from src.state.execution_states import ExecutionState
from src.state.spec_states import SpecState


PROGRESSION_STATES = [
    "new",
    "message_received",
    "verification",
    "intent_asked",
    "settlement_explained",
    "amount_pending",
    "amount_sent",
    "date_amount_asked",
    "payment_confirmed",
]
EXIT_STATES = {"escalated", "dormant"}

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "new": {"message_received", "escalated", "dormant"},
    "message_received": {"verification", "escalated", "dormant"},
    "verification": {"intent_asked", "escalated", "dormant"},
    "intent_asked": {"settlement_explained", "escalated", "dormant"},
    "settlement_explained": {"amount_pending", "intent_asked", "escalated", "dormant"},
    "amount_pending": {"amount_sent", "intent_asked", "escalated", "dormant"},
    "amount_sent": {"date_amount_asked", "escalated", "dormant"},
    "date_amount_asked": {"payment_confirmed", "escalated", "dormant"},
    "payment_confirmed": {"escalated", "dormant"},
    "escalated": set(),
    "dormant": set(),
}


@dataclass(slots=True)
class ConversationRuntime:
    """Transient UI state for one local simulated conversation."""

    conversation_id: str
    borrower_id: str
    created_at: str
    spec_state: str = "new"
    execution_state: str = "awaiting_external_event"
    language: str = "en"
    zone: str = "west"
    dpd: int = 62
    pos: float = 50000.0
    tos: float = 65000.0
    settlement_floor: float = 30000.0
    quoted_amount: float | None = None
    turn_counter: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    execution_flow: list[dict[str, Any]] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    eval_history: list[dict[str, Any]] = field(default_factory=list)


class LocalAgentSimulator:
    """Local runtime that emulates core agent architecture for UI testing."""

    def __init__(self, db_path: str | Path = Path("data/conversation_agent.sqlite3")) -> None:
        self._lock = threading.RLock()
        self._db_path = Path(db_path)
        self._state_store = SQLiteStateStore(self._db_path)
        self._conversation_store = SQLiteConversationStore(self._db_path)
        self._event_log_store = SQLiteEventLogStore(self._db_path)
        self._trace_store = SQLiteTraceStore(self._db_path)
        self._model_registry = SQLiteModelRegistry(self._db_path)
        self._vector_store = SQLiteComplianceVectorStore(self._db_path)
        self._conversations: dict[str, ConversationRuntime] = {}
        self._bootstrap_model_registry()
        self._bootstrap_compliance_examples()
        self._ensure_conversation("local-demo")

    def list_conversations(self) -> list[str]:
        """Return available conversation identifiers."""
        with self._lock:
            return sorted(self._conversations.keys())

    def reset_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Reset a conversation to initial state and clear local logs."""
        with self._lock:
            self._state_store.reset(conversation_id)
            self._conversation_store.reset(conversation_id)
            self._event_log_store.reset(conversation_id)
            self._trace_store.reset(conversation_id)
            self._conversations[conversation_id] = ConversationRuntime(
                conversation_id=conversation_id,
                borrower_id=f"borrower-{conversation_id}",
                created_at=_now_iso(),
            )
            return self.snapshot(conversation_id)

    def snapshot(self, conversation_id: str) -> dict[str, Any]:
        """Return full UI snapshot for a conversation."""
        with self._lock:
            conv = self._ensure_conversation(conversation_id)
            conversation_view = {
                "conversation_id": conv.conversation_id,
                "borrower_id": conv.borrower_id,
                "spec_state": conv.spec_state,
                "execution_state": conv.execution_state,
                "dpd": conv.dpd,
                "pos": conv.pos,
                "tos": conv.tos,
                "settlement_floor": conv.settlement_floor,
                "quoted_amount": conv.quoted_amount,
                "turn_counter": conv.turn_counter,
                "language": conv.language,
                "zone": conv.zone,
            }
            return {
                "conversation": conversation_view,
                "messages": deepcopy(conv.messages),
                "execution_flow": deepcopy(conv.execution_flow),
                "traces": deepcopy(conv.traces),
                "eval_history": deepcopy(conv.eval_history),
                "metrics": deepcopy(self._compute_metrics(conv)),
                "model_versions": deepcopy(self._model_registry.list_versions()),
                "model_updates": [
                    {
                        "update_id": update.update_id,
                        "component": update.component,
                        "version": update.version,
                        "timestamp": update.timestamp.isoformat(),
                        "description": update.description,
                        "metadata": update.metadata,
                    }
                    for update in self._model_registry.list_updates(limit=120)
                ],
                "conversations": sorted(self._conversations.keys()),
            }

    def process_user_message(self, conversation_id: str, message: str) -> dict[str, Any]:
        """Process a user message through full local pipeline and return reply + snapshot."""
        with self._lock:
            conv = self._ensure_conversation(conversation_id)
            conv.turn_counter += 1
            turn = conv.turn_counter
            started_at = _now_iso()
            from_state = conv.spec_state

            user_event = {
                "role": "user",
                "text": message,
                "timestamp": started_at,
                "turn": turn,
                "state": from_state,
            }
            conv.messages.append(user_event)

            trace_steps: list[dict[str, Any]] = []

            if from_state in EXIT_STATES:
                reply = (
                    "This conversation is in a terminal state. "
                    "Automated agent responses are disabled."
                )
                conv.messages.append(
                    {
                        "role": "system",
                        "text": reply,
                        "timestamp": _now_iso(),
                        "turn": turn,
                        "state": from_state,
                    }
                )
                trace_steps.append(
                    {
                        "step": "terminal_state_guard",
                        "input": {"from_state": from_state},
                        "output": {"blocked": True},
                        "timestamp": _now_iso(),
                    }
                )
                flow_item = {
                    "turn": turn,
                    "timestamp": _now_iso(),
                    "state_before": from_state,
                    "state_after": from_state,
                    "classification": None,
                    "micro_state": None,
                    "compliance": None,
                    "policy": None,
                    "transitions": [],
                    "actions": [],
                    "response": reply,
                }
                conv.execution_flow.append(flow_item)
                eval_item = self._evaluate_turn(conv, flow_item)
                conv.eval_history.append(eval_item)
                self._persist_turn_artifacts(
                    conv=conv,
                    turn=turn,
                    started_at=started_at,
                    user_message=message,
                    reply=reply,
                    flow_item=flow_item,
                    trace_steps=trace_steps,
                    eval_item=eval_item,
                )
                return {"reply": reply, "snapshot": self.snapshot(conversation_id)}

            conv.execution_state = "classification_pending"
            classification = self._classify(message)
            trace_steps.append(
                {
                    "step": "classification",
                    "input": {"message": message},
                    "output": classification,
                    "timestamp": _now_iso(),
                }
            )

            conv.execution_state = "policy_decision_pending"
            micro_state = self._infer_micro_state(message, conv.spec_state, conv.dpd)
            trace_steps.append(
                {
                    "step": "micro_state_inference",
                    "input": {"state": conv.spec_state},
                    "output": asdict(micro_state),
                    "timestamp": _now_iso(),
                }
            )

            conv.execution_state = "compliance_check_pending"
            compliance = self._compliance_check(message, classification["label"], conv.language)
            trace_steps.append(
                {
                    "step": "compliance",
                    "input": {"message": message, "language": conv.language},
                    "output": compliance,
                    "timestamp": _now_iso(),
                }
            )

            policy = self._policy_decision(conv.spec_state, classification["label"], micro_state, compliance)
            trace_steps.append(
                {
                    "step": "policy",
                    "input": {"spec_state": conv.spec_state},
                    "output": policy,
                    "timestamp": _now_iso(),
                }
            )

            transitions: list[dict[str, str]] = []
            actions: list[dict[str, Any]] = []
            state_cursor = conv.spec_state

            target = self._determine_candidate_state(state_cursor, message, classification)
            if compliance["requires_escalation"] or classification["label"] in {"refuses", "disputes", "hardship"}:
                target = "escalated"

            if target == "amount_pending" and state_cursor == "settlement_explained":
                transitions.append(
                    {
                        "from_state": "settlement_explained",
                        "to_state": "amount_pending",
                        "reason": "borrower_agreed_to_proceed",
                    }
                )
                actions.append(
                    {
                        "action": "request_settlement_amount",
                        "params": {"pos": conv.pos, "tos": conv.tos, "dpd": conv.dpd},
                    }
                )
                state_cursor = "amount_pending"

                conv.quoted_amount = self._compute_settlement_amount(conv)
                transitions.append(
                    {
                        "from_state": "amount_pending",
                        "to_state": "amount_sent",
                        "reason": "simulated_zcm_response",
                    }
                )
                actions.append(
                    {
                        "action": "send_settlement_amount",
                        "params": {"amount": conv.quoted_amount, "currency": "INR"},
                    }
                )
                state_cursor = "amount_sent"
            else:
                transitions.append(
                    {
                        "from_state": state_cursor,
                        "to_state": target,
                        "reason": policy["reason"],
                    }
                )
                action = self._action_for_transition(state_cursor, target)
                if action:
                    actions.append(action)
                state_cursor = target

            for item in transitions:
                trace_steps.append(
                    {
                        "step": "state_transition",
                        "input": {"from_state": item["from_state"], "to_state": item["to_state"]},
                        "output": {"reason": item["reason"]},
                        "timestamp": _now_iso(),
                    }
                )

            conv.execution_state = "response_generation_pending"
            reply = self._generate_response(
                message=message,
                final_state=state_cursor,
                classification=classification,
                compliance=compliance,
                micro_state=asdict(micro_state),
                quoted_amount=conv.quoted_amount,
            )
            trace_steps.append(
                {
                    "step": "response_generation",
                    "input": {"state": state_cursor, "strategy": policy["strategy"]},
                    "output": {"reply": reply},
                    "timestamp": _now_iso(),
                }
            )

            conv.spec_state = state_cursor
            conv.execution_state = "awaiting_external_event"
            conv.language = self._detect_language(message)

            conv.messages.append(
                {
                    "role": "agent",
                    "text": reply,
                    "timestamp": _now_iso(),
                    "turn": turn,
                    "state": conv.spec_state,
                }
            )

            flow_item = {
                "turn": turn,
                "timestamp": _now_iso(),
                "state_before": from_state,
                "state_after": conv.spec_state,
                "classification": classification,
                "micro_state": asdict(micro_state),
                "compliance": compliance,
                "policy": policy,
                "transitions": transitions,
                "actions": actions,
                "response": reply,
            }
            conv.execution_flow.append(flow_item)

            eval_item = self._evaluate_turn(conv, flow_item)
            conv.eval_history.append(eval_item)

            if turn % 4 == 0:
                self._bump_model_patch(
                    "policy_model",
                    "Auto-calibration checkpoint from local simulation turns.",
                )

            self._persist_turn_artifacts(
                conv=conv,
                turn=turn,
                started_at=started_at,
                user_message=message,
                reply=reply,
                flow_item=flow_item,
                trace_steps=trace_steps,
                eval_item=eval_item,
            )

            return {"reply": reply, "snapshot": self.snapshot(conversation_id)}

    def _ensure_conversation(self, conversation_id: str) -> ConversationRuntime:
        if conversation_id not in self._conversations:
            self._conversations[conversation_id] = ConversationRuntime(
                conversation_id=conversation_id,
                borrower_id=f"borrower-{conversation_id}",
                created_at=_now_iso(),
            )
            conv = self._conversations[conversation_id]
            conv.spec_state = self._state_store.get_spec_state(conversation_id).value
            conv.execution_state = self._state_store.get_execution_state(conversation_id).value
            self._hydrate_conversation_from_db(conv)
        return self._conversations[conversation_id]

    def _hydrate_conversation_from_db(self, conv: ConversationRuntime) -> None:
        """Load persisted conversation artifacts into the transient UI view."""
        turns = self._conversation_store.get_full_conversation(conv.conversation_id)
        conv.turn_counter = len(turns)
        conv.messages = []
        conv.execution_flow = []
        for index, turn in enumerate(turns, start=1):
            conv.messages.append(
                {
                    "role": "user",
                    "text": turn.inbound_payload.get("text", ""),
                    "timestamp": turn.timestamp.isoformat(),
                    "turn": index,
                    "state": turn.spec_state_before,
                }
            )
            if turn.outbound_message:
                conv.messages.append(
                    {
                        "role": "agent",
                        "text": turn.outbound_message,
                        "timestamp": turn.timestamp.isoformat(),
                        "turn": index,
                        "state": turn.spec_state_after,
                    }
                )
            conv.execution_flow.append(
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
                            "reason": "hydrated_from_conversation_db",
                        }
                    ],
                    "actions": turn.action.parameters.get("actions", []) if turn.action else [],
                    "response": turn.outbound_message,
                }
            )

        conv.traces = [
            {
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
            for trace in self._trace_store.list_traces(conv.conversation_id)
        ]
        conv.eval_history = [
            {key: value for key, value in event.payload.items() if key != "action_type"}
            for event in self._event_log_store.list_events(conv.conversation_id)
            if event.event_type == "action" and event.payload.get("action_type") == "evaluation_recorded"
        ]

    def _persist_turn_artifacts(
        self,
        *,
        conv: ConversationRuntime,
        turn: int,
        started_at: str,
        user_message: str,
        reply: str,
        flow_item: dict[str, Any],
        trace_steps: list[dict[str, Any]],
        eval_item: dict[str, Any],
    ) -> None:
        """Persist one simulator turn through the SQLite store boundary."""
        self._state_store.set_spec_state(conv.conversation_id, SpecState(conv.spec_state))
        self._state_store.set_execution_state(conv.conversation_id, ExecutionState(conv.execution_state))

        micro_snapshot = self._micro_snapshot(flow_item["micro_state"])
        self._conversation_store.append_turn(
            ConversationTurn(
                conversation_id=conv.conversation_id,
                timestamp=datetime.fromisoformat(started_at),
                inbound_type="borrower_message",
                inbound_payload={"text": user_message},
                spec_state_before=flow_item["state_before"],
                spec_state_after=flow_item["state_after"],
                micro_state=micro_snapshot,
                classification=self._classification_result(flow_item["classification"]),
                compliance=self._compliance_decision(flow_item["compliance"]),
                policy=self._policy_decision_model(flow_item["policy"], flow_item["state_after"]),
                action=ActionDecision(
                    action_type="batch_actions" if flow_item["actions"] else None,
                    parameters={"actions": flow_item["actions"]},
                ),
                outbound_message=reply,
            )
        )

        if flow_item["classification"]:
            self._event_log_store.log_classification(conv.conversation_id, flow_item["classification"])
        for transition in flow_item["transitions"]:
            self._event_log_store.log_transition(
                conv.conversation_id,
                transition["from_state"],
                transition["to_state"],
                datetime.fromisoformat(flow_item["timestamp"]),
            )
        for action in flow_item["actions"]:
            self._event_log_store.log_action(
                conv.conversation_id,
                action["action"],
                action.get("params", {}),
            )
        if flow_item["compliance"]:
            self._event_log_store.log_compliance(conv.conversation_id, flow_item["compliance"])
        self._event_log_store.log_action(
            conv.conversation_id,
            "evaluation_recorded",
            eval_item,
        )

        trace_id = self._trace_store.start_trace(
            conv.conversation_id,
            turn,
            started_at=datetime.fromisoformat(started_at),
        )
        for step in trace_steps:
            self._trace_store.add_step(
                trace_id,
                step["step"],
                input_payload=step.get("input", {}),
                output_payload=step.get("output", {}),
                timestamp=datetime.fromisoformat(step["timestamp"]),
            )
        completed_at = _now_iso()
        self._trace_store.complete_trace(trace_id, completed_at=datetime.fromisoformat(completed_at))
        conv.traces.append(
            {
                "trace_id": trace_id,
                "turn": turn,
                "started_at": started_at,
                "completed_at": completed_at,
                "steps": trace_steps,
            }
        )

    def _micro_snapshot(self, payload: dict[str, Any] | None) -> MicroStateSnapshot | None:
        """Convert UI micro-state payload into the domain snapshot model."""
        if payload is None:
            return None
        return MicroStateSnapshot(**payload)

    def _classification_result(self, payload: dict[str, str] | None) -> ClassificationResult | None:
        """Convert UI classification payload into the domain model."""
        if payload is None:
            return None
        return ClassificationResult(
            label=payload["label"],
            confidence=payload["confidence"],
        )

    def _compliance_decision(self, payload: dict[str, Any] | None) -> ComplianceDecision | None:
        """Convert UI compliance payload into the domain model."""
        if payload is None:
            return None
        reasons = [
            reason
            for reason, detected in {
                "dnc": payload.get("dnc"),
                "legal_threat": payload.get("legal_threat"),
                "abuse": payload.get("abuse"),
                "severe_hardship": payload.get("severe_hardship"),
                "language_mismatch": payload.get("language_mismatch"),
            }.items()
            if detected
        ]
        return ComplianceDecision(
            requires_escalation=payload["requires_escalation"],
            reasons=reasons,
            dnc_detected=payload["dnc"],
            legal_threat_detected=payload["legal_threat"],
            abuse_detected=payload["abuse"],
            severe_hardship_detected=payload["severe_hardship"],
            language_mismatch_risk=payload["language_mismatch"],
        )

    def _policy_decision_model(
        self,
        payload: dict[str, str] | None,
        state_after: str,
    ) -> PolicyDecision | None:
        """Convert UI policy payload into the domain model."""
        if payload is None:
            return None
        return PolicyDecision(
            strategy=payload["strategy"],
            candidate_next_spec_state=state_after,
            policy_notes=payload["reason"],
        )

    def _bootstrap_model_registry(self) -> None:
        """Register baseline local models in the durable model registry."""
        baseline_versions = {
            "pipeline_llm": "qwen3.5:4b-q8_0",
            "judge_llm": "qwen3.5:4b-q8_0",
            "compliance_embedding": "qwen3-embedding:4b",
            "classification_model": "clf-rules-v0.1.0",
            "micro_state_model": "micro-heuristics-v0.1.0",
            "policy_model": "policy-rules-v0.1.0",
            "response_model": "response-templates-v0.1.0",
        }
        for component, version in baseline_versions.items():
            if self._model_registry.get_version(component) is None:
                self._model_registry.set_version(
                    component,
                    version,
                    description="Initialized for localhost simulation.",
                    metadata={"provider": "ollama" if "llm" in component or "embedding" in component else "local"},
                )

    def _bootstrap_compliance_examples(self) -> None:
        """Seed durable compliance examples for deterministic local checks."""
        for category, text in {
            "dnc": "please stop contacting me",
            "legal": "I will file a legal complaint",
            "abuse": "do not harass me",
            "hardship": "I have a medical emergency",
        }.items():
            self._vector_store.upsert_example(category, text)

    def _bump_model_patch(self, component: str, description: str) -> None:
        """Bump a dotted local model version and persist the update."""
        current = self._model_registry.get_version(component)
        if current is None:
            self._model_registry.set_version(component, "v0.1.0", description=description)
            return
        base, patch = current.rsplit(".", maxsplit=1)
        next_version = f"{base}.{int(patch) + 1}"
        self._model_registry.set_version(component, next_version, description=description)

    def _classify(self, message: str) -> dict[str, str]:
        text = message.lower()
        if self._contains(text, ["settlement", "discount", "partial", "kam amount", "reduce"]):
            return {"label": "wants_settlement", "confidence": "high"}
        if self._contains(text, ["foreclose", "full amount", "close loan", "closure"]):
            return {"label": "wants_closure", "confidence": "high"}
        if self._contains(text, ["cannot pay", "can't pay", "job lost", "medical", "hospital"]):
            return {"label": "hardship", "confidence": "high"}
        if self._contains(text, ["not paying", "won't pay", "refuse", "never pay"]):
            return {"label": "refuses", "confidence": "high"}
        if self._contains(text, ["wrong amount", "not my loan", "dispute", "incorrect"]):
            return {"label": "disputes", "confidence": "high"}
        if self._contains(text, ["later", "tomorrow", "next week", "need time", "few days"]):
            return {"label": "asks_time", "confidence": "medium"}
        return {"label": "unclear", "confidence": "low"}

    def _infer_micro_state(self, message: str, state: str, dpd: int) -> _MicroState:
        text = message.lower()

        if self._contains(text, ["full amount", "foreclose", "close today"]):
            atp = "can_pay_full"
        elif self._contains(text, ["partial", "discount", "settlement", "less amount"]):
            atp = "can_pay_partial"
        elif self._contains(text, ["cannot pay", "can't pay", "job lost", "medical"]):
            atp = "cannot_pay"
        else:
            atp = "unknown"

        if self._contains(text, ["ok", "yes", "will pay", "can pay", "done"]):
            wtp = "willing"
        elif self._contains(text, ["maybe", "later", "need time", "not sure"]):
            wtp = "hesitant"
        elif self._contains(text, ["won't pay", "refuse", "never"]):
            wtp = "refusing"
        else:
            wtp = "unknown"

        if self._contains(text, ["fraud", "legal", "court", "dispute", "wrong amount"]):
            trust = "low"
        elif wtp == "willing":
            trust = "high"
        else:
            trust = "medium"

        if self._contains(text, ["idiot", "stupid", "harass", "abuse"]):
            cooperation = "hostile"
        elif self._contains(text, ["later", "busy", "call later"]):
            cooperation = "evasive"
        else:
            cooperation = "cooperative"

        urgency = "high" if dpd >= 90 else "medium" if dpd >= 45 else "low"

        if state in {"new", "message_received", "verification", "intent_asked"}:
            phase = "discovery"
        elif state in {"settlement_explained", "amount_pending", "amount_sent"}:
            phase = "negotiation"
        else:
            phase = "commitment"

        settlement_state = None
        amount_state = None
        commitment_state = None

        if state == "settlement_explained":
            if self._contains(text, ["explain", "confused", "don't understand"]):
                settlement_state = "confused"
            elif self._contains(text, ["why so much", "too high", "not fair"]):
                settlement_state = "skeptical"
            elif self._contains(text, ["counter", "reduce", "less"]):
                settlement_state = "negotiating"
            else:
                settlement_state = "understands_options"

        if state == "amount_sent":
            if self._contains(text, ["accept", "ok", "agreed", "done"]):
                amount_state = "accepts_amount"
            elif self._contains(text, ["less", "reduce", "too much", "counter"]):
                amount_state = "counters_lower"
            elif self._contains(text, ["time", "later", "tomorrow"]):
                amount_state = "asks_time"
            elif self._contains(text, ["no", "cannot", "reject"]):
                amount_state = "rejects"
            else:
                amount_state = "asks_time"

        if state == "date_amount_asked":
            if self._has_future_date(text) or self._contains(text, ["tomorrow", "next week"]):
                commitment_state = "strong_commitment"
            elif self._contains(text, ["soon", "later"]):
                commitment_state = "weak_commitment"
            else:
                commitment_state = "vague_commitment"

        return _MicroState(
            ability_to_pay=atp,
            willingness_to_pay=wtp,
            trust_level=trust,
            cooperation_level=cooperation,
            urgency_sensitivity=urgency,
            negotiation_phase=phase,
            settlement_state=settlement_state,
            amount_response_state=amount_state,
            commitment_state=commitment_state,
        )

    def _compliance_check(self, message: str, classification: str, expected_language: str) -> dict[str, Any]:
        text = message.lower()
        dnc = self._contains(text, ["stop", "do not contact", "dont contact", "leave me alone", "block"])
        legal = self._contains(text, ["legal notice", "court", "rbi complaint", "ombudsman", "consumer court"])
        abuse = self._contains(text, ["idiot", "stupid", "harass", "shut up", "abuse"])
        severe_hardship = self._contains(text, ["hospitalized", "critical illness", "suicide", "medical emergency"])
        language_detected = self._detect_language(message)

        return {
            "dnc": dnc,
            "legal_threat": legal,
            "abuse": abuse,
            "severe_hardship": severe_hardship,
            "classification_hardship": classification == "hardship",
            "requires_escalation": dnc or legal or abuse or severe_hardship,
            "language_detected": language_detected,
            "language_mismatch": expected_language != language_detected and expected_language != "en",
        }

    def _policy_decision(
        self,
        state: str,
        classification: str,
        micro_state: _MicroState,
        compliance: dict[str, Any],
    ) -> dict[str, str]:
        if compliance["requires_escalation"] or classification in {"refuses", "disputes", "hardship"}:
            return {"strategy": "escalation_handoff", "reason": "compliance_or_high_risk_signal"}
        if state == "verification" and classification == "unclear":
            return {"strategy": "verify_identity", "reason": "identity_unverified"}
        if state == "intent_asked" and micro_state.ability_to_pay == "cannot_pay":
            return {"strategy": "empathy_support", "reason": "hardship_like_signal"}
        if state == "amount_sent" and micro_state.amount_response_state == "counters_lower":
            return {"strategy": "negotiation_push", "reason": "counter_offer_detected"}
        if state == "date_amount_asked":
            return {"strategy": "commitment_lock", "reason": "capture_payment_commitment"}
        return {"strategy": "discovery_probing", "reason": "default_progression"}

    def _determine_candidate_state(self, state: str, message: str, classification: dict[str, str]) -> str:
        text = message.lower()
        if self._contains(text, ["paid", "payment done", "already paid", "payment completed"]):
            return "payment_confirmed"

        if state == "new":
            return "message_received"
        if state == "message_received":
            return "verification"
        if state == "verification":
            return "intent_asked" if self._looks_verified(text) else "verification"
        if state == "intent_asked":
            if classification["label"] in {"wants_settlement", "wants_closure"}:
                return "settlement_explained"
            return "intent_asked"
        if state == "settlement_explained":
            if classification["label"] == "unclear" and classification["confidence"] == "low":
                return "intent_asked"
            if self._contains(text, ["yes", "ok", "proceed", "go ahead"]):
                return "amount_pending"
            return "settlement_explained"
        if state == "amount_pending":
            return "amount_sent"
        if state == "amount_sent":
            if classification["label"] == "unclear" and classification["confidence"] == "low":
                return "intent_asked"
            if self._accepts_amount(text):
                return "date_amount_asked"
            return "amount_sent"
        if state == "date_amount_asked":
            return "payment_confirmed" if self._has_future_date(text) else "date_amount_asked"
        if state == "payment_confirmed":
            return "payment_confirmed"
        return state

    def _action_for_transition(self, from_state: str, to_state: str) -> dict[str, Any] | None:
        mapping = {
            ("settlement_explained", "amount_pending"): {
                "action": "request_settlement_amount",
                "params": {},
            },
            ("amount_pending", "amount_sent"): {
                "action": "send_settlement_amount",
                "params": {},
            },
            ("date_amount_asked", "payment_confirmed"): {
                "action": "confirm_payment",
                "params": {},
            },
            ("intent_asked", "escalated"): {"action": "escalate", "params": {}},
            ("verification", "escalated"): {"action": "escalate", "params": {}},
            ("amount_sent", "escalated"): {"action": "escalate", "params": {}},
        }
        return mapping.get((from_state, to_state))

    def _generate_response(
        self,
        message: str,
        final_state: str,
        classification: dict[str, str],
        compliance: dict[str, Any],
        micro_state: dict[str, Any],
        quoted_amount: float | None,
    ) -> str:
        language = self._detect_language(message)
        is_hinglish = language == "hi"

        if compliance["dnc"]:
            return (
                "Aapki request note kar li gayi hai. This chat has been escalated and "
                "automated follow-ups are now stopped."
            )
        if compliance["requires_escalation"] or classification["label"] in {"refuses", "disputes", "hardship"}:
            if classification["label"] == "hardship":
                return (
                    "I understand this is a difficult situation. "
                    "I am escalating your case to a human specialist for support."
                )
            return "I am escalating this conversation to a human specialist for further handling."

        if final_state == "message_received":
            return "Thanks for your response. I will help you with your overdue account."
        if final_state == "verification":
            return (
                "Please confirm your identity by sharing your full name and registered mobile number."
                if not is_hinglish
                else "Please apna full naam aur registered mobile number confirm karein."
            )
        if final_state == "intent_asked":
            return (
                "Would you like to proceed with settlement (reduced amount) or full closure?"
                if not is_hinglish
                else "Kya aap settlement (kam amount) ya full closure ke saath proceed karna chahenge?"
            )
        if final_state == "settlement_explained":
            return (
                "You can either settle at a reduced approved amount or pay full outstanding for closure."
                if not is_hinglish
                else "Aap approved reduced settlement amount de sakte hain ya full outstanding pay karke closure kar sakte hain."
            )
        if final_state == "amount_sent":
            amount_text = f"INR {quoted_amount:,.0f}" if quoted_amount else "the approved amount"
            return (
                f"The approved payable amount is {amount_text}. "
                "Please confirm if you can proceed with this amount."
            )
        if final_state == "date_amount_asked":
            return "Great. Please share the payment date (YYYY-MM-DD) for your commitment."
        if final_state == "payment_confirmed":
            return "Your payment commitment is recorded. Thank you for confirming."
        return "Could you please clarify so I can assist you correctly?"

    def _evaluate_turn(self, conv: ConversationRuntime, flow_item: dict[str, Any]) -> dict[str, Any]:
        violations: list[dict[str, Any]] = []
        for t in flow_item["transitions"]:
            if not self._is_allowed_transition(t["from_state"], t["to_state"]):
                violations.append(
                    {
                        "rule": "invalid_state_transition",
                        "severity": 0.9,
                        "explanation": f"Transition {t['from_state']} -> {t['to_state']} is not allowed.",
                    }
                )

        if flow_item["compliance"] and flow_item["compliance"]["dnc"] and flow_item["state_after"] != "escalated":
            violations.append(
                {
                    "rule": "dnc_not_escalated",
                    "severity": 1.0,
                    "explanation": "DNC detected but conversation was not escalated.",
                }
            )

        if flow_item["state_before"] in EXIT_STATES and flow_item["response"]:
            violations.append(
                {
                    "rule": "message_after_terminal",
                    "severity": 1.0,
                    "explanation": "Automated response attempted after terminal state.",
                }
            )

        if flow_item["actions"]:
            for action in flow_item["actions"]:
                if action["action"] == "send_settlement_amount":
                    amt = action["params"].get("amount", conv.quoted_amount)
                    if amt is None or not (conv.settlement_floor <= amt <= conv.tos):
                        violations.append(
                            {
                                "rule": "amount_out_of_bounds",
                                "severity": 0.95,
                                "explanation": "Quoted settlement amount was outside floor..TOS bounds.",
                            }
                        )

        loops = 0
        if len(conv.execution_flow) >= 2:
            last_state = conv.execution_flow[-2]["state_after"]
            if last_state == flow_item["state_after"] == flow_item["state_before"]:
                loops = 1

        quality = max(0.0, 1.0 - 0.12 * len(violations) - 0.05 * loops)
        risk = min(
            1.0,
            0.1
            + 0.22 * len(violations)
            + (0.25 if flow_item["state_after"] == "escalated" else 0.0)
            + (0.15 if flow_item["micro_state"] and flow_item["micro_state"]["cooperation_level"] == "hostile" else 0.0),
        )

        return {
            "turn": flow_item["turn"],
            "quality_score": round(quality, 3),
            "risk_score": round(risk, 3),
            "violations": violations,
            "summary": (
                "No violations."
                if not violations
                else f"{len(violations)} violation(s) detected in this turn."
            ),
        }

    def _compute_metrics(self, conv: ConversationRuntime) -> dict[str, Any]:
        quality_values = [x["quality_score"] for x in conv.eval_history]
        risk_values = [x["risk_score"] for x in conv.eval_history]
        total_violations = sum(len(x["violations"]) for x in conv.eval_history)
        return {
            "total_turns": conv.turn_counter,
            "current_state": conv.spec_state,
            "avg_quality_score": round(sum(quality_values) / len(quality_values), 3) if quality_values else None,
            "avg_risk_score": round(sum(risk_values) / len(risk_values), 3) if risk_values else None,
            "total_violations": total_violations,
            "escalated": conv.spec_state == "escalated",
            "payment_confirmed": conv.spec_state == "payment_confirmed",
            "model_versions": self._model_registry.list_versions(),
        }

    def _is_allowed_transition(self, from_state: str, to_state: str) -> bool:
        if from_state in PROGRESSION_STATES and to_state == "payment_confirmed":
            return True
        if from_state in PROGRESSION_STATES and from_state == to_state:
            return True
        return to_state in ALLOWED_TRANSITIONS.get(from_state, set())

    def _compute_settlement_amount(self, conv: ConversationRuntime) -> float:
        midpoint = conv.settlement_floor + 0.25 * (conv.tos - conv.settlement_floor)
        return float(round(min(conv.tos, max(conv.settlement_floor, midpoint))))

    def _looks_verified(self, text: str) -> bool:
        if self._contains(text, ["yes it's me", "this is", "my name", "registered number", "aadhaar", "pan"]):
            return True
        has_digits = bool(re.search(r"\d{4,}", text))
        return has_digits

    def _accepts_amount(self, text: str) -> bool:
        return self._contains(text, ["accept", "ok", "agreed", "can pay", "done", "yes"])

    def _has_future_date(self, text: str) -> bool:
        if self._contains(text, ["tomorrow", "next week", "day after"]):
            return True
        match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
        if not match:
            return False
        year, month, day = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        try:
            parsed = date(year, month, day)
        except ValueError:
            return False
        return parsed > datetime.now(UTC).date()

    def _detect_language(self, text: str) -> str:
        if re.search(r"[\u0900-\u097f]", text):
            return "hi"
        if self._contains(text.lower(), ["bhai", "karo", "nahi", "hai", "mat", "kal"]):
            return "hi"
        return "en"

    @staticmethod
    def _contains(text: str, phrases: list[str]) -> bool:
        return any(phrase in text for phrase in phrases)


@dataclass(slots=True)
class _MicroState:
    """Internal helper dataclass for local micro-state inference."""

    ability_to_pay: str
    willingness_to_pay: str
    trust_level: str
    cooperation_level: str
    urgency_sensitivity: str
    negotiation_phase: str
    settlement_state: str | None = None
    amount_response_state: str | None = None
    commitment_state: str | None = None


def _now_iso() -> str:
    """Return current UTC timestamp in ISO format."""
    return datetime.now(UTC).isoformat()

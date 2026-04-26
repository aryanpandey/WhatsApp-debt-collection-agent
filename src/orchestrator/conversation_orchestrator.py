"""Top-level turn orchestrator for the debt collection agent."""

from __future__ import annotations

import re
from dataclasses import asdict
from datetime import UTC, datetime

from src.actions.action_engine import ActionEngine
from src.actions.action_models import ActionRequest
from src.compliance.compliance_engine import ComplianceEngine
from src.domain.models import (
    ActionDecision,
    BorrowerMessage,
    ConversationContext,
    ConversationTurn,
    MicroStateSnapshot,
    PolicyDecision,
    SystemEvent,
)
from src.memory.conversation_store import ConversationStore
from src.memory.event_log_store import EventLogStore
from src.memory.state_store import StateStore
from src.nlp.classification_engine import ClassificationEngine
from src.nlp.micro_state_engine import MicroStateEngine
from src.nlp.response_generator import ResponseGenerator
from src.policy.policy_engine import PolicyEngine
from src.state.execution_states import ExecutionState
from src.state.micro_states import ProbabilisticMicroState
from src.state.spec_states import SpecState, SystemEventType
from src.state.transition_rules import TransitionResolver


class ConversationOrchestrator:
    """Coordinates full turn lifecycle across state, policy, compliance, and execution."""

    RESPONSE_HISTORY_TURNS = 6

    INITIAL_OUTBOUND_TEMPLATE = (
        "Hi {borrower_name}, this is Priya, an automated assistant from "
        "Riverline Financial Services. I'm reaching out regarding a pending "
        "balance on your account. I'd like to help you understand your options "
        "and find a way forward. Could we take a moment to discuss this?"
    )

    VERIFICATION_RETRY_TEMPLATE = (
        "The digits you entered do not match our records. "
        "Please re-enter the last four digits of your Aadhaar number."
    )

    ESCALATED_CANNED_RESPONSE = (
        "A human specialist is handling your case. "
        "They will reach out to you shortly. Thank you for your patience."
    )

    DORMANT_CANNED_RESPONSE = (
        "This conversation is no longer active. "
        "Please contact us again if you need further assistance."
    )

    def __init__(
        self,
        *,
        state_store: StateStore,
        conversation_store: ConversationStore,
        event_log_store: EventLogStore,
        trace_store,
        classification_engine: ClassificationEngine,
        micro_state_engine: MicroStateEngine,
        compliance_engine: ComplianceEngine,
        policy_engine: PolicyEngine,
        response_generator: ResponseGenerator,
        action_engine: ActionEngine | None = None,
        transition_resolver: TransitionResolver | None = None,
    ) -> None:
        """Bind orchestration dependencies."""
        self.state_store = state_store
        self.conversation_store = conversation_store
        self.event_log_store = event_log_store
        self.trace_store = trace_store
        self.classification_engine = classification_engine
        self.micro_state_engine = micro_state_engine
        self.compliance_engine = compliance_engine
        self.policy_engine = policy_engine
        self.response_generator = response_generator
        self.action_engine = action_engine or ActionEngine()
        self.transition_resolver = transition_resolver or TransitionResolver()

    def ensure_agent_first_message(
        self,
        *,
        conversation_id: str,
        borrower_id: str,
        channel: str = "whatsapp",
        borrower_name: str | None = None,
        metadata: dict | None = None,
        started_at: datetime | None = None,
    ) -> ConversationTurn:
        """Create the initial agent-authored outreach turn when a conversation is new."""
        existing_turns = self.conversation_store.get_full_conversation(conversation_id)
        if existing_turns:
            return existing_turns[0]

        timestamp = started_at or datetime.now(UTC)
        current_state = self.state_store.get_spec_state(conversation_id)
        turn_index = 1
        trace_id = self.trace_store.start_trace(conversation_id, turn_index, started_at=timestamp)
        outbound_message = self.initial_outbound_message(borrower_name)
        inbound_payload = {"channel": channel, "borrower_id": borrower_id, **(metadata or {})}
        policy = PolicyDecision(
            strategy="initial_outreach",
            candidate_next_spec_state=current_state.value,
            policy_notes="agent_initiated_first_message",
        )
        self._trace(
            trace_id,
            "initial_outreach",
            {"channel": channel, "borrower_id": borrower_id},
            {"message": outbound_message},
        )
        self.state_store.set_spec_state(conversation_id, current_state)
        self.state_store.set_execution_state(conversation_id, ExecutionState.AWAITING_EXTERNAL_EVENT)
        turn = ConversationTurn(
            conversation_id=conversation_id,
            timestamp=timestamp,
            inbound_type="agent_initiated",
            inbound_payload=inbound_payload,
            spec_state_before=current_state.value,
            spec_state_after=current_state.value,
            micro_state=None,
            classification=None,
            compliance=None,
            policy=policy,
            action=None,
            outbound_message=outbound_message,
        )
        self.conversation_store.append_turn(turn)
        self.trace_store.complete_trace(trace_id, completed_at=datetime.now(UTC))
        return turn

    @classmethod
    def initial_outbound_message(cls, borrower_name: str | None = None) -> str:
        """Return the introductory outreach message for a new conversation."""
        display_name = borrower_name or "there"
        return cls.INITIAL_OUTBOUND_TEMPLATE.format(borrower_name=display_name)

    def process_borrower_message(self, message: BorrowerMessage) -> ConversationTurn:
        """Run end-to-end processing for a borrower message turn."""
        started_at = message.received_at
        turn_index = len(self.conversation_store.get_full_conversation(message.conversation_id)) + 1
        trace_id = self.trace_store.start_trace(message.conversation_id, turn_index, started_at=started_at)
        from_state = self.state_store.get_spec_state(message.conversation_id)

        if from_state in {SpecState.ESCALATED, SpecState.DORMANT}:
            return self._handle_terminal_state_message(message, from_state, trace_id, started_at)

        previous_micro_state = self.state_store.get_micro_state(message.conversation_id)

        if from_state == SpecState.VERIFICATION:
            verified = self._check_aadhaar(message)
            if not verified:
                return self._handle_verification_failure(
                    message, from_state, trace_id, started_at,
                )

        try:
            context = self._context(message.conversation_id, message.borrower_id, from_state, previous_micro_state)

            if from_state == SpecState.VERIFICATION:
                context.metadata["identity_verified"] = True

            context.metadata["full_payment_requested"] = _has_requested_full_payment(
                self.conversation_store.get_recent_turns(message.conversation_id, 6),
            )

            self.state_store.set_execution_state(message.conversation_id, ExecutionState.CLASSIFICATION_PENDING)
            classification = self.classification_engine.classify(message, context)
            self.event_log_store.log_classification(message.conversation_id, asdict(classification))
            self._trace(trace_id, "classification", {"text": message.text}, asdict(classification))

            self.state_store.set_execution_state(message.conversation_id, ExecutionState.POLICY_DECISION_PENDING)
            context.metadata["previous_micro_state"] = previous_micro_state
            micro_state = self.micro_state_engine.infer(message, context)
            self.state_store.set_micro_state(message.conversation_id, micro_state)
            self._trace(
                trace_id,
                "micro_state_inference",
                {"previous_present": previous_micro_state is not None},
                micro_state.as_probability_dict(),
            )

            self.state_store.set_execution_state(message.conversation_id, ExecutionState.COMPLIANCE_CHECK_PENDING)
            compliance = self.compliance_engine.evaluate(message.text, context)
            self.event_log_store.log_compliance(message.conversation_id, asdict(compliance))
            self._trace(trace_id, "compliance", {"text": message.text}, asdict(compliance))

            self.state_store.set_execution_state(message.conversation_id, ExecutionState.POLICY_DECISION_PENDING)
            policy = self.policy_engine.decide(context, from_state, classification, micro_state)
            policy = self.policy_engine.apply_compliance_override(policy, compliance.requires_escalation)
            self._trace(trace_id, "policy", {"state": from_state.value}, asdict(policy))

            to_state = SpecState(policy.candidate_next_spec_state)
            action_request = self.action_engine.decide_action(
                message.conversation_id,
                from_state,
                to_state,
                reason=policy.policy_notes,
            )
            action = _action_decision(action_request)
            if action_request is not None:
                self.event_log_store.log_action(
                    message.conversation_id,
                    action_request.action_type.value,
                    action_request.parameters,
                )
            self._trace(
                trace_id,
                "action_decision",
                {"from_state": from_state.value, "to_state": to_state.value},
                asdict(action) if action else {},
            )

            self.state_store.set_execution_state(message.conversation_id, ExecutionState.RESPONSE_GENERATION_PENDING)
            context.metadata["recent_conversation"] = _render_recent_conversation(
                self.conversation_store.get_recent_turns(
                    message.conversation_id,
                    self.RESPONSE_HISTORY_TURNS,
                ),
                current_borrower_text=message.text,
            )
            response = self.response_generator.generate(
                context=context,
                spec_state=to_state,
                micro_state=micro_state,
                strategy=policy.strategy,
            )
            self._trace(trace_id, "response_generation", {"strategy": policy.strategy}, asdict(response))

            self.state_store.set_spec_state(message.conversation_id, to_state)
            self.state_store.set_execution_state(message.conversation_id, ExecutionState.AWAITING_EXTERNAL_EVENT)
            self.event_log_store.log_transition(
                message.conversation_id,
                from_state.value,
                to_state.value,
                started_at,
            )

            turn = ConversationTurn(
                conversation_id=message.conversation_id,
                timestamp=started_at,
                inbound_type="borrower_message",
                inbound_payload={"text": message.text, "channel": message.channel},
                spec_state_before=from_state.value,
                spec_state_after=to_state.value,
                micro_state=_micro_snapshot(micro_state),
                classification=classification,
                compliance=compliance,
                policy=policy,
                action=action,
                outbound_message=response.message_text,
            )
            self.conversation_store.append_turn(turn)
            self.trace_store.complete_trace(trace_id, completed_at=datetime.now(UTC))
            return turn
        except Exception:
            self.state_store.set_execution_state(message.conversation_id, ExecutionState.RETRY_STATE)
            self._trace(trace_id, "orchestrator_error", {}, {"retry_state": True})
            self.trace_store.complete_trace(trace_id, completed_at=datetime.now(UTC))
            raise

    def process_system_event(self, event: SystemEvent) -> ConversationTurn:
        """Run end-to-end processing for a system event turn."""
        from_state = self.state_store.get_spec_state(event.conversation_id)
        try:
            event_type = SystemEventType(event.event_type)
        except ValueError:
            event_type = SystemEventType.TIMEOUT
        to_state = self.transition_resolver.from_system_event(from_state, event_type)
        self.state_store.set_spec_state(event.conversation_id, to_state)
        self.state_store.set_execution_state(event.conversation_id, ExecutionState.AWAITING_EXTERNAL_EVENT)
        self.event_log_store.log_transition(event.conversation_id, from_state.value, to_state.value, event.occurred_at)
        action_request = self.action_engine.decide_action(
            event.conversation_id,
            from_state,
            to_state,
            reason=event.event_type,
        )
        action = _action_decision(action_request)
        if action_request is not None:
            self.event_log_store.log_action(event.conversation_id, action_request.action_type.value, event.payload)
        turn = ConversationTurn(
            conversation_id=event.conversation_id,
            timestamp=event.occurred_at,
            inbound_type="system_event",
            inbound_payload={"event_type": event.event_type, **event.payload},
            spec_state_before=from_state.value,
            spec_state_after=to_state.value,
            micro_state=None,
            classification=None,
            compliance=None,
            policy=None,
            action=action,
            outbound_message=None,
        )
        self.conversation_store.append_turn(turn)
        return turn

    def recover_from_retry_state(self, conversation_id: str) -> ConversationTurn | None:
        """Retry a conversation that previously failed mid-pipeline."""
        if self.state_store.get_execution_state(conversation_id) != ExecutionState.RETRY_STATE:
            return None
        self.state_store.set_execution_state(conversation_id, ExecutionState.AWAITING_EXTERNAL_EVENT)
        return None

    def _context(
        self,
        conversation_id: str,
        borrower_id: str,
        spec_state: SpecState,
        previous_micro_state: ProbabilisticMicroState | None,
    ) -> ConversationContext:
        """Build turn context from persisted state and recent history."""
        recent_turns = self.conversation_store.get_recent_turns(conversation_id, 3)
        metadata: dict = {}

        all_turns = self.conversation_store.get_full_conversation(conversation_id)
        if all_turns:
            metadata.update(all_turns[0].inbound_payload)

        if recent_turns:
            metadata.update(recent_turns[-1].inbound_payload)

        if previous_micro_state is not None:
            metadata["previous_micro_state"] = previous_micro_state
        metadata["conversation_window"] = _build_conversation_window(recent_turns)
        return ConversationContext(
            conversation_id=conversation_id,
            borrower_id=borrower_id,
            spec_state=spec_state.value,
            execution_state=self.state_store.get_execution_state(conversation_id).value,
            micro_state=None,
            pos=metadata.get("pos"),
            tos=metadata.get("tos"),
            settlement_floor=metadata.get("settlement_floor"),
            metadata=metadata,
        )

    def _check_aadhaar(self, message: BorrowerMessage) -> bool:
        """Compare Aadhaar digits in the message against stored profile data."""
        stored = self._get_profile_field(message.conversation_id, "aadhaar_last4")
        if not stored:
            return True
        digits = _extract_4_digits(message.text)
        return digits == stored

    def _get_profile_field(self, conversation_id: str, field: str) -> str | None:
        """Read a profile field from the initial outreach turn's metadata."""
        turns = self.conversation_store.get_full_conversation(conversation_id)
        if turns:
            return turns[0].inbound_payload.get(field)
        return None

    def _handle_terminal_state_message(
        self,
        message: BorrowerMessage,
        from_state: SpecState,
        trace_id: str,
        started_at: datetime,
    ) -> ConversationTurn:
        """Return a canned response for terminal states without invoking the LLM."""
        canned = (
            self.ESCALATED_CANNED_RESPONSE
            if from_state == SpecState.ESCALATED
            else self.DORMANT_CANNED_RESPONSE
        )
        self._trace(
            trace_id,
            "terminal_state_response",
            {"text": message.text, "state": from_state.value},
            {"canned": True},
        )
        policy = PolicyDecision(
            strategy="terminal_canned",
            candidate_next_spec_state=from_state.value,
            policy_notes=f"conversation_already_{from_state.value}",
        )
        turn = ConversationTurn(
            conversation_id=message.conversation_id,
            timestamp=started_at,
            inbound_type="borrower_message",
            inbound_payload={"text": message.text, "channel": message.channel},
            spec_state_before=from_state.value,
            spec_state_after=from_state.value,
            micro_state=None,
            classification=None,
            compliance=None,
            policy=policy,
            action=None,
            outbound_message=canned,
        )
        self.conversation_store.append_turn(turn)
        self.trace_store.complete_trace(trace_id, completed_at=datetime.now(UTC))
        return turn

    def _handle_verification_failure(
        self,
        message: BorrowerMessage,
        from_state: SpecState,
        trace_id: str,
        started_at: datetime,
    ) -> ConversationTurn:
        """Create a deterministic retry turn when Aadhaar digits do not match."""
        to_state = SpecState.VERIFICATION
        self._trace(
            trace_id,
            "aadhaar_verification",
            {"text": message.text},
            {"verified": False},
        )
        policy = PolicyDecision(
            strategy="verify_identity",
            candidate_next_spec_state=to_state.value,
            policy_notes="aadhaar_mismatch_retry",
        )
        self.state_store.set_spec_state(message.conversation_id, to_state)
        self.state_store.set_execution_state(
            message.conversation_id, ExecutionState.AWAITING_EXTERNAL_EVENT,
        )
        self.event_log_store.log_transition(
            message.conversation_id, from_state.value, to_state.value, started_at,
        )
        turn = ConversationTurn(
            conversation_id=message.conversation_id,
            timestamp=started_at,
            inbound_type="borrower_message",
            inbound_payload={"text": message.text, "channel": message.channel},
            spec_state_before=from_state.value,
            spec_state_after=to_state.value,
            micro_state=None,
            classification=None,
            compliance=None,
            policy=policy,
            action=None,
            outbound_message=self.VERIFICATION_RETRY_TEMPLATE,
        )
        self.conversation_store.append_turn(turn)
        self.trace_store.complete_trace(trace_id, completed_at=datetime.now(UTC))
        return turn

    def _trace(
        self,
        trace_id: str,
        name: str,
        input_payload: dict,
        output_payload: dict,
    ) -> None:
        """Append a trace step."""
        self.trace_store.add_step(
            trace_id,
            name,
            input_payload=input_payload,
            output_payload=output_payload,
            timestamp=datetime.now(UTC),
        )


def _extract_4_digits(text: str) -> str | None:
    """Extract a standalone 4-digit sequence from free-form text."""
    match = re.search(r"\b(\d{4})\b", text)
    return match.group(1) if match else None


def _micro_snapshot(micro_state: ProbabilisticMicroState) -> MicroStateSnapshot:
    """Convert probabilistic micro-state into turn snapshot."""
    projected = micro_state.projected_labels()
    labels = {dimension: label.label for dimension, label in projected.items()}
    return MicroStateSnapshot(
        belief_state=micro_state.as_probability_dict(),
        projected_labels=labels,
        ability_to_pay=labels.get("atp", "unknown"),
        willingness_to_pay=labels.get("wtp", "unknown"),
        trust_level=labels.get("trust", "unknown"),
        cooperation_level=labels.get("cooperation", "unknown"),
        urgency_sensitivity=labels.get("urgency", "unknown"),
        negotiation_phase=labels.get("phase", "unknown"),
    )


def _action_decision(action_request: ActionRequest | None) -> ActionDecision | None:
    """Convert action request into turn decision payload."""
    if action_request is None:
        return None
    return ActionDecision(
        action_type=action_request.action_type.value,
        parameters=dict(action_request.parameters),
    )


def _build_conversation_window(
    turns: list[ConversationTurn],
) -> list[dict[str, str]]:
    """Extract interleaved agent/borrower messages from recent turns.

    Returns a list of ``{"role": "agent"|"borrower", "text": ...}`` dicts
    ordered chronologically, suitable for the BiLSTM sliding-window input.
    """
    window: list[dict[str, str]] = []
    for turn in turns:
        if turn.outbound_message:
            window.append({"role": "agent", "text": turn.outbound_message})
        if turn.inbound_type == "borrower_message":
            text = turn.inbound_payload.get("text", "")
            if text:
                window.append({"role": "borrower", "text": text})
    return window


def _has_requested_full_payment(turns: list[ConversationTurn]) -> bool:
    """Return True if any previous turn used the full_payment_request strategy."""
    return any(
        turn.policy and turn.policy.strategy == "full_payment_request"
        for turn in turns
    )


def _render_recent_conversation(
    turns: list[ConversationTurn],
    *,
    current_borrower_text: str | None = None,
) -> str:
    """Render recent turns in the format the SFT model was trained on.

    Matches the ``build_agent_sft_dataset.py`` convention::

        0. Bot: Hi Arjun! ...
        1. Borrower: Hello ...
    """
    lines: list[str] = []
    for turn in turns:
        if turn.outbound_message:
            lines.append(f"{len(lines)}. Bot: {turn.outbound_message}")
        if turn.inbound_type == "borrower_message":
            text = turn.inbound_payload.get("text", "")
            if text:
                lines.append(f"{len(lines)}. Borrower: {text}")
    if current_borrower_text:
        lines.append(f"{len(lines)}. Borrower: {current_borrower_text}")
    return "\n".join(lines)

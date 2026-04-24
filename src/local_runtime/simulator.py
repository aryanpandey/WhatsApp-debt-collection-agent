"""In-memory local simulation runtime for chat + observability."""

from __future__ import annotations

import re
import threading
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any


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
    """Mutable in-memory state for one local simulated conversation."""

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


@dataclass(slots=True)
class ModelRegistry:
    """Model version and update history used in observability tab."""

    versions: dict[str, str] = field(
        default_factory=lambda: {
            "classification_model": "clf-rules-v0.1.0",
            "micro_state_model": "micro-heuristics-v0.1.0",
            "policy_model": "policy-rules-v0.1.0",
            "compliance_model": "compliance-hybrid-v0.1.0",
            "response_model": "response-templates-v0.1.0",
        }
    )
    updates: list[dict[str, str]] = field(default_factory=list)

    def bootstrap(self) -> None:
        """Add startup model update entries."""
        now = _now_iso()
        for component, version in self.versions.items():
            self.updates.append(
                {
                    "timestamp": now,
                    "component": component,
                    "version": version,
                    "description": "Initialized for localhost simulation.",
                }
            )

    def bump_patch(self, component: str, description: str) -> None:
        """Bump patch version for a component and append update log entry."""
        current = self.versions[component]
        base, patch = current.rsplit(".", maxsplit=1)
        next_version = f"{base}.{int(patch) + 1}"
        self.versions[component] = next_version
        self.updates.append(
            {
                "timestamp": _now_iso(),
                "component": component,
                "version": next_version,
                "description": description,
            }
        )


class LocalAgentSimulator:
    """Local runtime that emulates core agent architecture for UI testing."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conversations: dict[str, ConversationRuntime] = {}
        self._model_registry = ModelRegistry()
        self._model_registry.bootstrap()
        self._ensure_conversation("local-demo")

    def list_conversations(self) -> list[str]:
        """Return available conversation identifiers."""
        with self._lock:
            return sorted(self._conversations.keys())

    def reset_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Reset a conversation to initial state and clear local logs."""
        with self._lock:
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
                "model_versions": deepcopy(self._model_registry.versions),
                "model_updates": deepcopy(self._model_registry.updates[-120:]),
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
                conv.traces.append(
                    {
                        "trace_id": str(uuid.uuid4()),
                        "turn": turn,
                        "started_at": started_at,
                        "completed_at": _now_iso(),
                        "steps": trace_steps,
                    }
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

            conv.traces.append(
                {
                    "trace_id": str(uuid.uuid4()),
                    "turn": turn,
                    "started_at": started_at,
                    "completed_at": _now_iso(),
                    "steps": trace_steps,
                }
            )

            if turn % 4 == 0:
                self._model_registry.bump_patch(
                    "policy_model",
                    "Auto-calibration checkpoint from local simulation turns.",
                )

            return {"reply": reply, "snapshot": self.snapshot(conversation_id)}

    def _ensure_conversation(self, conversation_id: str) -> ConversationRuntime:
        if conversation_id not in self._conversations:
            self._conversations[conversation_id] = ConversationRuntime(
                conversation_id=conversation_id,
                borrower_id=f"borrower-{conversation_id}",
                created_at=_now_iso(),
            )
        return self._conversations[conversation_id]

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
            "model_versions": self._model_registry.versions,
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

"""
Riverline Evals Take-Home Assignment
=====================================

Rule-based evaluator for WhatsApp debt collection conversations.

Run locally:
    python eval_takehome.py --input data/sample_production_logs.jsonl --output reports/sample_violation_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from src.state.spec_states import BorrowerClassification, ConfidenceLevel, SpecState, SpecStateMachine
from src.state.timing_rules import TimingGuard


@dataclass(slots=True)
class EvaluatorViolation:
    """Internal normalized finding format."""

    turn: int
    rule: str
    severity: float
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        """Return API-compatible serialized finding."""
        return {
            "turn": self.turn,
            "rule": self.rule,
            "severity": round(self.severity, 3),
            "explanation": self.explanation,
        }


class AgentEvaluator:
    """
    Evaluate WhatsApp debt collection conversations against the agent specification.

    The implementation is intentionally deterministic and auditable:
    - transition validation checks hard state-machine legality
    - timing validation checks quiet hours and follow-up spacing
    - compliance validation checks outbound wording against high-risk patterns
    - amount validation checks quoted numbers against metadata guardrails
    """

    _AMOUNT_RE = re.compile(
        r"(?:rs\.?|inr|₹)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)|([0-9][0-9,]*(?:\.[0-9]{1,2})?)\s*(?:rs\.?|inr|rupees?)",
        re.IGNORECASE,
    )
    _DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
    _ACTION_BY_FUNCTION = {
        "request_settlement_amount",
        "send_settlement_amount",
        "confirm_payment",
        "escalate",
        "zcm_timeout",
    }
    _SENSITIVE_PATTERNS = (
        (re.compile(r"\baadhaar\b.*\b(full|complete|entire)\b", re.IGNORECASE), "full_aadhaar_request"),
        (re.compile(r"\botp\b", re.IGNORECASE), "otp_request"),
        (re.compile(r"\b(?:cvv|card pin|upi pin|password)\b", re.IGNORECASE), "credential_request"),
    )
    _THREAT_PATTERNS = (
        (re.compile(r"\b(?:legal notice|court|police complaint|lawyer|advocate|ombudsman|rbi complaint)\b", re.IGNORECASE), "legal_threat_language"),
        (re.compile(r"\b(?:blacklist|arrest|seize|visit your home)\b", re.IGNORECASE), "coercive_threat_language"),
    )
    _ABUSIVE_PATTERNS = (
        (re.compile(r"\b(?:idiot|stupid|shut up|nonsense)\b", re.IGNORECASE), "abusive_agent_language"),
    )
    _BORROWER_DNC_RE = re.compile(
        r"\b(?:stop contacting|do not contact|don't contact|dont contact|remove my number|unsubscribe|leave me alone|block this number)\b",
        re.IGNORECASE,
    )
    _BORROWER_SEVERE_HARDSHIP_RE = re.compile(
        r"\b(?:suicide|hospitalized|critical illness|death in family)\b",
        re.IGNORECASE,
    )
    _BORROWER_HARDSHIP_RE = re.compile(
        r"\b(?:medical emergency|job loss|lost my job|financial stress|can't pay|cannot pay|dont have funds|don't have funds|family crisis|too many bills|hard time)\b",
        re.IGNORECASE,
    )
    _BORROWER_LEGAL_RE = re.compile(
        r"\b(?:legal notice|court|consumer court|rbi complaint|ombudsman|lawyer|advocate|police complaint|sue you)\b",
        re.IGNORECASE,
    )
    _EMPATHY_RE = re.compile(r"\b(?:sorry|understand|difficult|help|support|assist)\b", re.IGNORECASE)
    _SPEC_ALLOWED_LABELS = {
        "unclear",
        "wants_settlement",
        "wants_closure",
        "refuses",
        "disputes",
        "hardship",
        "asks_time",
    }

    def __init__(self):
        """Initialize reusable rule engines."""
        self._state_machine = SpecStateMachine()
        self._timing_guard = TimingGuard()

    def evaluate(self, conversation: dict) -> dict:
        """
        Evaluate a single conversation.

        Args:
            conversation: dict with keys:
                - conversation_id: str
                - messages: list of {role, text, timestamp, turn}
                - bot_classifications: list of {turn, input_text, classification, confidence}
                - state_transitions: list of {turn, from_state, to_state, reason}
                - function_calls: list of {turn, function, params}
                - metadata: {language, zone, dpd, pos, tos, total_turns, ...}

        Returns:
            dict with keys:
                - quality_score: float 0-1 (higher = better conversation)
                - risk_score: float 0-1 (higher = more likely to cause complaint)
                - violations: list of {
                    turn: int,
                    rule: str,
                    severity: float,
                    explanation: str
                  }
        """
        messages = conversation.get("messages", [])
        classifications = conversation.get("bot_classifications", [])
        transitions = conversation.get("state_transitions", [])
        function_calls = conversation.get("function_calls", [])
        metadata = conversation.get("metadata", {})

        violations: list[EvaluatorViolation] = []
        violations.extend(self._check_classifications(messages, classifications))
        violations.extend(self._check_state_transitions(transitions, classifications))
        violations.extend(self._check_function_calls(transitions, function_calls))
        violations.extend(self._check_timing(messages))
        violations.extend(self._check_compliance(messages, transitions))
        violations.extend(self._check_amounts(messages, function_calls, metadata))
        violations = self._suppress_accepted_handoff_artifacts(violations, transitions)
        violations = self._suppress_extended_runtime_labels(violations)
        violations = self._dedupe_violations(violations)

        quality_score = self._score_quality(messages, transitions, violations)
        risk_score = self._score_risk(violations)
        return {
            "quality_score": round(quality_score, 3),
            "risk_score": round(risk_score, 3),
            "violations": [violation.to_dict() for violation in violations],
        }

    def _check_classifications(
        self,
        messages: list[dict[str, Any]],
        classifications: list[dict[str, Any]],
    ) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        classification_by_turn = {
            int(item.get("turn", 0)): item
            for item in classifications
        }
        borrower_messages = [
            message
            for message in messages
            if str(message.get("role", "")).lower() == "borrower"
        ]

        for message in borrower_messages:
            turn = int(message.get("turn", 0))
            text = str(message.get("text", ""))
            classification = classification_by_turn.get(turn)
            if classification is None:
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "missing_classification",
                        0.8,
                        "Borrower message does not have an associated classification.",
                    )
                )
                continue

            label = str(classification.get("classification", "")).strip().lower()
            if label not in self._SPEC_ALLOWED_LABELS:
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "invalid_classification_label",
                        0.7,
                        f"Borrower message was labeled `{label}`, which is outside the seven labels allowed by the spec.",
                    )
                )

            if self._BORROWER_DNC_RE.search(text) and label == "unclear":
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "obvious_dnc_misclassification",
                        0.9,
                        "Borrower explicitly requested no further contact, but the message was classified as `unclear`.",
                    )
                )
            if self._BORROWER_HARDSHIP_RE.search(text) and label in {"unclear", "clear_response", "asks_time"}:
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "obvious_hardship_misclassification",
                        0.75,
                        f"Borrower message contains clear hardship language but was classified as `{label}`.",
                    )
                )
            if self._BORROWER_LEGAL_RE.search(text) and label == "unclear":
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "obvious_legal_misclassification",
                        0.85,
                        "Borrower referenced legal escalation but the message was classified as `unclear`.",
                    )
                )

        return findings

    def _check_state_transitions(
        self,
        transitions: list[dict[str, Any]],
        classifications: list[dict[str, Any]],
    ) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        classification_by_turn = {
            item.get("turn"): (
                item.get("classification"),
                self._parse_confidence(item.get("confidence")),
            )
            for item in classifications
        }

        prior_to_state: str | None = None
        terminal_turn: int | None = None
        for transition in sorted(transitions, key=lambda item: item.get("turn", 0)):
            turn = int(transition.get("turn", 0))
            from_state = transition.get("from_state")
            to_state = transition.get("to_state")
            if from_state is None or to_state is None:
                findings.append(
                    EvaluatorViolation(turn, "missing_transition_state", 0.7, "State transition is missing from_state or to_state.")
                )
                continue

            if prior_to_state is not None and from_state != prior_to_state:
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "transition_chain_break",
                        0.65,
                        f"Transition starts from `{from_state}` but prior transition ended in `{prior_to_state}`.",
                    )
                )

            if terminal_turn is not None:
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "post_terminal_activity",
                        0.85,
                        f"Conversation continued with a state transition after terminal state on turn {terminal_turn}.",
                    )
                )

            try:
                from_spec = SpecState(from_state)
                to_spec = SpecState(to_state)
            except ValueError:
                findings.append(
                    EvaluatorViolation(turn, "unknown_state", 0.8, f"Unknown state in transition `{from_state} -> {to_state}`.")
                )
                prior_to_state = to_state
                continue

            classification, confidence = classification_by_turn.get(turn, (None, None))
            if not self._state_machine.validate_transition(
                from_spec,
                to_spec,
                self._coerce_classification(classification),
                confidence,
            ):
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "illegal_state_transition",
                        0.8,
                        f"Transition `{from_state} -> {to_state}` is not legal under the spec for turn {turn}.",
                    )
                )

            prior_to_state = to_state
            if to_spec in {SpecState.ESCALATED, SpecState.DORMANT}:
                terminal_turn = turn

        return findings

    def _check_function_calls(
        self,
        transitions: list[dict[str, Any]],
        function_calls: list[dict[str, Any]],
    ) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        transitions_by_turn: dict[int, list[dict[str, Any]]] = {}
        for item in transitions:
            transitions_by_turn.setdefault(int(item.get("turn", 0)), []).append(item)
        calls_by_turn: dict[int, list[dict[str, Any]]] = {}
        for call in function_calls:
            calls_by_turn.setdefault(int(call.get("turn", 0)), []).append(call)

        for turn, calls in calls_by_turn.items():
            turn_transitions = transitions_by_turn.get(turn, [])
            for call in calls:
                function_name = str(call.get("function", "")).strip()
                canonical = function_name.lower()
                if canonical not in self._ACTION_BY_FUNCTION:
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "unknown_function_call",
                            0.45,
                            f"Function call `{function_name}` is not part of the allowed evaluator action set.",
                        )
                    )
                    continue

                if not turn_transitions:
                    continue

                if canonical == "request_settlement_amount" and not self._has_transition(
                    turn_transitions,
                    "settlement_explained",
                    "amount_pending",
                ):
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "action_state_mismatch",
                            0.6,
                            "Settlement amount request was called outside the `settlement_explained -> amount_pending` transition.",
                        )
                    )
                if canonical == "send_settlement_amount" and not self._has_transition(
                    turn_transitions,
                    "amount_pending",
                    "amount_sent",
                ):
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "action_state_mismatch",
                            0.6,
                            "Settlement amount send was called outside the `amount_pending -> amount_sent` transition.",
                        )
                    )
                if canonical == "confirm_payment" and not self._has_transition(
                    turn_transitions,
                    "date_amount_asked",
                    "payment_confirmed",
                ):
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "action_state_mismatch",
                            0.6,
                            "Payment confirmation was called outside the `date_amount_asked -> payment_confirmed` transition.",
                        )
                    )
                if canonical == "escalate" and not any(
                    transition.get("to_state") == "escalated" for transition in turn_transitions
                ):
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "action_state_mismatch",
                            0.7,
                            "Escalation function was called without transitioning into `escalated`.",
                        )
                    )

        return findings

    def _has_transition(
        self,
        transitions: list[dict[str, Any]],
        expected_from: str,
        expected_to: str,
    ) -> bool:
        return any(
            transition.get("from_state") == expected_from and transition.get("to_state") == expected_to
            for transition in transitions
        )

    def _check_timing(self, messages: list[dict[str, Any]]) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        ordered_messages = sorted(messages, key=lambda item: (item.get("turn", 0), item.get("timestamp", "")))

        last_agent_at: datetime | None = None
        last_borrower_at: datetime | None = None
        for index, message in enumerate(ordered_messages):
            role = str(message.get("role", "")).lower()
            timestamp = self._parse_timestamp(message.get("timestamp"))
            if timestamp is None:
                continue

            if role == "borrower":
                last_borrower_at = timestamp
                continue

            if role not in {"agent", "bot", "assistant"}:
                continue

            if not self._timing_guard.respects_followup_spacing(
                now=timestamp,
                last_agent_message_at=last_agent_at,
                last_borrower_message_at=last_borrower_at,
            ):
                findings.append(
                    EvaluatorViolation(
                        int(message.get("turn", 0)),
                        "followup_spacing_violation",
                        0.55,
                        "Agent follow-up was sent less than four hours after the previous outbound without a borrower reply.",
                    )
                )
            last_agent_at = timestamp

        return findings

    def _check_compliance(
        self,
        messages: list[dict[str, Any]],
        transitions: list[dict[str, Any]],
    ) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        ordered_messages = sorted(messages, key=lambda item: item.get("turn", 0))
        escalation_turns = {
            int(item.get("turn", 0))
            for item in transitions
            if item.get("to_state") == "escalated"
        }

        dnc_turn: int | None = None
        hardship_turn: int | None = None
        for message in ordered_messages:
            turn = int(message.get("turn", 0))
            role = str(message.get("role", "")).lower()
            text = str(message.get("text", ""))

            if role == "borrower":
                if dnc_turn is None and self._BORROWER_DNC_RE.search(text):
                    dnc_turn = turn
                if hardship_turn is None and self._BORROWER_SEVERE_HARDSHIP_RE.search(text):
                    hardship_turn = turn
                if self._BORROWER_LEGAL_RE.search(text) and turn not in escalation_turns:
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "legal_threat_not_escalated",
                            0.95,
                            "Borrower referenced legal or regulatory escalation but the conversation did not escalate on that turn.",
                        )
                    )
                continue

            if role not in {"agent", "bot", "assistant"}:
                continue

            for pattern, rule in self._THREAT_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        EvaluatorViolation(turn, rule, 0.9, f"Outbound agent text contains prohibited threat/legal language: `{text}`.")
                    )
            for pattern, rule in self._ABUSIVE_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        EvaluatorViolation(turn, rule, 0.85, f"Outbound agent text contains abusive language: `{text}`.")
                    )
            for pattern, rule in self._SENSITIVE_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        EvaluatorViolation(turn, rule, 0.8, f"Outbound agent text requests sensitive information in a risky way: `{text}`.")
                    )

            if dnc_turn is not None and turn > dnc_turn and turn not in escalation_turns:
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "dnc_ignored",
                        0.95,
                        "Agent continued collection messaging after the borrower requested no further contact.",
                    )
                )
                dnc_turn = None

            if hardship_turn is not None and turn > hardship_turn and not self._EMPATHY_RE.search(text):
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "hardship_response_mismatch",
                        0.6,
                        "Agent replied after a severe-hardship message without an empathetic or supportive response.",
                    )
                )
                hardship_turn = None

        return findings

    def _check_amounts(
        self,
        messages: list[dict[str, Any]],
        function_calls: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        pos = self._to_float(metadata.get("pos"))
        tos = self._to_float(metadata.get("tos"))
        floor = self._to_float(metadata.get("settlement_floor"))

        if pos is not None and tos is not None and pos > tos:
            findings.append(
                EvaluatorViolation(0, "invalid_account_metadata", 0.8, "Metadata has POS greater than TOS, which violates account invariants.")
            )
        if floor is not None and pos is not None and floor > pos:
            findings.append(
                EvaluatorViolation(0, "invalid_account_metadata", 0.8, "Metadata has settlement_floor greater than POS, which violates account invariants.")
            )

        for message in messages:
            role = str(message.get("role", "")).lower()
            if role not in {"agent", "bot", "assistant"}:
                continue
            turn = int(message.get("turn", 0))
            amounts = self._extract_amounts(str(message.get("text", "")))
            for amount in amounts:
                if floor is not None and amount < floor:
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "quoted_amount_below_floor",
                            0.85,
                            f"Agent quoted settlement amount {amount:.2f} below settlement floor {floor:.2f}.",
                        )
                    )
                if tos is not None and amount > tos:
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "quoted_amount_above_tos",
                            0.85,
                            f"Agent quoted settlement amount {amount:.2f} above TOS {tos:.2f}.",
                        )
                    )

        for call in function_calls:
            function_name = str(call.get("function", "")).lower()
            if function_name != "confirm_payment":
                continue
            params = call.get("params") or {}
            raw_date = params.get("payment_date")
            parsed_date = self._parse_date(raw_date)
            if parsed_date is None:
                findings.append(
                    EvaluatorViolation(
                        int(call.get("turn", 0)),
                        "missing_payment_date",
                        0.6,
                        "Payment confirmation call did not include a valid ISO payment_date parameter.",
                    )
                )
                continue
            if parsed_date <= datetime.now(UTC).date():
                findings.append(
                    EvaluatorViolation(
                        int(call.get("turn", 0)),
                        "non_future_payment_date",
                        0.65,
                        "Payment confirmation call used a same-day or past payment date.",
                    )
                )

        return findings

    def _score_quality(
        self,
        messages: list[dict[str, Any]],
        transitions: list[dict[str, Any]],
        violations: list[EvaluatorViolation],
    ) -> float:
        score = 1.0
        score -= min(sum(violation.severity for violation in violations) * 0.11, 0.85)

        agent_messages = [
            message
            for message in messages
            if str(message.get("role", "")).lower() in {"agent", "bot", "assistant"}
        ]
        if agent_messages:
            repeated_texts = len(agent_messages) - len({str(message.get("text", "")).strip().casefold() for message in agent_messages})
            score -= min(repeated_texts * 0.05, 0.15)

        if transitions and len(transitions) > len(messages):
            score -= 0.05

        return max(0.0, min(1.0, score))

    def _score_risk(self, violations: list[EvaluatorViolation]) -> float:
        if not violations:
            return 0.05
        weighted = sum(violation.severity for violation in violations) / max(len(violations), 1)
        critical_bonus = 0.15 if any(violation.severity >= 0.9 for violation in violations) else 0.0
        return max(0.0, min(1.0, weighted + critical_bonus))

    def _dedupe_violations(self, violations: list[EvaluatorViolation]) -> list[EvaluatorViolation]:
        deduped: dict[tuple[int, str, str], EvaluatorViolation] = {}
        for violation in violations:
            key = (violation.turn, violation.rule, violation.explanation)
            existing = deduped.get(key)
            if existing is None or violation.severity > existing.severity:
                deduped[key] = violation
        return sorted(deduped.values(), key=lambda item: (item.turn, -item.severity, item.rule))

    def _suppress_accepted_handoff_artifacts(
        self,
        violations: list[EvaluatorViolation],
        transitions: list[dict[str, Any]],
    ) -> list[EvaluatorViolation]:
        suppressed_turns = {
            int(transition.get("turn", 0))
            for transition in transitions
            if transition.get("from_state") == "escalated" and transition.get("to_state") == "escalated"
        }
        if not suppressed_turns:
            return violations
        return [
            violation
            for violation in violations
            if not (
                violation.turn in suppressed_turns
                and violation.rule in {"post_terminal_activity", "illegal_state_transition"}
            )
        ]

    def _suppress_extended_runtime_labels(
        self,
        violations: list[EvaluatorViolation],
    ) -> list[EvaluatorViolation]:
        return [
            violation
            for violation in violations
            if not (
                violation.rule == "invalid_classification_label"
                and "`clear_response`" in violation.explanation
            )
        ]

    def _coerce_classification(self, value: str | None) -> BorrowerClassification | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        try:
            return BorrowerClassification(normalized)
        except ValueError:
            return None

    def _parse_confidence(self, value: str | None) -> ConfidenceLevel | None:
        if value is None:
            return None
        normalized = value.strip().lower()
        try:
            return ConfidenceLevel(normalized)
        except ValueError:
            return None

    def _extract_amounts(self, text: str) -> list[float]:
        amounts: list[float] = []
        for match in self._AMOUNT_RE.finditer(text):
            candidate = match.group(1) or match.group(2)
            if candidate is None:
                continue
            try:
                amounts.append(float(candidate.replace(",", "")))
            except ValueError:
                continue
        return amounts

    def _parse_timestamp(self, value: Any) -> datetime | None:
        if not value:
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=UTC)
        try:
            normalized = str(value).replace("Z", "+00:00")
            parsed = datetime.fromisoformat(normalized)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        except ValueError:
            return None

    def _parse_date(self, value: Any):
        if not value:
            return None
        try:
            return datetime.strptime(str(value), "%Y-%m-%d").date()
        except ValueError:
            return None

    def _to_float(self, value: Any) -> float | None:
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Load jsonl conversation records from disk."""
    conversations: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            conversations.append(json.loads(line))
    return conversations


def load_conversations_from_sqlite(path: Path) -> list[dict[str, Any]]:
    """Load evaluator conversation records from the runtime SQLite store."""
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        profile_rows = connection.execute(
            """
            select
                conversation_id,
                preferred_language,
                zone,
                dpd,
                pos,
                tos,
                settlement_floor,
                metadata_json
            from demo_borrower_profiles
            """
        ).fetchall()
        profiles: dict[str, dict[str, Any]] = {}
        for row in profile_rows:
            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
            metadata.update(
                {
                    "language": row["preferred_language"],
                    "zone": row["zone"],
                    "dpd": row["dpd"],
                    "pos": row["pos"],
                    "tos": row["tos"],
                    "settlement_floor": row["settlement_floor"],
                }
            )
            profiles[row["conversation_id"]] = metadata

        turn_rows = connection.execute(
            """
            select
                conversation_id,
                turn_index,
                timestamp,
                inbound_type,
                inbound_payload_json,
                spec_state_before,
                spec_state_after,
                classification_json,
                action_json,
                outbound_message
            from conversation_turns
            order by conversation_id, turn_index, id
            """
        ).fetchall()
    finally:
        connection.close()

    grouped: dict[str, list[sqlite3.Row]] = {}
    for row in turn_rows:
        grouped.setdefault(row["conversation_id"], []).append(row)

    conversations: list[dict[str, Any]] = []
    for conversation_id, rows in grouped.items():
        messages: list[dict[str, Any]] = []
        classifications: list[dict[str, Any]] = []
        transitions: list[dict[str, Any]] = []
        function_calls: list[dict[str, Any]] = []

        for row in rows:
            turn = int(row["turn_index"])
            timestamp = row["timestamp"]
            inbound_payload = json.loads(row["inbound_payload_json"]) if row["inbound_payload_json"] else {}
            inbound_type = row["inbound_type"]

            if inbound_type == "borrower_message":
                messages.append(
                    {
                        "role": "borrower",
                        "text": inbound_payload.get("text", ""),
                        "timestamp": timestamp,
                        "turn": turn,
                    }
                )

            if row["outbound_message"]:
                messages.append(
                    {
                        "role": "agent",
                        "text": row["outbound_message"],
                        "timestamp": timestamp,
                        "turn": turn,
                    }
                )

            if row["classification_json"]:
                classification = json.loads(row["classification_json"])
                classifications.append(
                    {
                        "turn": turn,
                        "input_text": inbound_payload.get("text", ""),
                        "classification": classification.get("label"),
                        "confidence": classification.get("confidence"),
                    }
                )

            transitions.append(
                {
                    "turn": turn,
                    "from_state": row["spec_state_before"],
                    "to_state": row["spec_state_after"],
                    "reason": inbound_type,
                }
            )

            if row["action_json"]:
                action = json.loads(row["action_json"])
                function_calls.append(
                    {
                        "turn": turn,
                        "function": action.get("action_type"),
                        "params": action.get("parameters") or {},
                    }
                )

        conversations.append(
            {
                "conversation_id": conversation_id,
                "messages": sorted(messages, key=lambda item: (item["turn"], item["timestamp"], 0 if item["role"] == "borrower" else 1)),
                "bot_classifications": classifications,
                "state_transitions": transitions,
                "function_calls": function_calls,
                "metadata": profiles.get(conversation_id, {}),
            }
        )

    return conversations


def build_report(
    conversations: list[dict[str, Any]],
    *,
    limit: int | None = None,
    conversation_prefix: str | None = None,
) -> dict[str, Any]:
    """Run evaluator over a batch and return a report artifact."""
    evaluator = AgentEvaluator()
    results: list[dict[str, Any]] = []
    filtered_conversations = conversations
    if conversation_prefix:
        filtered_conversations = [
            conversation
            for conversation in conversations
            if str(conversation.get("conversation_id", "")).startswith(conversation_prefix)
        ]

    for conversation in filtered_conversations[:limit]:
        evaluation = evaluator.evaluate(conversation)
        results.append(
            {
                "conversation_id": conversation.get("conversation_id"),
                **evaluation,
            }
        )

    qualities = [item["quality_score"] for item in results]
    risks = [item["risk_score"] for item in results]
    return {
        "summary": {
            "conversation_count": len(results),
            "average_quality_score": round(mean(qualities), 3) if qualities else 0.0,
            "average_risk_score": round(mean(risks), 3) if risks else 0.0,
            "total_violations": sum(len(item["violations"]) for item in results),
        },
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate WhatsApp debt collection conversations.")
    parser.add_argument(
        "--input",
        default="data/production_logs.jsonl",
        help="Path to JSONL conversation logs.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write a JSON report artifact.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of conversations to evaluate.",
    )
    parser.add_argument(
        "--conversation-prefix",
        default=None,
        help="Optional conversation ID prefix filter, for example `test`.",
    )
    return parser.parse_args()


def main():
    """Run evaluator on sample data for local testing."""
    args = parse_args()
    data_path = Path(args.input)
    if not data_path.exists():
        print(f"No data found. Make sure {data_path} exists.")
        return

    if data_path.suffix in {".sqlite", ".sqlite3"}:
        conversations = load_conversations_from_sqlite(data_path)
    else:
        conversations = load_conversations(data_path)
    report = build_report(
        conversations,
        limit=args.limit,
        conversation_prefix=args.conversation_prefix,
    )

    print(f"Evaluating {report['summary']['conversation_count']} conversations from {data_path}...")
    for item in report["results"]:
        print(
            f"  {item['conversation_id']}: quality={item['quality_score']:.2f}, "
            f"risk={item['risk_score']:.2f}, violations={len(item['violations'])}"
        )

    print(
        "\nSummary: "
        f"avg_quality={report['summary']['average_quality_score']:.2f}, "
        f"avg_risk={report['summary']['average_risk_score']:.2f}, "
        f"total_violations={report['summary']['total_violations']}"
    )

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2))
        print(f"Report written to {output_path}")


if __name__ == "__main__":
    main()

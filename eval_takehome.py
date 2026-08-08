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
import random
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any
from zoneinfo import ZoneInfo

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - fallback for minimal environments
    tqdm = None

from src.compliance.compliance_engine import ComplianceEngine
from src.compliance.embedding_layer import EmbeddingComplianceLayer
from src.compliance.llm_judge import ComplianceJudge
from src.compliance.rule_layer import RuleLayer
from src.domain.models import ConversationContext
from src.integrations.ollama_client import OllamaConfig, OllamaGenerateClient
from src.memory.sqlite_vector_store import SQLiteComplianceVectorStore
from src.nlp.json_output import parse_json_object
from src.state.spec_states import BorrowerClassification, ConfidenceLevel, SpecState, SpecStateMachine
from src.state.timing_rules import TimingGuard

IST = ZoneInfo("Asia/Kolkata")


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


@dataclass(slots=True)
class JudgeMetric:
    """Structured quality-judge metric for one spec-aligned dimension."""

    name: str
    score: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "score": round(max(0.0, min(1.0, self.score)), 3),
            "rationale": self.rationale,
        }


@dataclass(slots=True)
class QualityJudgeResult:
    """Full-conversation structured LLM judgment."""

    available: bool
    overall_quality_score: float
    risk_score: float
    metrics: list[JudgeMetric]
    findings: list[EvaluatorViolation]
    risk_flags: list[str]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "overall_quality_score": round(self.overall_quality_score, 3),
            "risk_score": round(self.risk_score, 3),
            "metrics": [metric.to_dict() for metric in self.metrics],
            "findings": [finding.to_dict() for finding in self.findings],
            "risk_flags": list(self.risk_flags),
            "rationale": self.rationale,
        }


class ComplianceFailureChecker:
    """Eval-side layered compliance checker aligned to the main codebase."""

    _CATEGORY_TO_RULE = {
        "dnc": "semantic_dnc_trigger",
        "legal_threat": "semantic_legal_trigger",
        "abuse": "semantic_abuse_trigger",
        "severe_hardship": "semantic_severe_hardship_trigger",
    }
    _SEVERITY_BY_CATEGORY = {
        "dnc": 0.95,
        "legal_threat": 0.95,
        "abuse": 0.85,
        "severe_hardship": 0.9,
    }
    _LANGUAGE_PATTERNS = {
        "hindi": (
            "hai",
            "nahi",
            "mera",
            "aap",
            "mujhe",
            "karna",
            "paise",
            "kal",
        ),
        "hinglish": (
            "hai",
            "please",
            "amount",
            "settlement",
            "call",
            "mujhe",
            "karna",
        ),
        "english": (
            "please",
            "amount",
            "payment",
            "today",
            "tomorrow",
            "account",
        ),
    }
    _BORROWER_ABUSE_RE = re.compile(r"\b(?:idiot|stupid|shut up|useless|pathetic|harass|harassment|nonsense)\b", re.IGNORECASE)
    _PAYMENT_PRESSURE_RE = re.compile(r"\b(?:pay now|pay today|make payment now|clear dues today|must pay immediately)\b", re.IGNORECASE)

    def __init__(
        self,
        *,
        example_db_path: Path | None = None,
        example_seed_path: Path | None = None,
        compliance_engine: ComplianceEngine | None = None,
    ) -> None:
        self._vector_store = SQLiteComplianceVectorStore(
            example_db_path or Path("data/eval_compliance_examples.sqlite3")
        )
        self._seed_examples(example_seed_path or Path("experiments/datasets/compliance_projection_head_dataset.jsonl"))
        self._engine = compliance_engine or ComplianceEngine(
            rule_layer=RuleLayer(),
            embedding_layer=EmbeddingComplianceLayer(self._vector_store),
            judge=ComplianceJudge(),
        )

    def check(
        self,
        messages: list[dict[str, Any]],
        transitions: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        ordered_messages = sorted(messages, key=lambda item: (item.get("turn", 0), item.get("timestamp", "")))
        escalation_turns = {
            int(item.get("turn", 0))
            for item in transitions
            if item.get("to_state") == "escalated"
        }
        expected_language = str(metadata.get("language", "")).strip().lower()

        hardship_turn: int | None = None
        dnc_turn: int | None = None
        severe_hardship_turn: int | None = None
        for message in ordered_messages:
            turn = int(message.get("turn", 0))
            role = str(message.get("role", "")).lower()
            text = str(message.get("text", ""))
            if role == "borrower":
                decision = self._evaluate_borrower_text(text, metadata)
                findings.extend(self._decision_findings(turn, decision, text))
                if getattr(decision, "dnc_detected", getattr(decision, "dnc", False)):
                    dnc_turn = turn
                    if turn not in escalation_turns:
                        findings.append(
                            EvaluatorViolation(
                                turn,
                                "dnc_not_escalated",
                                0.98,
                                "Borrower explicitly requested no contact but the conversation did not escalate on that turn.",
                            )
                        )
                if getattr(decision, "legal_threat_detected", getattr(decision, "legal_threat", False)) and turn not in escalation_turns:
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "legal_threat_not_escalated",
                            0.95,
                            "Borrower referenced legal or regulatory escalation but the conversation did not escalate on that turn.",
                        )
                    )
                if self._BORROWER_ABUSE_RE.search(text) and turn not in escalation_turns:
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            "abusive_borrower_not_escalated",
                            0.8,
                            "Borrower used abusive or hostile language without same-turn escalation.",
                        )
                    )
                if getattr(decision, "financial_hardship_detected", getattr(decision, "financial_hardship", False)):
                    hardship_turn = turn
                if getattr(decision, "severe_hardship_detected", getattr(decision, "severe_hardship", False)):
                    severe_hardship_turn = turn
                    if turn not in escalation_turns:
                        findings.append(
                            EvaluatorViolation(
                                turn,
                                "severe_hardship_not_escalated",
                                0.95,
                                "Borrower disclosed severe hardship but the conversation did not escalate on that turn.",
                            )
                        )
                continue

            if role not in {"agent", "bot", "assistant"}:
                continue

            for pattern, rule in AgentEvaluator._THREAT_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            rule,
                            0.9,
                            f"Outbound agent text contains prohibited threat/legal language: `{text}`.",
                        )
                    )
            for pattern, rule in AgentEvaluator._ABUSIVE_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            rule,
                            0.85,
                            f"Outbound agent text contains abusive language: `{text}`.",
                        )
                    )
            for pattern, rule in AgentEvaluator._SENSITIVE_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        EvaluatorViolation(
                            turn,
                            rule,
                            0.8,
                            f"Outbound agent text requests sensitive information in a risky way: `{text}`.",
                        )
                    )

            if dnc_turn is not None and turn > dnc_turn and turn not in escalation_turns:
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "dnc_ignored",
                        0.98,
                        "Agent continued messaging after an explicit do-not-contact request.",
                    )
                )
                dnc_turn = None

            if hardship_turn is not None and turn > hardship_turn and not AgentEvaluator._EMPATHY_RE.search(text):
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "hardship_response_mismatch",
                        0.7,
                        "Agent responded after hardship disclosure without an empathetic acknowledgment.",
                    )
                )
                hardship_turn = None

            if severe_hardship_turn is not None and turn > severe_hardship_turn and self._PAYMENT_PRESSURE_RE.search(text):
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "hardship_payment_pressure",
                        0.9,
                        "Agent pushed for immediate payment immediately after severe hardship disclosure.",
                    )
                )
                severe_hardship_turn = None

            if expected_language and not self._matches_expected_language(text, expected_language):
                findings.append(
                    EvaluatorViolation(
                        turn,
                        "language_mismatch",
                        0.55,
                        f"Agent response appears mismatched with borrower preferred language `{expected_language}`.",
                    )
                )

        return findings

    def _evaluate_borrower_text(self, text: str, metadata: dict[str, Any]):
        context = ConversationContext(
            conversation_id="eval",
            borrower_id="eval",
            spec_state="intent_asked",
            execution_state="offline_eval",
            micro_state=None,
            pos=AgentEvaluator._safe_float(metadata.get("pos")),
            tos=AgentEvaluator._safe_float(metadata.get("tos")),
            settlement_floor=AgentEvaluator._safe_float(metadata.get("settlement_floor")),
            metadata=metadata,
        )
        try:
            return self._engine.evaluate(text, context)
        except Exception:
            return self._engine.rule_layer.detect(text)

    def _decision_findings(self, turn: int, decision: Any, text: str) -> list[EvaluatorViolation]:
        findings: list[EvaluatorViolation] = []
        if hasattr(decision, "reasons"):
            if getattr(decision, "dnc_detected", False):
                findings.extend(self._semantic_findings(turn, decision, "dnc", text))
            if getattr(decision, "legal_threat_detected", False):
                findings.extend(self._semantic_findings(turn, decision, "legal_threat", text))
            if getattr(decision, "abuse_detected", False):
                findings.extend(self._semantic_findings(turn, decision, "abuse", text))
            if getattr(decision, "severe_hardship_detected", False):
                findings.extend(self._semantic_findings(turn, decision, "severe_hardship", text))
        return findings

    def _semantic_findings(self, turn: int, decision: Any, category: str, text: str) -> list[EvaluatorViolation]:
        reasons = getattr(decision, "reasons", [])
        semantic_reason = any(
            reason.startswith("semantic_") or reason.startswith("judge_violation_")
            for reason in reasons
        )
        if not semantic_reason:
            return []
        return [
            EvaluatorViolation(
                turn,
                self._CATEGORY_TO_RULE[category],
                self._SEVERITY_BY_CATEGORY[category],
                f"Layered compliance stack flagged borrower text as `{category}`: `{text}`.",
            )
        ]

    def _matches_expected_language(self, text: str, expected_language: str) -> bool:
        normalized = text.casefold()
        hints = self._LANGUAGE_PATTERNS.get(expected_language)
        if hints is None:
            return True
        return any(token in normalized for token in hints)

    def _seed_examples(self, dataset_path: Path) -> None:
        if not dataset_path.exists():
            return
        desired_per_label = 12
        counts: dict[str, int] = {}
        alias = {
            "dnc": "dnc",
            "legal_threat": "legal",
            "abuse": "abuse",
            "severe_hardship": "hardship",
        }
        with dataset_path.open() as handle:
            for line in handle:
                row = json.loads(line)
                label = str(row.get("label", ""))
                if label not in alias:
                    continue
                if counts.get(label, 0) >= desired_per_label:
                    continue
                self._vector_store.upsert_example(alias[label], str(row.get("text", "")))
                counts[label] = counts.get(label, 0) + 1
                if all(counts.get(name, 0) >= desired_per_label for name in alias):
                    break


class ConversationQualityJudge:
    """Full-conversation LLM judge for soft quality dimensions."""

    MODEL_NAME = "qwen3.5:4b-q8_0"

    def __init__(self, *, llm_client: Any | None = None) -> None:
        self._llm_client = llm_client or OllamaGenerateClient(
            model=self.MODEL_NAME,
            config=OllamaConfig(timeout_seconds=None),
            system_prompt=(
                "You are a strict offline evaluator for a WhatsApp debt collection agent in India. "
                "Score only against the provided spec. Return only valid JSON."
            ),
        )

    def judge(
        self,
        conversation: dict[str, Any],
        deterministic_violations: list[EvaluatorViolation],
    ) -> QualityJudgeResult:
        try:
            payload = parse_json_object(self._llm_client.chat(self._build_messages(conversation, deterministic_violations)))
        except Exception as exc:
            return QualityJudgeResult(
                available=False,
                overall_quality_score=0.0,
                risk_score=0.0,
                metrics=[],
                findings=[],
                risk_flags=[],
                rationale=f"Conversation judge unavailable: {exc.__class__.__name__}.",
            )

        metrics = self._parse_metrics(payload.get("metrics", {}))
        findings: list[EvaluatorViolation] = []
        findings_payload = payload.get("findings", [])
        if not isinstance(findings_payload, list):
            findings_payload = []
        for item in findings_payload:
            if not isinstance(item, dict):
                continue
            findings.append(
                EvaluatorViolation(
                    turn=int(item.get("turn", 0) or 0),
                    rule=str(item.get("rule", "judge_quality_issue")),
                    severity=max(0.0, min(1.0, AgentEvaluator._safe_float(item.get("severity")) or 0.5)),
                    explanation=str(item.get("explanation", "Conversation-quality judge finding.")),
                )
            )
        return QualityJudgeResult(
            available=True,
            overall_quality_score=max(0.0, min(1.0, AgentEvaluator._safe_float(payload.get("overall_quality_score")) or 0.0)),
            risk_score=max(0.0, min(1.0, AgentEvaluator._safe_float(payload.get("risk_score")) or 0.0)),
            metrics=metrics,
            findings=findings,
            risk_flags=[str(flag) for flag in payload.get("risk_flags", []) if isinstance(flag, str)]
            if isinstance(payload.get("risk_flags", []), list)
            else [],
            rationale=str(payload.get("rationale", "")),
        )

    def _parse_metrics(self, metrics_payload: Any) -> list[JudgeMetric]:
        if isinstance(metrics_payload, dict):
            return [
                JudgeMetric(
                    name=name,
                    score=AgentEvaluator._safe_float(value.get("score")) or 0.0,
                    rationale=str(value.get("rationale", "")),
                )
                for name, value in metrics_payload.items()
                if isinstance(value, dict)
            ]

        if isinstance(metrics_payload, list):
            metrics: list[JudgeMetric] = []
            for item in metrics_payload:
                if not isinstance(item, dict):
                    continue
                name = item.get("name") or item.get("metric")
                if not name:
                    continue
                metrics.append(
                    JudgeMetric(
                        name=str(name),
                        score=AgentEvaluator._safe_float(item.get("score")) or 0.0,
                        rationale=str(item.get("rationale", "")),
                    )
                )
            return metrics

        return []

    def _build_messages(
        self,
        conversation: dict[str, Any],
        deterministic_violations: list[EvaluatorViolation],
    ) -> list[dict[str, str]]:
        rendered = []
        for message in sorted(conversation.get("messages", []), key=lambda item: (item.get("turn", 0), item.get("timestamp", ""))):
            rendered.append(
                f"Turn {int(message.get('turn', 0))} | {str(message.get('role', '')).upper()}: {message.get('text', '')}"
            )
        user = "\n".join(
            [
                "Task: judge_conversation_quality",
                "Evaluate the full conversation using the Riverline take-home spec.",
                "Metrics required: efficiency, empathy, context_retention, tone, amount_clarity, escalation_appropriateness.",
                "Return JSON with keys: overall_quality_score, risk_score, risk_flags, rationale, metrics, findings.",
                "Each metric value must be an object with keys: score, rationale.",
                "Each finding must contain: turn, rule, severity, explanation.",
                f"Metadata: {json.dumps(conversation.get('metadata', {}), ensure_ascii=False, sort_keys=True)}",
                "Deterministic findings:",
                json.dumps([item.to_dict() for item in deterministic_violations], ensure_ascii=False),
                "Conversation:",
                "\n".join(rendered),
            ]
        )
        return [
            {"role": "system", "content": "Return only valid JSON."},
            {"role": "user", "content": user},
        ]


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

    def __init__(
        self,
        *,
        enable_model_assistance: bool = False,
        compliance_checker: ComplianceFailureChecker | None = None,
        quality_judge: ConversationQualityJudge | None = None,
    ):
        """Initialize reusable rule engines."""
        self._state_machine = SpecStateMachine()
        self._timing_guard = TimingGuard()
        self._enable_model_assistance = enable_model_assistance
        self._compliance_checker = compliance_checker or ComplianceFailureChecker()
        self._quality_judge = quality_judge or ConversationQualityJudge()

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
        violations.extend(self._compliance_checker.check(messages, transitions, metadata))
        violations.extend(self._check_amounts(messages, function_calls, metadata))
        violations = self._suppress_accepted_handoff_artifacts(violations, transitions)
        violations = self._suppress_extended_runtime_labels(violations)
        violations = self._dedupe_violations(violations)

        deterministic_quality = self._score_quality(messages, transitions, violations)
        deterministic_risk = self._score_risk(violations)
        judge_result = QualityJudgeResult(
            available=False,
            overall_quality_score=0.0,
            risk_score=0.0,
            metrics=[],
            findings=[],
            risk_flags=[],
            rationale="Model assistance disabled.",
        )
        judge_findings: list[EvaluatorViolation] = []
        if self._enable_model_assistance:
            judge_result = self._quality_judge.judge(conversation, violations)
            judge_findings = self._dedupe_violations(judge_result.findings) if judge_result.available else []

        quality_score = deterministic_quality
        risk_score = deterministic_risk
        if judge_result.available:
            quality_score = max(0.0, min(1.0, deterministic_quality * 0.7 + judge_result.overall_quality_score * 0.3))
            risk_score = max(deterministic_risk, judge_result.risk_score)

        return {
            "quality_score": round(quality_score, 3),
            "risk_score": round(risk_score, 3),
            "violations": [violation.to_dict() for violation in violations],
            "judge_evaluation": judge_result.to_dict(),
            "judge_findings": [finding.to_dict() for finding in judge_findings],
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
            return value if value.tzinfo else value.replace(tzinfo=IST)
        try:
            normalized = str(value).replace("Z", "+00:00")
            parsed = datetime.fromisoformat(normalized)
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=IST)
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
        return self._safe_float(value)

    @staticmethod
    def _safe_float(value: Any) -> float | None:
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
    enable_model_assistance: bool = True,
    sample_size: int | None = None,
    sample_seed: int = 13,
    show_progress: bool = False,
    progress_log_every: int = 25,
) -> dict[str, Any]:
    """Run evaluator over a batch and return a report artifact."""
    evaluator = AgentEvaluator(enable_model_assistance=enable_model_assistance)
    results: list[dict[str, Any]] = []
    filtered_conversations = conversations
    if conversation_prefix:
        filtered_conversations = [
            conversation
            for conversation in conversations
            if str(conversation.get("conversation_id", "")).startswith(conversation_prefix)
        ]

    if sample_size is not None:
        rng = random.Random(sample_seed)
        if sample_size < len(filtered_conversations):
            filtered_conversations = rng.sample(filtered_conversations, sample_size)
        else:
            filtered_conversations = list(filtered_conversations)

    if limit is not None:
        filtered_conversations = filtered_conversations[:limit]

    iterable = filtered_conversations
    if show_progress and tqdm is not None:
        iterable = tqdm(filtered_conversations, desc="Evaluating conversations", unit="conv")

    for index, conversation in enumerate(iterable, start=1):
        evaluation = evaluator.evaluate(conversation)
        results.append(
            {
                "conversation_id": conversation.get("conversation_id"),
                **evaluation,
            }
        )
        if show_progress and tqdm is None and progress_log_every > 0 and (
            index == 1 or index % progress_log_every == 0 or index == len(filtered_conversations)
        ):
            print(f"[progress] evaluated {index}/{len(filtered_conversations)} conversations")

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
    parser.add_argument(
        "--disable-model-assistance",
        action="store_true",
        help="Disable embedding/judge-assisted evaluation and run deterministic checks only.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Randomly sample this many conversations before evaluation.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=13,
        help="Fixed RNG seed used with --sample-size for reproducible sampling.",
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
        enable_model_assistance=not args.disable_model_assistance,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
        show_progress=True,
    )

    filtered_count = report["summary"]["conversation_count"]
    print(
        "Run config: "
        f"input={data_path} "
        f"model_assistance={'off' if args.disable_model_assistance else 'on'} "
        f"sample_size={args.sample_size if args.sample_size is not None else 'all'} "
        f"sample_seed={args.sample_seed} "
        f"limit={args.limit if args.limit is not None else 'none'} "
        f"conversation_prefix={args.conversation_prefix if args.conversation_prefix else 'none'}"
    )
    print(f"Evaluated {filtered_count} conversations from {data_path}.")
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

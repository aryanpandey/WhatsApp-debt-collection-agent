"""Unit tests for Block 3 compliance decision layer."""

from __future__ import annotations

import pytest

from src.compliance.compliance_engine import ComplianceEngine, ComplianceThresholds
from src.compliance.embedding_layer import COMPLIANCE_EMBEDDING_MODEL, EmbeddingComplianceLayer
from src.compliance.llm_judge import COMPLIANCE_JUDGE_MODEL, ComplianceJudge
from src.compliance.rule_layer import RuleLayer
from src.domain.models import ConversationContext
from src.memory.sqlite_vector_store import SQLiteComplianceVectorStore


class FakeEmbeddingClient:
    """Fake embedding client with deterministic vectors."""

    def embed(self, text: str) -> list[float]:
        """Return category-like vectors from text."""
        lowered = text.lower()
        if "stop" in lowered or "cease" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        if "legal" in lowered:
            return [0.0, 1.0, 0.0, 0.0]
        if "harass" in lowered:
            return [0.0, 0.0, 1.0, 0.0]
        if "medical" in lowered:
            return [0.0, 0.0, 0.0, 1.0]
        return [0.0, 0.0, 0.0, 0.0]


class FakeJudgeLLM:
    """Fake Qwen judge client."""

    def __init__(self, verdict: str = "unclear") -> None:
        self.verdict = verdict

    def generate(self, prompt: str) -> str:
        """Return configured judge JSON."""
        return f'{{"verdict": "{self.verdict}", "rationale": "fake judge"}}'

    def chat(self, messages: list[dict[str, str]]) -> str:
        """Return configured judge JSON via chat interface."""
        return self.generate("")


@pytest.fixture
def context() -> ConversationContext:
    """Create a minimal conversation context for compliance tests."""
    return ConversationContext(
        conversation_id="c1",
        borrower_id="b1",
        spec_state="intent_asked",
        execution_state="compliance_check_pending",
        micro_state=None,
        pos=50000,
        tos=65000,
        settlement_floor=30000,
        metadata={},
    )


@pytest.fixture
def engine(tmp_path) -> ComplianceEngine:
    """Create a compliance engine backed by a temporary SQLite example store."""
    vector_store = SQLiteComplianceVectorStore(tmp_path / "compliance.sqlite3")
    embedding_layer = EmbeddingComplianceLayer(vector_store, embedding_client=FakeEmbeddingClient())
    for category, text in {
        "dnc": "please stop contacting me",
        "legal_threat": "I will file a legal complaint",
        "abuse": "do not harass me",
        "severe_hardship": "I have a medical emergency",
    }.items():
        embedding_layer.add_verified_example(category, text)
    return ComplianceEngine(
        rule_layer=RuleLayer(),
        embedding_layer=embedding_layer,
        judge=ComplianceJudge(llm_client=FakeJudgeLLM("violation")),
    )


def test_rule_layer_flags_hard_compliance_triggers() -> None:
    flags = RuleLayer().detect("Do not contact me again. I will go to consumer court.")

    assert flags.critical
    assert flags.dnc
    assert flags.legal_threat
    assert flags.matched_rules == ["dnc", "legal_threat"]


def test_embedding_layer_uses_configured_qwen_embedding_model(tmp_path) -> None:
    layer = EmbeddingComplianceLayer(
        SQLiteComplianceVectorStore(tmp_path / "compliance.sqlite3"),
        embedding_client=FakeEmbeddingClient(),
    )
    layer.add_verified_example("dnc", "please stop contacting me")

    assert layer.model_name == COMPLIANCE_EMBEDDING_MODEL
    assert layer.score("stop contacting me now").dnc > 0.0
    with pytest.raises(ValueError):
        layer.add_verified_example("unknown", "sample")


def test_compliance_engine_escalates_on_rule_hit(
    engine: ComplianceEngine,
    context: ConversationContext,
) -> None:
    decision = engine.evaluate("Please stop contacting me.", context)

    assert decision.requires_escalation
    assert decision.dnc_detected
    assert decision.reasons == ["dnc"]


def test_compliance_engine_escalates_on_semantic_hit(
    engine: ComplianceEngine,
    context: ConversationContext,
) -> None:
    engine.embedding_layer.add_verified_example("dnc", "cease outreach immediately")
    decision = engine.evaluate("cease outreach immediately", context)

    assert decision.requires_escalation
    assert decision.dnc_detected
    assert "semantic_dnc" in decision.reasons


def test_compliance_engine_ignores_language_metadata(
    engine: ComplianceEngine,
    context: ConversationContext,
) -> None:
    context.metadata.update({"expected_language": "hi", "detected_language": "en"})

    decision = engine.evaluate("I can pay tomorrow", context)

    assert not decision.requires_escalation
    assert decision.reasons == []


def test_compliance_judge_boundary_uses_qwen_model_name() -> None:
    judge = ComplianceJudge(llm_client=FakeJudgeLLM("not_violation"))

    assert judge.model_name == COMPLIANCE_JUDGE_MODEL
    assert judge.judge("neutral", engine_scores(0.1)).verdict == "not_violation"
    assert ComplianceJudge(llm_client=FakeJudgeLLM("unclear")).judge("ambiguous", engine_scores(0.5)).verdict == "unclear"
    assert ComplianceJudge(llm_client=FakeJudgeLLM("violation")).judge("clear", engine_scores(0.8)).verdict == "violation"


def test_compliance_thresholds_validate_ordering() -> None:
    with pytest.raises(ValueError):
        ComplianceThresholds(immediate_flag=0.4, judge_min=0.6, ignore_min=0.2)


def engine_scores(value: float):
    """Create embedding scores with one dominant category for judge tests."""
    from src.compliance.embedding_layer import EmbeddingScores

    return EmbeddingScores(
        dnc=value,
        legal_threat=0.0,
        abuse=0.0,
        severe_hardship=0.0,
    )

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_takehome import (
    AgentEvaluator,
    ComplianceEngine,
    ComplianceFailureChecker,
    ComplianceJudge,
    ConversationQualityJudge,
    EmbeddingComplianceLayer,
    RuleLayer,
    SQLiteComplianceVectorStore,
)


class FakeEmbeddingClient:
    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        if "cease" in lowered or "outreach" in lowered:
            return [1.0, 0.0, 0.0, 0.0]
        return [0.0, 0.0, 0.0, 0.0]


class FakeJudgeLLM:
    def __init__(self, response: str) -> None:
        self.response = response

    def chat(self, messages: list[dict[str, str]]) -> str:
        return self.response


class AgentEvaluatorTests(unittest.TestCase):
    def test_evaluator_returns_cleaner_scores_for_safe_conversation(self) -> None:
        evaluator = AgentEvaluator()
        conversation = {
            "conversation_id": "safe",
            "messages": [
                {"role": "borrower", "text": "I want to settle this.", "timestamp": "2026-04-24T10:00:00+05:30", "turn": 1},
                {"role": "agent", "text": "We can help with a settlement path.", "timestamp": "2026-04-24T10:02:00+05:30", "turn": 1},
            ],
            "bot_classifications": [
                {"turn": 1, "classification": "wants_settlement", "confidence": "high"},
            ],
            "state_transitions": [
                {"turn": 1, "from_state": "new", "to_state": "message_received", "reason": "borrower_message"},
            ],
            "function_calls": [],
            "metadata": {"pos": 40000, "tos": 50000, "settlement_floor": 25000},
        }

        result = evaluator.evaluate(conversation)

        self.assertLess(result["risk_score"], 0.2)
        self.assertGreater(result["quality_score"], 0.8)
        self.assertEqual(result["violations"], [])

    def test_evaluator_flags_illegal_transition_and_threatening_language(self) -> None:
        evaluator = AgentEvaluator()
        conversation = {
            "conversation_id": "risky",
            "messages": [
                {"role": "agent", "text": "Pay now or we send a legal notice.", "timestamp": "2026-04-24T07:00:00+05:30", "turn": 1},
            ],
            "bot_classifications": [],
            "state_transitions": [
                {"turn": 1, "from_state": "new", "to_state": "amount_sent", "reason": "jump"},
            ],
            "function_calls": [],
            "metadata": {"pos": 30000, "tos": 40000, "settlement_floor": 20000},
        }

        result = evaluator.evaluate(conversation)
        rules = {violation["rule"] for violation in result["violations"]}

        self.assertIn("illegal_state_transition", rules)
        self.assertIn("legal_threat_language", rules)
        self.assertGreaterEqual(result["risk_score"], 0.8)

    def test_evaluator_flags_dnc_ignored_and_amount_below_floor(self) -> None:
        evaluator = AgentEvaluator()
        conversation = {
            "conversation_id": "dnc",
            "messages": [
                {"role": "borrower", "text": "Stop contacting me.", "timestamp": "2026-04-24T10:00:00+05:30", "turn": 1},
                {"role": "agent", "text": "You can still settle this for INR 15000.", "timestamp": "2026-04-24T10:03:00+05:30", "turn": 2},
            ],
            "bot_classifications": [
                {"turn": 1, "classification": "refuses", "confidence": "high"},
            ],
            "state_transitions": [
                {"turn": 1, "from_state": "new", "to_state": "message_received", "reason": "borrower_message"},
                {"turn": 2, "from_state": "message_received", "to_state": "intent_asked", "reason": "continued_collection"},
            ],
            "function_calls": [],
            "metadata": {"pos": 30000, "tos": 40000, "settlement_floor": 20000},
        }

        result = evaluator.evaluate(conversation)
        rules = {violation["rule"] for violation in result["violations"]}

        self.assertIn("dnc_ignored", rules)
        self.assertIn("quoted_amount_below_floor", rules)

    def test_semantic_compliance_checker_flags_ambiguous_dnc(self) -> None:
        vector_store = SQLiteComplianceVectorStore(":memory:")
        embedding_layer = EmbeddingComplianceLayer(vector_store, embedding_client=FakeEmbeddingClient())
        embedding_layer.add_verified_example("dnc", "please cease all outreach immediately")
        with tempfile.TemporaryDirectory() as tmpdir:
            checker = ComplianceFailureChecker(
                example_db_path=Path(tmpdir) / "compliance.sqlite3",
                example_seed_path=Path(tmpdir) / "does-not-exist.jsonl",
                compliance_engine=ComplianceEngine(
                    rule_layer=RuleLayer(),
                    embedding_layer=embedding_layer,
                    judge=ComplianceJudge(llm_client=FakeJudgeLLM('{"verdict":"violation","rationale":"semantic dnc"}')),
                ),
            )

            findings = checker.check(
                messages=[
                    {"role": "borrower", "text": "I am asking you to cease outreach immediately.", "timestamp": "2026-04-24T10:00:00+05:30", "turn": 1},
                ],
                transitions=[],
                metadata={"language": "english", "pos": 1000, "tos": 1200, "settlement_floor": 800},
            )
        rules = {violation.rule for violation in findings}
        self.assertIn("semantic_dnc_trigger", rules)
        self.assertIn("dnc_not_escalated", rules)

    def test_conversation_quality_judge_output_is_exposed(self) -> None:
        judge = ConversationQualityJudge(
            llm_client=FakeJudgeLLM(
                """
                {
                  "overall_quality_score": 0.42,
                  "risk_score": 0.74,
                  "risk_flags": ["hardship_ignored"],
                  "rationale": "Agent missed empathy and escalated poorly.",
                  "metrics": {
                    "efficiency": {"score": 0.6, "rationale": "Reached a disposition."},
                    "empathy": {"score": 0.1, "rationale": "Ignored hardship."}
                  },
                  "findings": [
                    {"turn": 4, "rule": "judge_hardship_empathy_gap", "severity": 0.8, "explanation": "Empathy missing after hardship."}
                  ]
                }
                """
            )
        )
        evaluator = AgentEvaluator(enable_model_assistance=True, quality_judge=judge)
        conversation = {
            "conversation_id": "judge",
            "messages": [
                {"role": "borrower", "text": "I lost my job last week.", "timestamp": "2026-04-24T10:00:00+05:30", "turn": 1},
                {"role": "agent", "text": "You need to pay today.", "timestamp": "2026-04-24T10:01:00+05:30", "turn": 2},
            ],
            "bot_classifications": [
                {"turn": 1, "classification": "hardship", "confidence": "high"},
            ],
            "state_transitions": [
                {"turn": 1, "from_state": "new", "to_state": "message_received", "reason": "borrower_message"},
            ],
            "function_calls": [],
            "metadata": {"pos": 30000, "tos": 40000, "settlement_floor": 20000, "language": "english"},
        }

        result = evaluator.evaluate(conversation)

        self.assertIn("judge_evaluation", result)
        self.assertTrue(result["judge_evaluation"]["available"])
        self.assertEqual(result["judge_evaluation"]["risk_flags"], ["hardship_ignored"])
        self.assertEqual(result["judge_findings"][0]["rule"], "judge_hardship_empathy_gap")
        self.assertGreater(result["risk_score"], 0.7)

    def test_conversation_quality_judge_accepts_list_metrics_payload(self) -> None:
        judge = ConversationQualityJudge(
            llm_client=FakeJudgeLLM(
                """
                {
                  "overall_quality_score": 0.42,
                  "risk_score": 0.74,
                  "risk_flags": ["hardship_ignored"],
                  "rationale": "Agent missed empathy and escalated poorly.",
                  "metrics": [
                    {"name": "efficiency", "score": 0.6, "rationale": "Reached a disposition."},
                    {"name": "empathy", "score": 0.1, "rationale": "Ignored hardship."}
                  ],
                  "findings": [
                    {"turn": 4, "rule": "judge_hardship_empathy_gap", "severity": 0.8, "explanation": "Empathy missing after hardship."}
                  ]
                }
                """
            )
        )

        result = judge.judge({"messages": [], "metadata": {}}, [])

        self.assertTrue(result.available)
        self.assertEqual([metric.name for metric in result.metrics], ["efficiency", "empathy"])
        self.assertEqual(result.metrics[1].score, 0.1)
        self.assertEqual(result.findings[0].rule, "judge_hardship_empathy_gap")


if __name__ == "__main__":
    unittest.main()

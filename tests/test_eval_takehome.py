from __future__ import annotations

import unittest

from eval_takehome import AgentEvaluator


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


if __name__ == "__main__":
    unittest.main()

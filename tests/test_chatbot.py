"""Unit tests for the Customer Service Chatbot."""

from __future__ import annotations

import unittest

from chatbot import CustomerServiceChatbot, NLPPreprocessor, analyze_sentiment, extract_entities
from chatbot.evaluation import evaluate_mode


class TestNLPModule(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = NLPPreprocessor()

    def test_contraction_expansion_and_stopword_retention(self) -> None:
        trace = self.prep.process_with_trace("I can't return my damaged item!")
        self.assertIn("cannot", trace.tokens)
        self.assertIn("cannot", trace.filtered_tokens)  # negation kept
        self.assertNotIn("my", trace.filtered_tokens)  # stopword removed
        self.assertTrue(len(trace.stemmed_tokens) > 0)

    def test_entity_extraction(self) -> None:
        entities = extract_entities(
            "Order ord 10245 cost $49.99; email me at alice@example.com or call 555-123-4567."
        )
        self.assertEqual(entities["order_id"], ["ORD-10245"])
        self.assertEqual(entities["email"], ["alice@example.com"])
        self.assertEqual(entities["phone"], ["555-123-4567"])
        self.assertEqual(entities["amount"], ["$49.99"])

    def test_sentiment_with_negation_and_escalation(self) -> None:
        pos = analyze_sentiment("Thanks, that was fast and awesome!")
        self.assertEqual(pos.label, "positive")
        self.assertFalse(pos.needs_escalation)

        neg = analyze_sentiment("This is the worst, terrible service. I want to speak to a manager.")
        self.assertEqual(neg.label, "negative")
        self.assertTrue(neg.needs_escalation)


class TestChatbotEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.bot = CustomerServiceChatbot(mode="hybrid", seed=1)

    def test_basic_intents(self) -> None:
        cases = [
            ("Hello!", "greeting"),
            ("How long does shipping take?", "shipping_info"),
            ("I want to return a product", "returns_policy"),
            ("Where is my refund?", "refund_status"),
            ("Cancel my order please", "cancel_order"),
            ("Do you accept PayPal?", "payment_methods"),
            ("Forgot my password", "account_help"),
            ("Talk to a human agent", "human_agent"),
            ("Bye", "goodbye"),
        ]
        for query, expected in cases:
            self.bot.reset_context()
            resp = self.bot.get_response(query)
            self.assertEqual(resp.intent, expected, f"Query {query!r} got {resp.intent!r}")

    def test_multi_turn_slot_filling(self) -> None:
        first = self.bot.get_response("Where is my order?")
        self.assertEqual(first.intent, "order_status")
        self.assertEqual(self.bot.pending_slot, "order_id")

        second = self.bot.get_response("ORD-54321")
        self.assertEqual(second.intent, "order_status")
        self.assertEqual(second.method, "context_slot_fill")
        self.assertIn("ORD-54321", second.reply)

    def test_typo_recovery_in_hybrid_mode(self) -> None:
        resp = self.bot.get_response("trak my ordr")
        self.assertEqual(resp.intent, "order_status")

    def test_out_of_scope_fallback_and_escalation(self) -> None:
        r1 = self.bot.get_response("What is the capital of France?")
        self.assertEqual(r1.intent, "fallback")

        r2 = self.bot.get_response("Explain quantum entanglement briefly")
        self.assertEqual(r2.intent, "escalation_offer")
        self.assertTrue(r2.escalated)

    def test_empty_input(self) -> None:
        resp = self.bot.get_response("   ")
        self.assertEqual(resp.intent, "empty_input")

    def test_mode_benchmark_beats_baseline(self) -> None:
        hybrid = evaluate_mode("hybrid")
        rule = evaluate_mode("rule")
        self.assertGreaterEqual(hybrid.accuracy, 0.85)
        self.assertGreaterEqual(hybrid.accuracy, rule.accuracy)


if __name__ == "__main__":
    unittest.main()

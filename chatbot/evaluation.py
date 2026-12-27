"""Evaluate and compare Rule-Based, TF-IDF NLP, and Hybrid chatbot modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .engine import CustomerServiceChatbot, EngineMode

# Labeled unseen test queries (deliberately phrased differently from training patterns)
TEST_CASES: list[tuple[str, str]] = [
    ("hey there, good morning!", "greeting"),
    ("hello buddy", "greeting"),
    ("catch you later, bye", "goodbye"),
    ("thanks so much for helping", "thanks"),
    ("wheres my parcel ORD-77889?", "order_status"),
    ("can you look up shipment status", "order_status"),
    ("how many days for standard delivery", "shipping_info"),
    ("is overnight shipping available", "shipping_info"),
    ("my parcel hasn't shown up and it's late", "delayed_delivery"),
    ("delivery stuck somewhere for days", "delayed_delivery"),
    ("need to send back a defective shirt", "returns_policy"),
    ("can i exchange these shoes for another size", "returns_policy"),
    ("when do i get refunded to my card", "refund_status"),
    ("still waiting on my money back", "refund_status"),
    ("please abort my recent purchase", "cancel_order"),
    ("i accidentally placed an order, cancel it", "cancel_order"),
    ("can i pay using google pay or debit card", "payment_methods"),
    ("my card was declined twice", "payment_methods"),
    ("any voucher codes for first time buyers", "promo_discount"),
    ("coupon code is not applying at checkout", "promo_discount"),
    ("cant sign into my profile forgot pwd", "account_help"),
    ("how do i update my mailing address", "account_help"),
    ("what time does customer support close on saturday", "business_hours"),
    ("connect me to a real human representative", "human_agent"),
    ("does this laptop come with warranty coverage", "product_inquiry"),
    ("what topics can this assistant help with", "bot_identity"),
    # Slight typos to show fuzzy recovery in hybrid mode
    ("wher is my retrn policy", "returns_policy"),
    ("trak my ordr", "order_status"),
    # Out-of-scope queries that should fall back
    ("what is the capital of france", "fallback"),
    ("tell me a recipe for pasta", "fallback"),
]


@dataclass
class ModeReport:
    mode: EngineMode
    correct: int
    total: int
    accuracy: float
    in_scope_accuracy: float
    fallback_accuracy: float
    errors: list[dict[str, str]]


def evaluate_mode(mode: EngineMode, cases: list[tuple[str, str]] = TEST_CASES) -> ModeReport:
    bot = CustomerServiceChatbot(mode=mode)
    correct = 0
    in_scope_total = 0
    in_scope_correct = 0
    fallback_total = 0
    fallback_correct = 0
    errors: list[dict[str, str]] = []

    for query, expected in cases:
        bot.reset_context()
        resp = bot.get_response(query, mode=mode)
        predicted = "fallback" if resp.intent == "escalation_offer" else resp.intent
        is_ok = predicted == expected

        if expected == "fallback":
            fallback_total += 1
            if is_ok:
                fallback_correct += 1
        else:
            in_scope_total += 1
            if is_ok:
                in_scope_correct += 1

        if is_ok:
            correct += 1
        else:
            errors.append(
                {
                    "query": query,
                    "expected": expected,
                    "predicted": predicted,
                    "confidence": f"{resp.confidence:.2f}",
                    "method": resp.method,
                }
            )

    total = len(cases)
    return ModeReport(
        mode=mode,
        correct=correct,
        total=total,
        accuracy=round(correct / total, 4) if total else 0.0,
        in_scope_accuracy=round(in_scope_correct / in_scope_total, 4) if in_scope_total else 0.0,
        fallback_accuracy=round(fallback_correct / fallback_total, 4) if fallback_total else 0.0,
        errors=errors,
    )


def compare_all_modes(cases: list[tuple[str, str]] = TEST_CASES) -> dict[str, Any]:
    reports = [evaluate_mode(m, cases) for m in ("rule", "nlp", "hybrid")]
    return {"reports": reports, "num_cases": len(cases)}


def main() -> None:
    print("Evaluating Customer Service Chatbot Modes on unseen test queries\n" + "=" * 68)
    for mode in ("rule", "nlp", "hybrid"):
        report = evaluate_mode(mode)
        print(
            f"\nMode: {mode.upper():<7} | Overall: {report.correct}/{report.total} "
            f"({report.accuracy * 100:.1f}%) | In-scope: {report.in_scope_accuracy * 100:.1f}% "
            f"| Fallback: {report.fallback_accuracy * 100:.1f}%"
        )
        if report.errors:
            print("  Misclassified:")
            for err in report.errors:
                print(
                    f"    - {err['query']!r} -> predicted {err['predicted']!r} "
                    f"(expected {err['expected']!r}, conf={err['confidence']}, via {err['method']})"
                )


if __name__ == "__main__":
    main()

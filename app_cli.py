"""Interactive CLI interface for the Customer Service Chatbot.

Run:
    python app_cli.py
"""

from __future__ import annotations

import sys

from chatbot import CustomerServiceChatbot
from chatbot.evaluation import main as run_evaluation


HELP_TEXT = """
Available commands:
  /help          Show this help message
  /mode <m>      Switch engine mode: rule | nlp | hybrid
  /debug         Toggle NLP pipeline debug trace
  /stats         Show knowledge-base and session statistics
  /eval          Run mode comparison benchmark (rule vs nlp vs hybrid)
  /reset         Clear conversation context and saved slots
  /quit          Exit the chatbot
""".strip()


def _format_debug(resp) -> str:
    lines = [
        f"  [debug] mode={resp.mode} | intent={resp.intent} "
        f"| conf={resp.confidence:.2f} | via={resp.method}"
    ]
    if resp.pipeline_trace:
        t = resp.pipeline_trace
        lines.append(f"  [nlp]   tokens={t.tokens} -> filtered={t.filtered_tokens} -> stems={t.stemmed_tokens}")
    if resp.entities:
        lines.append(f"  [ent]   {resp.entities}")
    if resp.sentiment:
        s = resp.sentiment
        lines.append(f"  [sent]  {s.label} (score={s.score:+.2f}, escalate={s.needs_escalation})")
    if resp.top_matches:
        top_str = ", ".join(f"{c.tag}:{c.score:.2f}" for c in resp.top_matches)
        lines.append(f"  [top3]  {top_str}")
    return "\n".join(lines)


def main() -> int:
    bot = CustomerServiceChatbot(mode="hybrid")
    debug = False

    print("=" * 64)
    print(f"  {bot.company_name} Customer Service Chatbot  (mode: {bot.mode})")
    print(f"  Stemmer backend: {bot.preprocessor.stemmer_backend}")
    print("  Type a message to chat, or /help for commands.")
    print("=" * 64)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye! Thanks for chatting.")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip().lower() if len(parts) > 1 else ""

            if cmd in ("/quit", "/exit", "/q"):
                print("Bot: Goodbye! Have a great day.")
                break
            if cmd == "/help":
                print(HELP_TEXT)
                continue
            if cmd == "/debug":
                debug = not debug
                print(f"[system] Debug mode {'ON' if debug else 'OFF'}.")
                continue
            if cmd == "/reset":
                bot.reset_context()
                print("[system] Conversation context cleared.")
                continue
            if cmd == "/stats":
                stats = bot.get_stats()
                for k, v in stats.items():
                    print(f"  {k}: {v}")
                continue
            if cmd == "/mode":
                if arg in ("rule", "nlp", "hybrid"):
                    bot.set_mode(arg)  # type: ignore[arg-type]
                    print(f"[system] Switched mode to '{arg}'.")
                else:
                    print("[system] Usage: /mode rule | nlp | hybrid")
                continue
            if cmd == "/eval":
                run_evaluation()
                continue
            print(f"[system] Unknown command: {cmd}. Type /help for options.")
            continue

        resp = bot.get_response(user_input)
        print(f"\nBot: {resp.reply}")
        if debug:
            print(_format_debug(resp))

        if resp.intent == "goodbye":
            break

    return 0


if __name__ == "__main__":
    sys.exit(main())

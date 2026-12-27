"""Streamlit Web UI for the Customer Service Chatbot.

Run:
    streamlit run app_web.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chatbot import CustomerServiceChatbot
from chatbot.evaluation import compare_all_modes

st.set_page_config(
    page_title="Customer Service Chatbot",
    page_icon="💬",
    layout="wide",
)


def _get_bot() -> CustomerServiceChatbot:
    if "bot" not in st.session_state:
        st.session_state.bot = CustomerServiceChatbot(mode="hybrid")
    return st.session_state.bot


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! Welcome to **ShopEase** Customer Support. "
                    "Ask me about **orders, shipping, returns, refunds, cancellations, "
                    "payments, promo codes, account help, or business hours**."
                ),
                "meta": None,
            }
        ]
    if "last_response" not in st.session_state:
        st.session_state.last_response = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _handle_message(prompt: str) -> None:
    bot = _get_bot()
    resp = bot.get_response(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})
    st.session_state.messages.append(
        {"role": "assistant", "content": resp.reply, "meta": resp.to_dict()}
    )
    st.session_state.last_response = resp


_init_state()
bot = _get_bot()

# ------------------------------------------------------------------
# Sidebar: Controls & Live NLP Inspector
# ------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Controls")
    selected_mode = st.radio(
        "Matching Mode",
        options=["hybrid", "nlp", "rule"],
        format_func=lambda m: {
            "hybrid": "Hybrid (Rules + TF-IDF + Fuzzy)",
            "nlp": "NLP Only (TF-IDF Cosine)",
            "rule": "Rule-Based Only (Regex + Keywords)",
        }[m],
        index=["hybrid", "nlp", "rule"].index(bot.mode),
    )
    bot.set_mode(selected_mode)  # type: ignore[arg-type]

    if st.button("🔄 Reset Conversation", use_container_width=True):
        bot.reset_context()
        st.session_state.messages = st.session_state.messages[:1]
        st.session_state.last_response = None
        st.rerun()

    st.divider()
    st.subheader("Knowledge Base")
    stats = bot.get_stats()
    col_a, col_b = st.columns(2)
    col_a.metric("Intents", stats["num_intents"])
    col_b.metric("Patterns", stats["num_patterns"])
    st.caption(f"Vocabulary: **{stats['vocab_size']}** n-grams")
    st.caption(f"Stemmer: **{stats['stemmer_backend']}**")
    if stats["active_slots"]:
        st.caption(f"Session slots: `{stats['active_slots']}`")

    st.divider()
    st.subheader("🔍 Last Turn NLP Inspector")
    last = st.session_state.last_response
    if last is None:
        st.info("Send a message to inspect tokenization, stemming, TF-IDF scores, entities, and sentiment.")
    else:
        st.markdown(f"**Intent:** `{last.intent}`  \n**Confidence:** `{last.confidence:.2f}`  \n**Method:** `{last.method}`")
        if last.sentiment:
            badge = {"positive": "🟢", "neutral": "⚪", "negative": "🔴"}[last.sentiment.label]
            st.markdown(
                f"**Sentiment:** {badge} `{last.sentiment.label}` (`{last.sentiment.score:+.2f}`)"
                + (" — ⚠️ *Escalation flagged*" if last.sentiment.needs_escalation else "")
            )
        if last.entities:
            st.markdown("**Extracted Entities:**")
            st.json(last.entities)
        if last.pipeline_trace:
            with st.expander("Preprocessing Steps", expanded=True):
                st.write("**Normalized:**", f"`{last.pipeline_trace.normalized}`")
                st.write("**Tokens:**", last.pipeline_trace.tokens)
                st.write("**No Stopwords:**", last.pipeline_trace.filtered_tokens)
                st.write("**Stemmed:**", last.pipeline_trace.stemmed_tokens)
        if last.top_matches:
            with st.expander("Top Candidate Intents", expanded=True):
                df = pd.DataFrame([c.to_dict() for c in last.top_matches])
                st.dataframe(df, hide_index=True, use_container_width=True)
        tfidf_terms = bot.get_tfidf_top_terms(last.pipeline_trace.original if last.pipeline_trace else "")
        if tfidf_terms:
            with st.expander("Top TF-IDF Features"):
                tf_df = pd.DataFrame(tfidf_terms, columns=["term", "weight"])
                st.bar_chart(tf_df.set_index("term"))

# ------------------------------------------------------------------
# Main Area: Chat & Evaluation Tabs
# ------------------------------------------------------------------
st.title("💬 Customer Service Chatbot")
st.caption("A rule-based and simple NLP chatbot demonstrating tokenization, stemming, TF-IDF cosine similarity, entity extraction, sentiment, and slot-filling.")

tab_chat, tab_eval, tab_kb = st.tabs(["Chat", "Mode Benchmark", "Intents Explorer"])

with tab_chat:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            meta = msg.get("meta")
            if meta:
                st.caption(
                    f"intent: `{meta['intent']}` · confidence: `{meta['confidence']:.2f}` · via: `{meta['method']}`"
                )

    # Quick-reply suggestion buttons
    suggestions = (
        st.session_state.last_response.quick_replies
        if st.session_state.last_response and st.session_state.last_response.quick_replies
        else ["Track my order", "Shipping info", "Return policy", "Promo codes"]
    )
    if suggestions:
        cols = st.columns(len(suggestions))
        for idx, label in enumerate(suggestions):
            if cols[idx].button(label, key=f"qr_{len(st.session_state.messages)}_{idx}", use_container_width=True):
                st.session_state.pending_prompt = label
                st.rerun()

    user_prompt = st.chat_input("Ask a customer service question (e.g. 'Where is my order ORD-10245?')")
    active_prompt = st.session_state.pending_prompt or user_prompt
    if active_prompt:
        st.session_state.pending_prompt = None
        _handle_message(active_prompt)
        st.rerun()

with tab_eval:
    st.subheader("Rule-Based vs. TF-IDF NLP vs. Hybrid")
    st.write("Evaluates all three matching strategies on 30 unseen customer queries (including slight typos and out-of-scope questions).")
    if st.button("Run Benchmark", type="primary"):
        results = compare_all_modes()
        rows = [
            {
                "Mode": r.mode.upper(),
                "Overall Accuracy": f"{r.accuracy * 100:.1f}%",
                "In-Scope Accuracy": f"{r.in_scope_accuracy * 100:.1f}%",
                "Fallback Accuracy": f"{r.fallback_accuracy * 100:.1f}%",
                "Correct": f"{r.correct}/{r.total}",
            }
            for r in results["reports"]
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        chart_df = pd.DataFrame(
            {
                "Mode": [r.mode.upper() for r in results["reports"]],
                "Accuracy (%)": [round(r.accuracy * 100, 1) for r in results["reports"]],
            }
        ).set_index("Mode")
        st.bar_chart(chart_df)

        for r in results["reports"]:
            if r.errors:
                with st.expander(f"{r.mode.upper()} misclassifications ({len(r.errors)})"):
                    st.dataframe(pd.DataFrame(r.errors), hide_index=True, use_container_width=True)

with tab_kb:
    st.subheader("Configured Intents & Training Patterns")
    rows = [
        {
            "Intent": intent["tag"],
            "Patterns": len(intent["patterns"]),
            "Regex Rules": len(intent.get("regex_rules", [])),
            "Keywords": ", ".join(intent.get("keywords", [])),
            "Sample Pattern": intent["patterns"][0],
        }
        for intent in bot.intents
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

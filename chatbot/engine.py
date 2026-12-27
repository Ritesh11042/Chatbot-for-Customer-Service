"""Hybrid Rule-Based + NLP Customer Service Chatbot Engine.

Supports three modes for learning and comparison:
- 'rule'   : Regex rules + keyword overlap only
- 'nlp'    : TF-IDF vectorization + cosine similarity only
- 'hybrid' : Combines rule matching, TF-IDF similarity, fuzzy typo matching,
             and multi-turn slot-filling context (default)
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import difflib
import json
from pathlib import Path
import random
import re
from typing import Any, Literal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .nlp import (
    NLPPreprocessor,
    PreprocessTrace,
    SentimentResult,
    analyze_sentiment,
    extract_entities,
)

EngineMode = Literal["rule", "nlp", "hybrid"]

DEFAULT_INTENTS_PATH = Path(__file__).resolve().parent.parent / "data" / "intents.json"


@dataclass
class IntentCandidate:
    """Candidate intent score produced by the matcher."""

    tag: str
    score: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BotResponse:
    """Structured chatbot reply containing diagnostic NLP details."""

    reply: str
    intent: str
    confidence: float
    method: str
    mode: str
    top_matches: list[IntentCandidate] = field(default_factory=list)
    entities: dict[str, list[str]] = field(default_factory=dict)
    sentiment: SentimentResult | None = None
    quick_replies: list[str] = field(default_factory=list)
    pipeline_trace: PreprocessTrace | None = None
    escalated: bool = False
    context_slots: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "reply": self.reply,
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "method": self.method,
            "mode": self.mode,
            "top_matches": [c.to_dict() for c in self.top_matches],
            "entities": self.entities,
            "sentiment": self.sentiment.to_dict() if self.sentiment else None,
            "quick_replies": self.quick_replies,
            "pipeline_trace": self.pipeline_trace.to_dict() if self.pipeline_trace else None,
            "escalated": self.escalated,
            "context_slots": dict(self.context_slots),
        }


class CustomerServiceChatbot:
    """Customer service chatbot combining rules, TF-IDF NLP, and context."""

    def __init__(
        self,
        intents_path: str | Path = DEFAULT_INTENTS_PATH,
        mode: EngineMode = "hybrid",
        tfidf_threshold: float = 0.24,
        fuzzy_threshold: float = 0.78,
        seed: int | None = 42,
    ) -> None:
        self.intents_path = Path(intents_path)
        self.mode: EngineMode = mode
        self.tfidf_threshold = tfidf_threshold
        self.fuzzy_threshold = fuzzy_threshold
        self._rng = random.Random(seed)

        self.preprocessor = NLPPreprocessor()
        self._load_knowledge_base()
        self._build_rule_index()
        self._build_tfidf_index()

        # Multi-turn conversation state
        self.reset_context()

    def _load_knowledge_base(self) -> None:
        with self.intents_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.company_name: str = data.get("company_name", "ShopEase")
        self.intents: list[dict[str, Any]] = data["intents"]
        self.intent_map: dict[str, dict[str, Any]] = {i["tag"]: i for i in self.intents}
        self.fallback_responses: list[str] = data.get(
            "fallback_responses",
            ["Sorry, I didn't understand that. Could you rephrase?"],
        )

    def _build_rule_index(self) -> None:
        """Compile regex rules and stemmed keyword sets for each intent."""
        self._compiled_regex: dict[str, list[re.Pattern[str]]] = {}
        self._exact_patterns: dict[str, str] = {}
        self._keyword_stems: dict[str, set[str]] = {}
        self._stemmed_patterns: list[tuple[str, str, str]] = []

        for intent in self.intents:
            tag = intent["tag"]
            self._compiled_regex[tag] = [
                re.compile(pat, re.IGNORECASE) for pat in intent.get("regex_rules", [])
            ]
            self._keyword_stems[tag] = {
                self.preprocessor.normalize_token(kw.lower())
                for kw in intent.get("keywords", [])
            }
            for pat in intent.get("patterns", []):
                norm = self.preprocessor.normalize(pat)
                stemmed = self.preprocessor.process(pat)
                self._exact_patterns[norm] = tag
                self._stemmed_patterns.append((tag, pat, stemmed))

    def _build_tfidf_index(self) -> None:
        """Fit a word n-gram TF-IDF vectorizer over all preprocessed patterns."""
        self._pattern_tags: list[str] = []
        self._pattern_docs: list[str] = []

        for intent in self.intents:
            tag = intent["tag"]
            for pat in intent.get("patterns", []):
                self._pattern_tags.append(tag)
                self._pattern_docs.append(self.preprocessor.process(pat))

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(self._pattern_docs)

    def reset_context(self) -> None:
        """Clear session memory (slots, last intent, fallback counter)."""
        self.slots: dict[str, str] = {}
        self.last_intent: str | None = None
        self.pending_slot: str | None = None
        self.pending_intent: str | None = None
        self.consecutive_fallbacks: int = 0
        self.history: list[dict[str, str]] = []

    def set_mode(self, mode: EngineMode) -> None:
        if mode not in ("rule", "nlp", "hybrid"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.mode = mode

    # ------------------------------------------------------------------
    # Scoring strategies
    # ------------------------------------------------------------------

    def _score_rules(self, normalized: str, stemmed_tokens: list[str]) -> dict[str, tuple[float, str]]:
        """Score intents using exact matches, regex rules, and keyword overlap."""
        scores: dict[str, tuple[float, str]] = {}
        token_set = set(stemmed_tokens)

        exact_tag = self._exact_patterns.get(normalized)
        if exact_tag:
            scores[exact_tag] = (1.0, "exact_rule")

        for intent in self.intents:
            tag = intent["tag"]
            best_score, best_src = scores.get(tag, (0.0, "rule"))

            for regex in self._compiled_regex[tag]:
                if regex.search(normalized):
                    if 0.88 > best_score:
                        best_score, best_src = 0.88, "regex_rule"

            kw_set = self._keyword_stems[tag]
            if kw_set and token_set:
                overlap = len(kw_set & token_set)
                if overlap > 0:
                    kw_score = min(0.75, 0.45 + 0.15 * (overlap - 1))
                    if kw_score > best_score:
                        best_score, best_src = kw_score, "keyword_rule"

            if best_score > 0:
                scores[tag] = (best_score, best_src)

        return scores

    def _score_tfidf(self, processed_text: str) -> dict[str, float]:
        """Compute max TF-IDF cosine similarity per intent tag."""
        if not processed_text.strip():
            return {}
        vec = self._vectorizer.transform([processed_text])
        sims = cosine_similarity(vec, self._tfidf_matrix).ravel()
        intent_scores: dict[str, float] = {}
        for idx, sim in enumerate(sims):
            tag = self._pattern_tags[idx]
            val = float(sim)
            if val > intent_scores.get(tag, 0.0):
                intent_scores[tag] = val
        return intent_scores

    def _score_fuzzy(self, normalized: str) -> dict[str, float]:
        """Handle small typos using SequenceMatcher similarity against patterns."""
        scores: dict[str, float] = {}
        if len(normalized) < 3:
            return scores
        for tag, raw_pat, _ in self._stemmed_patterns:
            ratio = difflib.SequenceMatcher(None, normalized, raw_pat.lower()).ratio()
            if ratio >= self.fuzzy_threshold and ratio > scores.get(tag, 0.0):
                scores[tag] = ratio
        return scores

    def _rank_candidates(
        self,
        trace: PreprocessTrace,
        mode: EngineMode,
    ) -> list[IntentCandidate]:
        """Combine matcher scores according to the active engine mode."""
        if mode == "rule":
            rule_scores = self._score_rules(trace.normalized, trace.stemmed_tokens)
            candidates = [
                IntentCandidate(tag=tag, score=round(score, 4), source=src)
                for tag, (score, src) in rule_scores.items()
            ]
        elif mode == "nlp":
            tfidf_scores = self._score_tfidf(trace.processed_text)
            candidates = [
                IntentCandidate(tag=tag, score=round(score, 4), source="tfidf")
                for tag, score in tfidf_scores.items()
                if score > 0.0
            ]
        else:
            # Hybrid: combine TF-IDF + regex/exact/keyword rules + fuzzy typo recovery
            rule_scores = self._score_rules(trace.normalized, trace.stemmed_tokens)
            tfidf_scores = self._score_tfidf(trace.processed_text)
            fuzzy_scores = self._score_fuzzy(trace.normalized)

            all_tags = set(rule_scores) | set(tfidf_scores) | set(fuzzy_scores)
            candidates = []
            for tag in all_tags:
                r_score, r_src = rule_scores.get(tag, (0.0, "rule"))
                t_score = tfidf_scores.get(tag, 0.0)
                f_score = fuzzy_scores.get(tag, 0.0)

                if r_src == "exact_rule":
                    final, src = 1.0, "exact_rule"
                elif r_score >= 0.88 and t_score >= 0.25:
                    final, src = min(0.99, 0.6 * r_score + 0.4 * max(t_score, 0.7)), "hybrid(rule+tfidf)"
                elif r_score >= 0.88:
                    final, src = r_score, "regex_rule"
                elif t_score >= self.tfidf_threshold and r_score > 0:
                    final, src = min(0.95, 0.55 * t_score + 0.45 * r_score), "hybrid(tfidf+kw)"
                elif t_score >= self.tfidf_threshold and f_score >= self.fuzzy_threshold:
                    fuzzy_weighted = round(0.90 * f_score, 4)
                    if fuzzy_weighted >= t_score:
                        final, src = fuzzy_weighted, "hybrid(fuzzy+tfidf)"
                    else:
                        final, src = t_score, "tfidf"
                elif f_score >= self.fuzzy_threshold:
                    final, src = round(0.90 * f_score, 4), "fuzzy_match"
                elif t_score >= self.tfidf_threshold:
                    final, src = t_score, "tfidf"
                elif r_score >= 0.45:
                    final, src = r_score, r_src
                else:
                    final, src = max(t_score, r_score), "tfidf" if t_score >= r_score else r_src

                if final > 0.0:
                    candidates.append(IntentCandidate(tag=tag, score=round(final, 4), source=src))

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates

    # ------------------------------------------------------------------
    # Response generation
    # ------------------------------------------------------------------

    def _format_reply(self, template: str, entities: dict[str, list[str]]) -> str:
        order_id = (
            entities.get("order_id", [None])[0]
            or self.slots.get("order_id")
            or "your order"
        )
        return template.format(company_name=self.company_name, order_id=order_id)

    def _choose_template(self, intent: dict[str, Any], entities: dict[str, list[str]]) -> str:
        if entities.get("order_id") and intent.get("responses_with_entity"):
            return self._rng.choice(intent["responses_with_entity"])
        return self._rng.choice(intent["responses"])

    def _min_threshold(self, mode: EngineMode) -> float:
        if mode == "rule":
            return 0.45
        if mode == "nlp":
            return self.tfidf_threshold
        return 0.30

    def get_response(self, user_message: str, mode: EngineMode | None = None) -> BotResponse:
        """Process one user message and return a structured BotResponse."""
        active_mode: EngineMode = mode or self.mode
        text = user_message.strip()

        if not text:
            return BotResponse(
                reply="It looks like your message was empty. How can I help you today?",
                intent="empty_input",
                confidence=0.0,
                method="guard",
                mode=active_mode,
                quick_replies=["Track my order", "Return policy", "Shipping info"],
                context_slots=dict(self.slots),
            )

        trace = self.preprocessor.process_with_trace(text)
        entities = extract_entities(text)
        sentiment = analyze_sentiment(text)

        # Persist extracted entities into session slots
        for key, vals in entities.items():
            if vals:
                self.slots[key] = vals[0]

        candidates = self._rank_candidates(trace, active_mode)
        top_matches = candidates[:3]
        threshold = self._min_threshold(active_mode)

        # Context slot-filling: user supplied requested order_id on the next turn
        if (
            active_mode == "hybrid"
            and self.pending_slot
            and self.pending_intent
            and self.pending_slot in entities
        ):
            intent_tag = self.pending_intent
            intent = self.intent_map[intent_tag]
            self.pending_slot = None
            self.pending_intent = None
            self.last_intent = intent_tag
            self.consecutive_fallbacks = 0
            reply = self._format_reply(self._choose_template(intent, entities), entities)
            self._record_turn(text, reply)
            return BotResponse(
                reply=reply,
                intent=intent_tag,
                confidence=0.95,
                method="context_slot_fill",
                mode=active_mode,
                top_matches=top_matches,
                entities=entities,
                sentiment=sentiment,
                quick_replies=intent.get("quick_replies", []),
                pipeline_trace=trace,
                context_slots=dict(self.slots),
            )

        matched_candidate: IntentCandidate | None = None
        if candidates and candidates[0].score >= threshold:
            matched_candidate = candidates[0]

        escalated = False
        if matched_candidate is not None:
            intent_tag = matched_candidate.tag
            intent = self.intent_map[intent_tag]
            self.last_intent = intent_tag
            self.consecutive_fallbacks = 0

            required_slot = intent.get("required_entity")
            if required_slot and required_slot not in entities:
                self.pending_slot = required_slot
                self.pending_intent = intent_tag
            else:
                self.pending_slot = None
                self.pending_intent = None

            reply = self._format_reply(self._choose_template(intent, entities), entities)
            quick_replies = list(intent.get("quick_replies", []))
            method = matched_candidate.source
            confidence = matched_candidate.score

            # Empathetic escalation note for strongly negative messages
            if sentiment.needs_escalation and intent_tag != "human_agent":
                escalated = True
                reply += (
                    "\n\n*I can tell this has been frustrating. "
                    "Would you like me to connect you directly to a human support agent?*"
                )
                if "Contact agent" not in quick_replies:
                    quick_replies.append("Contact agent")
        else:
            intent_tag = "fallback"
            confidence = candidates[0].score if candidates else 0.0
            method = "fallback"
            self.consecutive_fallbacks += 1

            if sentiment.needs_escalation or self.consecutive_fallbacks >= 2:
                escalated = True
                intent_tag = "escalation_offer"
                reply = (
                    "I want to make sure you get the right help! Since I couldn't fully "
                    "resolve your question, I can connect you to a live support agent "
                    "(Mon–Fri 8 AM–9 PM, Sat–Sun 10 AM–6 PM) or email **support@shopease.example**."
                )
                quick_replies = ["Contact agent", "Track my order", "Return policy"]
            else:
                reply = self._rng.choice(self.fallback_responses)
                quick_replies = ["Track my order", "Shipping info", "Return policy", "Contact agent"]

        self._record_turn(text, reply)
        return BotResponse(
            reply=reply,
            intent=intent_tag,
            confidence=confidence,
            method=method,
            mode=active_mode,
            top_matches=top_matches,
            entities=entities,
            sentiment=sentiment,
            quick_replies=quick_replies,
            pipeline_trace=trace,
            escalated=escalated,
            context_slots=dict(self.slots),
        )

    def _record_turn(self, user_text: str, bot_text: str) -> None:
        self.history.append({"user": user_text, "bot": bot_text})

    def get_stats(self) -> dict[str, Any]:
        """Return knowledge-base and NLP index metadata."""
        return {
            "company_name": self.company_name,
            "mode": self.mode,
            "num_intents": len(self.intents),
            "num_patterns": len(self._pattern_docs),
            "vocab_size": len(self._vectorizer.vocabulary_),
            "stemmer_backend": self.preprocessor.stemmer_backend,
            "turns": len(self.history),
            "active_slots": dict(self.slots),
        }

    def get_tfidf_top_terms(self, text: str, top_k: int = 8) -> list[tuple[str, float]]:
        """Expose top TF-IDF weights for an input query (great for learning NLP!)."""
        processed = self.preprocessor.process(text)
        if not processed.strip():
            return []
        vec = self._vectorizer.transform([processed]).toarray().ravel()
        nonzero = np.where(vec > 0)[0]
        if nonzero.size == 0:
            return []
        feature_names = self._vectorizer.get_feature_names_out()
        ranked = sorted(
            ((str(feature_names[i]), round(float(vec[i]), 4)) for i in nonzero),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return ranked[:top_k]

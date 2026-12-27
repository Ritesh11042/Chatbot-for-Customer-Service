"""Basic NLP preprocessing, entity extraction, and sentiment analysis.

Designed to be clear, educational, and reliable offline:
- Uses NLTK's PorterStemmer (algorithmic, requires no downloads) when installed.
- Uses NLTK's WordNetLemmatizer / stopwords / punkt only if already present locally,
  with clean built-in fallbacks so the chatbot never blocks on network downloads.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import re
from typing import Any

# Optional NLTK integration (graceful offline fallback)
try:
    import nltk  # type: ignore
    from nltk.stem import PorterStemmer  # type: ignore

    _PORTER: PorterStemmer | None = PorterStemmer()
    _NLTK_AVAILABLE = True
except Exception:  # pragma: no cover - fallback when nltk isn't installed
    nltk = None  # type: ignore
    _PORTER = None
    _NLTK_AVAILABLE = False

CONTRACTIONS: dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "couldn't": "could not",
    "wouldn't": "would not",
    "shouldn't": "should not",
    "i'm": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "where's": "where is",
    "when's": "when is",
    "who's": "who is",
    "how's": "how is",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "let's": "let us",
}

# Built-in English stopwords (intentionally excludes negation terms like
# 'not', 'no', 'never', 'cannot' so intent and sentiment keep their meaning).
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more",
        "my", "myself", "of", "on", "once", "only", "or", "other", "our", "ours",
        "ourselves", "out", "over", "own", "same", "she", "should", "so", "some",
        "such", "than", "that", "the", "their", "theirs", "them", "themselves",
        "then", "there", "these", "they", "this", "those", "through", "to", "too",
        "under", "until", "up", "very", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "whom", "why", "will", "with", "would", "you",
        "your", "yours", "yourself", "yourselves", "please", "kindly", "also",
    }
)

NEGATION_WORDS: frozenset[str] = frozenset(
    {"not", "no", "never", "cannot", "hardly", "barely", "without", "none"}
)

POSITIVE_WORDS: frozenset[str] = frozenset(
    {
        "good", "great", "awesome", "amazing", "excellent", "helpful", "thanks",
        "thank", "happy", "love", "fast", "quick", "easy", "perfect", "wonderful",
        "resolved", "appreciate", "nice", "smooth", "satisfied", "polite",
    }
)

NEGATIVE_WORDS: frozenset[str] = frozenset(
    {
        "bad", "worst", "terrible", "horrible", "awful", "angry", "upset", "frustrated",
        "disappointed", "broken", "damaged", "defective", "late", "delayed", "lost",
        "missing", "stolen", "scam", "fraud", "useless", "rude", "slow", "failed",
        "error", "problem", "issue", "stuck", "unacceptable", "wrong", "never",
    }
)

ESCALATION_TRIGGERS: tuple[str, ...] = (
    "speak to a manager",
    "talk to a human",
    "supervisor",
    "lawsuit",
    "chargeback",
    "scam",
    "fraud",
    "worst service",
    "unacceptable",
)

# Entity extraction regex patterns
_ORDER_ID_RE = re.compile(r"\b(?:ORD[-\s]?\d{4,10}|#\d{5,10})\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
_AMOUNT_RE = re.compile(r"(?:\$|USD\s?|INR\s?|₹)\s?\d+(?:,\d{3})*(?:\.\d{1,2})?", re.IGNORECASE)
_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _fallback_stem(token: str) -> str:
    """Minimal suffix-stripping stemmer used only if NLTK is unavailable."""
    if len(token) <= 3:
        return token
    for suffix in ("ingly", "edly", "ing", "ed", "ies", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            if suffix == "ies":
                return token[:-3] + "y"
            return token[: -len(suffix)]
    return token


def _try_load_nltk_stopwords() -> frozenset[str] | None:
    if not _NLTK_AVAILABLE:
        return None
    try:
        nltk.data.find("corpora/stopwords")
        words = set(nltk.corpus.stopwords.words("english"))
        return frozenset(words - NEGATION_WORDS)
    except LookupError:
        return None


def _try_load_wordnet_lemmatizer() -> Any | None:
    if not _NLTK_AVAILABLE:
        return None
    try:
        nltk.data.find("corpora/wordnet")
        from nltk.stem import WordNetLemmatizer  # type: ignore

        return WordNetLemmatizer()
    except LookupError:
        return None


@dataclass
class PreprocessTrace:
    """Step-by-step output of the NLP preprocessing pipeline."""

    original: str
    normalized: str
    tokens: list[str]
    filtered_tokens: list[str]
    stemmed_tokens: list[str]
    processed_text: str
    stemmer_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SentimentResult:
    """Result of lightweight rule-based sentiment analysis."""

    score: float
    label: str
    positive_hits: list[str]
    negative_hits: list[str]
    needs_escalation: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NLPPreprocessor:
    """Reusable NLP text preprocessor with full step-by-step inspection."""

    def __init__(self, use_lemmatizer: bool = True, remove_stopwords: bool = True) -> None:
        self.remove_stopwords = remove_stopwords
        nltk_sw = _try_load_nltk_stopwords()
        self.stopwords: frozenset[str] = (
            DEFAULT_STOPWORDS | nltk_sw if nltk_sw is not None else DEFAULT_STOPWORDS
        )
        self.stopwords = frozenset(self.stopwords - NEGATION_WORDS)

        self._lemmatizer = _try_load_wordnet_lemmatizer() if use_lemmatizer else None
        if self._lemmatizer is not None:
            self.stemmer_backend = "NLTK WordNetLemmatizer"
        elif _PORTER is not None:
            self.stemmer_backend = "NLTK PorterStemmer"
        else:
            self.stemmer_backend = "Built-in Suffix Stemmer"

    def normalize(self, text: str) -> str:
        """Lowercase, expand common contractions, and collapse whitespace."""
        cleaned = text.strip().lower().replace("’", "'")
        cleaned = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0).lower()], cleaned)
        cleaned = re.sub(r"[^a-z0-9\s@._+-]", " ", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    def tokenize(self, text: str) -> list[str]:
        """Split normalized text into alphanumeric word tokens."""
        return _TOKEN_RE.findall(text)

    def normalize_token(self, token: str) -> str:
        """Reduce a token to its base form via lemmatization or stemming."""
        if self._lemmatizer is not None:
            return self._lemmatizer.lemmatize(token)
        if _PORTER is not None:
            return _PORTER.stem(token)
        return _fallback_stem(token)

    def process_with_trace(self, text: str) -> PreprocessTrace:
        """Run the full pipeline and return every intermediate step."""
        normalized = self.normalize(text)
        tokens = self.tokenize(normalized)
        if self.remove_stopwords:
            filtered = [tok for tok in tokens if tok not in self.stopwords]
            # Preserve tokens if stopword removal wipes out very short inputs like "who are you"
            if not filtered:
                filtered = list(tokens)
        else:
            filtered = list(tokens)

        stemmed = [self.normalize_token(tok) for tok in filtered]
        return PreprocessTrace(
            original=text,
            normalized=normalized,
            tokens=tokens,
            filtered_tokens=filtered,
            stemmed_tokens=stemmed,
            processed_text=" ".join(stemmed),
            stemmer_backend=self.stemmer_backend,
        )

    def process(self, text: str) -> str:
        """Return only the final preprocessed text string."""
        return self.process_with_trace(text).processed_text


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract structured customer-service entities using regex patterns."""
    entities: dict[str, list[str]] = {}

    order_ids = []
    for match in _ORDER_ID_RE.findall(text):
        normalized = match.upper().replace(" ", "-")
        if normalized.startswith("ORD") and not normalized.startswith("ORD-"):
            normalized = "ORD-" + normalized[3:]
        if normalized not in order_ids:
            order_ids.append(normalized)
    if order_ids:
        entities["order_id"] = order_ids

    emails = list(dict.fromkeys(_EMAIL_RE.findall(text)))
    if emails:
        entities["email"] = emails

    phones = list(dict.fromkeys(p.strip() for p in _PHONE_RE.findall(text)))
    if phones:
        entities["phone"] = phones

    amounts = list(dict.fromkeys(a.strip() for a in _AMOUNT_RE.findall(text)))
    if amounts:
        entities["amount"] = amounts

    return entities


def analyze_sentiment(text: str) -> SentimentResult:
    """Compute lexicon-based sentiment with simple negation handling."""
    lower = text.lower().replace("’", "'")
    lower = _CONTRACTION_RE.sub(lambda m: CONTRACTIONS[m.group(0).lower()], lower)
    tokens = _TOKEN_RE.findall(lower)

    pos_hits: list[str] = []
    neg_hits: list[str] = []
    score_sum = 0.0

    for idx, tok in enumerate(tokens):
        negated = idx > 0 and tokens[idx - 1] in NEGATION_WORDS
        if tok in POSITIVE_WORDS:
            if negated:
                neg_hits.append(f"not {tok}")
                score_sum -= 1.0
            else:
                pos_hits.append(tok)
                score_sum += 1.0
        elif tok in NEGATIVE_WORDS:
            if negated:
                pos_hits.append(f"not {tok}")
                score_sum += 0.5
            else:
                neg_hits.append(tok)
                score_sum -= 1.0

    total_hits = len(pos_hits) + len(neg_hits)
    score = round(score_sum / total_hits, 2) if total_hits else 0.0
    score = max(-1.0, min(1.0, score))

    if score >= 0.25:
        label = "positive"
    elif score <= -0.25:
        label = "negative"
    else:
        label = "neutral"

    trigger_hit = any(phrase in lower for phrase in ESCALATION_TRIGGERS)
    needs_escalation = trigger_hit or (score <= -0.6 and len(neg_hits) >= 2)

    return SentimentResult(
        score=score,
        label=label,
        positive_hits=pos_hits,
        negative_hits=neg_hits,
        needs_escalation=needs_escalation,
    )

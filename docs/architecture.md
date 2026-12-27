# Architecture & NLP Pipeline

This document summarizes how the **Customer Service Chatbot** processes user input and chooses responses.

## Pipeline Overview

```mermaid
flowchart LR
    U["User Message"] --> N["Normalize & Expand Contractions"]
    N --> T["Tokenize & Stopword Filter\n(keeps negations)"]
    T --> S["Stemming / Lemmatization\n(PorterStemmer / WordNet)"]
    N --> E["Entity Extraction\n(order ID, email, phone, amount)"]
    N --> SA["Sentiment & Escalation\n(lexicon + negation window)"]
    S --> M{"Engine Mode"}
    M -->|rule| R["Regex + Keyword Overlap"]
    M -->|nlp| TF["TF-IDF (1-2 grams) +\nCosine Similarity"]
    M -->|hybrid| H["Exact/Regex + TF-IDF +\nFuzzy SequenceMatcher"]
    R --> C["Context / Slot Filling\n& Confidence Threshold"]
    TF --> C
    H --> C
    E --> C
    SA --> C
    C --> B["Structured BotResponse\n(reply + trace + quick replies)"]
```

## Key Design Concepts

1. **Preprocessing (`chatbot/nlp.py`)**:
   - Normalizes case and expands contractions (`can't` → `cannot`, `where's` → `where is`).
   - Removes common English stopwords while keeping negation words (`not`, `no`, `never`, `cannot`).
   - Applies NLTK `PorterStemmer` (or `WordNetLemmatizer` if `wordnet` is locally installed; falls back cleanly to a built-in suffix stemmer offline).
2. **Entity Extraction**:
   - Regex extractors capture `order_id` (`ORD-10245`, `#123456`), `email`, `phone`, and `amount`.
   - Captured entities are stored in session `slots` for follow-up turns.
3. **Sentiment & Escalation**:
   - Lexicon-based scorer with a 1-token negation window.
   - Strong negative sentiment or explicit escalation phrases append a human-handoff prompt.
4. **Hybrid Intent Matching (`chatbot/engine.py`)**:
   - **Rule mode**: Deterministic exact/regex rules and stemmed keyword overlap.
   - **NLP mode**: Sublinear word `(1, 2)`-gram TF-IDF vectorization with cosine similarity.
   - **Hybrid mode**: Combines rules, TF-IDF, and fuzzy matching (`difflib.SequenceMatcher`) to stay accurate on paraphrases *and* small typos.
5. **Multi-Turn Context**:
   - When an intent defines a `required_entity` (e.g., `order_status` → `order_id`), the bot sets `pending_slot` so a bare reply like `ORD-10245` completes the previous question.
   - After two consecutive fallbacks, the bot proactively offers a human agent.

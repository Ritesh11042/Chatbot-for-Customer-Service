# Chatbot for Customer Service

A clean, educational **rule-based and simple NLP-based customer service chatbot** built in Python. It lets you compare deterministic rule matching, TF-IDF cosine similarity, and a hybrid engine side by side—making it ideal for learning basic NLP techniques and chatbot design.

## Features

- **Three switchable matching modes**
  - `rule` — Exact match, regex rules, and stemmed keyword overlap
  - `nlp` — Word `(1, 2)`-gram **TF-IDF vectorization + cosine similarity**
  - `hybrid` *(default)* — Combines rules, TF-IDF, fuzzy typo matching (`difflib`), and conversation context
- **Full NLP preprocessing pipeline (offline-friendly)**
  - Lowercasing & contraction expansion (`can't` → `cannot`)
  - Regex tokenization
  - Stopword removal that preserves negations (`not`, `no`, `never`, `cannot`)
  - Stemming via NLTK `PorterStemmer` (auto-upgrades to `WordNetLemmatizer` if `wordnet` is downloaded; includes a pure-Python fallback)
- **Entity extraction**: Order IDs (`ORD-10245`), emails, phone numbers, and dollar/currency amounts
- **Rule-based sentiment & escalation detection**: Flags frustrated messages and offers human handoff
- **Multi-turn slot filling**: Remembers `pending_slot` (e.g., asking for an order ID and handling `"ORD-10245"` on the next turn)
- **Two interfaces**:
  - Interactive **CLI** (`app_cli.py`) with `/debug`, `/mode`, `/stats`, `/eval`, `/reset`
  - **Streamlit Web UI** (`app_web.py`) with a live **NLP Pipeline Inspector**, quick-reply buttons, mode benchmark, and intents explorer
- **Built-in evaluation suite** (`chatbot/evaluation.py`) comparing all three modes on 30 unseen queries (including typos and out-of-scope questions)

## Project Structure

```text
Chatbot for Customer Service/
├── app_cli.py              # Interactive terminal chatbot
├── app_web.py              # Streamlit web app with NLP inspector
├── chatbot/
│   ├── __init__.py
│   ├── nlp.py              # Preprocessing, entity extraction, sentiment analysis
│   ├── engine.py           # Rule, TF-IDF, and Hybrid engine + context/slot tracking
│   └── evaluation.py       # Benchmark script comparing rule vs nlp vs hybrid
├── data/
│   └── intents.json        # 16 customer service intents, patterns, rules, responses
├── docs/
│   └── architecture.md     # Pipeline diagram and design notes
├── tests/
│   └── test_chatbot.py     # Unit tests (unittest)
└── requirements.txt
```

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional)* Download NLTK WordNet/stopwords for lemmatization and extended stopwords:
   ```bash
   python -m nltk.downloader stopwords wordnet
   ```
   The chatbot works completely offline even without downloading any NLTK corpora.

2. **Run the CLI chatbot**
   ```bash
   python app_cli.py
   ```
   Useful commands inside the CLI: `/debug`, `/mode rule|nlp|hybrid`, `/eval`, `/stats`, `/reset`, `/quit`.

3. **Run the Streamlit Web UI**
   ```bash
   streamlit run app_web.py
   ```

4. **Run the mode benchmark**
   ```bash
   python -m chatbot.evaluation
   ```

5. **Run unit tests**
   ```bash
   python -m unittest discover -s tests -v
   ```

## Benchmark Results

Measured on 30 unseen test queries (including paraphrases, small typos, and out-of-scope prompts) via `python -m chatbot.evaluation`:

| Mode | Overall | In-Scope | Fallback |
| --- | ---: | ---: | ---: |
| `NLP` (TF-IDF Cosine Similarity) | 24/30 (80.0%) | 78.6% | 100.0% |
| `RULE` (Regex + Keywords) | 27/30 (90.0%) | 89.3% | 100.0% |
| `HYBRID` (Rules + TF-IDF + Fuzzy) | **29/30 (96.7%)** | **96.4%** | **100.0%** |

## Example Intents Covered

`greeting`, `goodbye`, `thanks`, `order_status`, `shipping_info`, `delayed_delivery`, `returns_policy`, `refund_status`, `cancel_order`, `payment_methods`, `promo_discount`, `account_help`, `business_hours`, `human_agent`, `product_inquiry`, `bot_identity` — plus graceful fallback and human escalation.

> **Note:** Order lookups, contact details, and promo codes (e.g., `ORD-10245`, `WELCOME10`, `support@shopease.example`) are mock/demo data for educational use.

## License

MIT — feel free to use and adapt for learning or portfolio projects.

# Precedent retrieval + verified extraction (RAG layer)

Adds to the existing classifiers: given a factual narrative (or a full decision), the
analyzer returns the TF-IDF outcome prediction, the A-M guideline prediction, the most
similar historical cases with matching passages, and LLM-extracted disqualifiers and
mitigators whose quotes are checked against the input text.

## Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt -r requirements-rag.txt
git clone https://github.com/TeneikaAskew/doha.git ../doha   # sibling folder
python -m src.data_loader            # builds data/processed/all_cases.parquet
python -m src.train_outcome
python -m src.train_guidelines
python -m src.rag_index --n-cases 6000     # embeds train/validation chunks
export LLM_API_KEY="..."             # free Gemini key: https://aistudio.google.com/apikey
streamlit run app.py
```

Other free providers (same `LLM_*` variables):

| Provider | LLM_BASE_URL | LLM_MODEL (example) |
|---|---|---|
| Gemini (default) | https://generativelanguage.googleapis.com/v1beta/openai/ | gemini-flash-latest |
| Groq | https://api.groq.com/openai/v1 | llama-3.3-70b-versatile |
| Ollama (local) | http://localhost:11434/v1 (LLM_API_KEY=ollama) | llama3.1 |

Model names change; if one is rejected, check the provider's docs. Without a key the app
still works and skips LLM extraction.

## Design

- **Leakage control.** Index cases come from the outcome classifier's own pipeline
  (`prepare_cases` + `split_cases`, seed 42): hearings only, Findings of Fact only,
  explicit verdict sentences removed. Only train/validation groups are indexed, test
  cases are never retrievable.
- **Chunking.** Whole sentences packed to about 900 characters.
- **Scoring.** A precedent's score is the mean, over the query's chunks, of its best
  chunk similarity (MiniLM embeddings, cosine). Similar on several parts beats similar on one.
- **Precedent vote.** Softmax-weighted (temperature 0.05) share of GRANTED/DENIED among
  neighbors, plus weighted guideline-letter support from their Formal Findings.
- **Verified quotes.** The LLM must copy a verbatim span; `find_span` checks it
  (case/whitespace/curly-quote folding). Unverified items are flagged in the UI and JSON.
  AG paragraph numbers come from the model's memory and are not verified.

## Commands

```bash
python -m src.analyze --input facts.txt --output result.json    # add --no-llm to skip the LLM
python -m src.analyze --input decision.txt --input-kind decision
python -m src.eval_retrieval --n 300 --k 8     # writes outputs/rag/retrieval_report.md
python -m pytest -q tests/test_rag.py
```

## Limits

Targets are stored historical labels, not true eligibility; fact sections are written after
adjudication; the index holds a sample of the corpus (`--n-cases`); probabilities are not
calibrated. Use fictional or redacted cases only.

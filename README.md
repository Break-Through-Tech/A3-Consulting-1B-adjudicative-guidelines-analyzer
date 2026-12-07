# A3 Consulting 1B: Adjudicative Guidelines Analyzer

An educational NLP and LLM research prototype for exploring public Defense Office of Hearings and Appeals (DOHA) security-clearance decisions. Built for A3 Consulting LLC through Break Through Tech AI Studio, Fall 2026.

The repository combines historical outcome prediction, multi-label guideline classification, similar-case retrieval, and evidence extraction in a command-line analyzer and Streamlit demo. Outputs support human review; they are not clearance determinations or legal advice.

## Our team

| Team member | School |
|---|---|
| Elesha Adams | Baruch College |
| Izzy Mbatai | WashU in St. Louis |
| Johanna Harris | University of Florida |
| Adhyann Singal | UMass Amherst |
| Abdul Ahad | University of Southern Mississippi |

## What is implemented

- **Outcome classifier:** TF-IDF and Logistic Regression predict the stored `GRANTED` or `DENIED` hearing outcome.
- **Guideline classifier:** independent Logistic Regression models predict recorded guideline letters A-M, with thresholds selected on validation data where enough examples exist.
- **Precedent retrieval:** MiniLM embeddings match factual passages against a sampled index of historical hearings and produce weighted outcome votes and guideline support.
- **Optional LLM extraction:** an OpenAI-compatible provider extracts disqualifiers and mitigators. Quotes are checked against the supplied facts with case, whitespace, and punctuation normalization. Adjudicative Guideline (AG) paragraph references and explanations are not verified.
- **Demo and utilities:** Streamlit accepts pasted facts or PDF/TXT decisions and exports JSON; separate scripts handle data loading, EDA, PDF extraction, and evaluation.

## Quick start

Run commands from this repository's root. [Local setup](LOCAL_SETUP.md) records a verified Python 3.13 environment; the lock file captures that environment's exact package versions and may require a compatible platform.

### 1. Clone the project and data repositories

```bash
git clone https://github.com/Break-Through-Tech/A3-Consulting-1B-adjudicative-guidelines-analyzer.git
git clone https://github.com/TeneikaAskew/doha.git
cd A3-Consulting-1B-adjudicative-guidelines-analyzer
```

The default data layout is:

```text
<parent>/
  A3-Consulting-1B-adjudicative-guidelines-analyzer/
  doha/
    doha_parsed_cases/
      all_cases_1.parquet
      all_cases_2.parquet
```

The supplied shards are sufficient; scraping and downloading PDFs are unnecessary. For another location, set `DOHA_RAW_DIR` to the directory containing the shards:

```powershell
# Windows PowerShell
$env:DOHA_RAW_DIR = 'C:\path\to\doha_parsed_cases'
```

```bash
# macOS / Linux
export DOHA_RAW_DIR="/path/to/doha_parsed_cases"
```

### 2. Create an environment

```bash
python -m venv .venv
```

Activate it using the command for your shell:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the core dependencies, then the demo/retrieval dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-rag.txt
```

For development and notebooks, also install `requirements-dev.txt`. That file does not include the RAG layer's `openai` client, so retain the RAG installation above for the integrated analyzer.

### 3. Build local artifacts and launch the demo

```bash
python -m src.data_loader
python -m src.train_outcome
python -m src.train_guidelines
python -m src.rag_index --n-cases 6000
python -m streamlit run app.py
```

The first embedding run may download `sentence-transformers/all-MiniLM-L6-v2`. The index samples up to 6,000 cases from the outcome pipeline's training/validation groups; its test groups are excluded. Model binaries and the index are generated locally, rather than included in the checkout.

The app runs without an LLM API key and skips extraction. To enable extraction, set `LLM_API_KEY` in the launching shell. `LLM_BASE_URL` and `LLM_MODEL` optionally select another OpenAI-compatible endpoint and model. See [the configuration code](src/llm_extract.py) for current defaults and [RAG.md](RAG.md) for the retrieval design. These variables belong to this app; the sibling DOHA reference demo has separate configuration.

Use fictional or redacted inputs. Enabling a remote LLM sends factual text and precedent context to the configured provider. Keep credentials out of Git. Downloaded analysis JSON includes the input facts and retrieved passages.

## Command-line workflows

Use a UTF-8 factual narrative of at least 200 characters:

```bash
python -m src.predict_outcome --input facts.txt
python -m src.predict_guidelines --input facts.txt
python -m src.analyze --input facts.txt --output result.json --no-llm
```

For a full parsed decision, add `--input-kind decision`. Extraction requires a recognized, bounded Findings of Fact section; unsupported documents are rejected rather than analyzed as full text. The CLI reads text files; PDF upload is available in the Streamlit app. Remove `--no-llm` to enable configured LLM extraction.

Run supporting workflows with:

```bash
# Preserve committed EDA reports by writing a separate local copy.
python eda/run_eda.py --output-dir data/processed/eda-local

# Extract the bundled sample PDF and summarize its metadata/text.
python -m src.pdf_extractor

# Evaluate retrieval against a sample of held-out outcome test hearings.
python -m src.eval_retrieval --n 300 --k 8

# Run the existing test suite (requires requirements-dev.txt).
python -m pytest -q
```

Training and retrieval evaluation write aggregate reports under `outputs/` by default. Review generated changes before committing. Only load trusted local joblib model files.

## Data and evaluation

The committed [EDA overview](outputs/eda/dataset_overview.json) records **33,610 source rows**, with 18 raw fields plus the loader's `row_id` and `source_shard`. This is the measured shard population, distinct from the approximate archive size in the original project brief. See [data/README.md](data/README.md) for the schema and data quirks.

Both classifiers use bounded Findings of Fact, filter explicit verdict sentences, and group related case numbers and exact text matches before splitting. Their eligible populations differ, so each classifier has its own approximately 64/16/20 train/validation/test split. TF-IDF is fitted on training text only. The older `data_split.ipynb` uses exploratory row splits and is not the classifier evaluation split.

The following are saved results from the committed reports, not a new training run:

| Component | Evaluation population | Saved result | Report |
|---|---|---|---|
| Outcome classifier | 4,723 held-out hearings | Accuracy 0.8236; macro F1 0.8164; majority accuracy 0.6269 | [Outcome evaluation](outputs/classifier/report.md) |
| Guideline classifier | 3,837 held-out hearings | Micro F1 0.896; exact set match 0.746; majority micro F1 0.479 | [Guideline evaluation](outputs/guidelines/report.md) |
| Precedent outcome vote | 300 sampled outcome test hearings, k = 8 | Accuracy 0.727; macro F1 0.673; majority accuracy 0.637 | [Retrieval evaluation](outputs/rag/retrieval_report.md) |

Retrieval outcome agreement is a proxy, not a manually judged relevance evaluation. Quote matching establishes that a span occurs in the input; it does not establish that the interpretation or AG reference is correct.

These experiments predict historical stored labels, which have not been independently verified. Facts were written after adjudication and may retain retrospective signals. Strict filtering excludes many documents, and unknown relationships or near-duplicates may remain. The splits do not establish future-year performance, fairness, or applicability to new clearance applications. Scores are uncalibrated. Rare guideline results are especially uncertain: the guideline test set has no positive A cases and only five positive L cases.

## Repository guide

| Path | Purpose |
|---|---|
| `app.py` | Integrated Streamlit demo |
| `src/data_loader.py` | Merge source shards and manage the local cache |
| `src/outcome_data.py`, `src/guideline_data.py` | Input filtering, label extraction, grouping, and splits |
| `src/train_*.py`, `src/predict_*.py` | Train and run the two classifiers |
| `src/rag_index.py`, `src/precedents.py` | Build the embedding index and retrieve matching passages |
| `src/analyze.py`, `src/llm_extract.py` | Combine predictions, retrieval, and optional evidence extraction |
| `src/pdf_extractor.py`, `src/extraction_summary.py` | Local PDF extraction and summaries |
| `src/eval_retrieval.py` | Evaluate retrieval-derived predictions |
| `eda/` | EDA analysis, tables, charts, and report generation |
| `notebooks/` | Data inspection and outcome baseline walkthrough |
| `data_split.ipynb`, `feature_extraction.py`, `Prompt_template_EDA_Evaluation.ipynb` | Exploratory splitting, keyword heuristics, and prompt experiments |
| `tests/` | Existing classifier and retrieval/extraction tests |
| `outputs/` | Committed reports, metrics, and visualizations |
| `data/processed/` | Ignored local cache, models, manifests, predictions, and retrieval index |
| `rag_addon.zip` | Bundled archive; runnable RAG modules are under `src/` |

Start with [LOCAL_SETUP.md](LOCAL_SETUP.md) for environment details, [CLASSIFIER.md](CLASSIFIER.md) for outcome modeling, [GUIDELINES.md](GUIDELINES.md) for both classifiers, and [RAG.md](RAG.md) for retrieval and extraction. The [project brief](Challenge-Project-Overview.md) and [fellow onboarding guide](Getting-Started-for-Fellows.md) provide program context; use the commands above for this 1B implementation.

## Remaining research work

- Manually audit source labels, factual section boundaries, model errors, and extraction interpretations.
- Evaluate retrieval relevance and AG references against human-reviewed annotations.
- Assess temporal generalization, near-duplicates, calibration, and fairness before making broader performance claims.
- Improve rare-guideline coverage with representative, independently reviewed examples.

## License

No license file is currently included in this repository. Confirm reuse permissions with the project owners; dataset and upstream tooling permissions must be considered separately.

# FActScore -- Factuality Evaluation for Financial Report Generation

Adapted from [FActScore (Min et al., 2023)](https://github.com/shmsw25/FActScore) for
evaluating the factual accuracy of LLM-generated financial market reports. This module
decomposes generated text into atomic facts, retrieves supporting evidence from a
domain-specific knowledge base, and scores each fact as supported or unsupported.

## Architecture

```
                        ┌──────────────────────┐
                        │     FactScorer       │
                        │  (factscorer.py)     │
                        └───┬──────────┬───────┘
                            │          │
              ┌─────────────▼──┐  ┌────▼──────────────┐
              │ AtomicFact     │  │  Verdict LM        │
              │ Generator      │  │  (True / False)    │
              │ (atomic_facts) │  │                    │
              └───────┬────────┘  └────┬───────────────┘
                      │               │
                      ▼               ▼
              ┌───────────────────────────────┐
              │       OpenRouterModel         │
              │  (openai_lm.py via httpx)     │
              └───────────────────────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │     OpenRouter API             │
              │ /v1/chat/completions           │
              └───────────────────────────────┘

              ┌───────────────────────────────┐
              │      Retrieval                │
              │  (retrieval.py)               │
              │  DocDB / VectorDB / BM25      │
              └───────────────────────────────┘
```

## Scoring Pipeline

1. **Atomic fact decomposition** -- `AtomicFactGenerator` breaks each generated report
   into fine-grained, independently verifiable statements (e.g. "The S&P 500 closed at
   3839.5"). Uses few-shot prompting with BM25-selected demo examples.

2. **Evidence retrieval** -- `Retrieval` fetches relevant passages from a financial
   Wikipedia knowledge base. Supports BM25, sentence-embedding, and ChromaDB vector
   retrieval backends.

3. **Verdict generation** -- For each atomic fact, `FactScorer` builds a prompt
   containing the verification context (the original table data) and retrieved passages,
   then asks the LM: *"<fact> True or False?"*. The response is parsed to produce a
   binary `is_supported` label.

4. **Aggregation** -- Per-report scores are the fraction of supported facts, optionally
   with a length penalty controlled by `gamma` (default 10).

## File Reference

### Core scoring (`factscore/`)

| File | Purpose |
|---|---|
| `factscorer.py` | Top-level orchestrator. Wires atomic-fact decomposition, retrieval, and LM-based verdict generation into a single `get_score()` call. |
| `atomic_facts.py` | `AtomicFactGenerator` -- decomposes text into atomic facts using few-shot prompting and BM25 demo selection. |
| `openai_lm.py` | `OpenRouterModel(LM)` -- calls the OpenRouter chat-completions API with exponential-backoff retries. Drop-in replacement for the original Azure OpenAI wrapper. Also exports `OpenAIModel` as a backward-compatible alias. |
| `lm.py` | Abstract `LM` base class. Defines the `generate()` / `_generate()` contract and cache scaffolding shared by all LM backends. |
| `clm.py` | `CLM(LM)` -- local causal LM backend (Llama-based) using HuggingFace Transformers. Returns first-token logits for logit-based True/False scoring. |
| `npm.py` | `NPM(LM)` -- Nonparametric Masked Language Model for token-level fact verification using passage-grounded masked prediction. |
| `retrieval.py` | `Retrieval` -- unified passage retrieval supporting BM25, embedding similarity, and vector DB methods. Delegates to `DocDB` or `VectorDB`. |
| `document_store.py` | `DocDB` (SQLite-backed) and `VectorDB` (ChromaDB-backed) document stores built from extracted Wikipedia content. |
| `abstain_detection.py` | Heuristic detectors for abstained responses (e.g. "I could not find any information"). |
| `finance_wiki_rag.py` | `FinanceWikiRAG` -- standalone RAG system over the financial Wikipedia corpus using LangChain + ChromaDB. |
| `download_data.py` | Helper to download demo files, Wikipedia DB, and optionally recover Instruct-Llama weights. |
| `utils.py` | GPU utilities -- Int8 quantization helpers for loading large models on consumer GPUs. |
| `__init__.py` | Empty package init. |

### Technical analysis (top-level `factscore/`)

| File | Purpose |
|---|---|
| `technical_analysis.py` | `TechnicalAnalyzer` -- computes standard technical indicators (SMA, EMA, MACD, RSI, Bollinger Bands, ATR, support/resistance, etc.) from OHLCV data using the `ta` library. Generates `TechnicalInsight` objects for each signal. |
| `technical_insights.py` | Dataclass hierarchy for structured technical insights (`SMAInsight`, `MACDInsight`, `RSIInsight`, `BollingerBandInsight`, `HighLowInsight`, `ReturnInsight`, etc.) with signal-strength and historical-confidence scoring. |

## Configuration

### Environment variables

The LM backend reads from `.env` (via `python-dotenv`):

```
OPENROUTER_API_KEY=sk-or-...
```

Any model available on [OpenRouter](https://openrouter.ai/models) can be used.
The model identifier is passed as `model_name` to `OpenRouterModel` (e.g.
`openai/gpt-4o-mini`, `google/gemma-3-27b-it`).

### Key parameters

| Parameter | Default | Description |
|---|---|---|
| `model_name` (FactScorer) | `"retrieval+ChatGPT"` | Format: `retrieval+<openrouter-model-id>`. The part after `+` is the model sent to OpenRouter. |
| `model_name` (AtomicFactGenerator) | `"openai/gpt-4o-mini"` | OpenRouter model used for atomic-fact decomposition. |
| `gamma` | `10` | Length-penalty threshold. Reports with fewer than `gamma` atomic facts get an exponential penalty. |
| `knowledge_source` | `"enwiki-financial_markets-20250319"` | Name of the registered knowledge base for retrieval. |

## Usage

### Programmatic

```python
from factscore.factscorer import FactScorer

fs = FactScorer(
    model_name="retrieval+openai/gpt-4o-mini",
    data_dir=".cache/factscore",
    cache_dir=".cache/factscore",
)

fs.register_knowledge_source(
    "enwiki-financial_markets-20250319",
    wiki_content_dir="finance_wiki_content",
    doc_db_path="finance_wiki.sqlite",
)

result = fs.get_score(
    generations=["The S&P 500 rose 0.27% to close at 3839.5 ..."],
    generation_ids=["example_0"],
    topics=[None],
    verification_context_list=["<linearized table data>"],
    knowledge_source="enwiki-financial_markets-20250319",
    retrieval_method="bm25",
    doc_db_path="finance_wiki.sqlite",
    wiki_content_dir="finance_wiki_content",
    gamma=10,
    verbose=True,
)

print(f"FActScore: {result['score']:.1%}")
print(f"Avg atomic facts per response: {result['num_facts_per_response']:.1f}")
```

### Command line

```bash
python -m factscore.factscorer \
    --input_path data/labeled/predictions.jsonl \
    --model_name "retrieval+openai/gpt-4o-mini" \
    --gamma 10 \
    --cache_dir .cache/factscore \
    --verbose
```

Input JSONL format (one object per line):

```json
{"topic": "optional topic string", "output": "generated report text ..."}
```

## LM Backends

| Backend | Class | When to use |
|---|---|---|
| **OpenRouter** | `OpenRouterModel` | Default. Works with any OpenRouter-hosted model. Requires `OPENROUTER_API_KEY`. |
| **Local Llama** | `CLM` | For logit-based scoring with a local Llama checkpoint. Requires GPU + model weights in `model_dir`. |
| **NPM** | `NPM` | Nonparametric masked-LM verification. Requires RoBERTa weights + `roberta_stopwords.txt`. |

## Retrieval Backends

| Method | Class | Storage |
|---|---|---|
| **BM25** | `DocDB` with BM25 | SQLite `.sqlite` file |
| **Embedding** | `DocDB` with sentence-transformers | SQLite + in-memory embeddings |
| **Vector DB** | `VectorDB` via ChromaDB | Persistent ChromaDB directory |

## Caching

FActScore caches intermediate results to avoid redundant API calls:

- **Atomic facts**: `<cache_dir>/atomic_facts-<model_name>.json`
- **Verdict decisions**: `<cache_dir>/decision_cache-<model_name>.json`
- **Retrieval results**: `<cache_dir>/retrieval-<knowledge_source>.json`
- **Embedding cache**: `<cache_dir>/retrieval-<knowledge_source>.pkl`

Delete these files to force re-computation.

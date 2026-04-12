# CS4248 DataTales Project

This repository contains the code for our CS4248 project on market report generation from structured financial tables using the [DataTales](https://github.com/yajingyang/DataTales/) dataset.

The project goal is to build, compare, and evaluate prompting-focused approaches for this task in one codebase. That includes the current zero-shot baseline as well as later experiments such as few-shot prompting, retrieval-augmented generation, alternate prompt designs, model comparisons, and stronger evaluation methods. For non-prompting components such as table linearization and evaluation, the project uses straightforward off-the-shelf methods unless there is a specific reason to change them.

The current default experiment is a zero-shot run using Gemma 3 27B Instruct through OpenRouter.

The codebase is intentionally kept simple: dataset loading, table linearization, prompting, inference, and evaluation are separated into a small number of modules so experiments can be added without restructuring the repository.

## Repository Structure

```text
.
├── configs/          # experiment configs
├── docs/             # short project notes
├── external/         # external dependencies, including DataTales
├── outputs/runs/     # saved run artifacts
├── scripts/          # CLI entry points
├── src/              # dataset, prompting, inference, evaluation
```

Main modules:

- `src/dataset.py`: loads prepared pairs for experiments
- `src/linearize.py`: converts table rows into prompt input
- `src/prompts.py`: prompt construction
- `src/backend.py`: model backends
- `src/pipeline.py`: generation pipeline
- `src/evaluate.py`: paper-style evaluation entry points
- `src/paper_eval.py`: BLEU, paper-style factuality, and LLM-judge insightfulness

## Requirements

- Python 3.9+
- `pip`
- an OpenRouter API key for model inference

## Quick Start

### 1. Clone this repository

```bash
git clone <this-repo-url>
cd cs4248-project
```

### 2. Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

### 3. Create a local env file

```bash
cp .env.example .env
```

Set your OpenRouter key in `.env`:

```bash
OPENROUTER_API_KEY=your_key_here
```

### 4. Clone DataTales into the expected location

```bash
git clone https://github.com/yajingyang/DataTales.git external/DataTales
```

### 5. Generate the prepared table-to-report pairs once

```bash
python3 scripts/generate_datatales_pairs.py --config configs/baseline.yaml --splits train validate test
```

This is a required setup step after cloning DataTales. It materializes the reusable table-to-report pairs for all three splits and writes them under:

```text
outputs/prepared_datasets/datatales/<report_file_stem>/<historical_span>/<split>.jsonl
```

The baseline reads these prepared pairs during normal runs. Set:

```yaml
prepared_dataset_path: outputs/prepared_datasets/datatales
```

in [baseline.yaml](configs/baseline.yaml).

### 6. Run the baseline

```bash
python3 scripts/run_baseline.py --config configs/baseline.yaml
```

The default config uses:

- split: `validate`
- historical span: `1day`
- backend: `openrouter`
- model: `google/gemma-3-27b-it:free`
- prompt: `baseline_zero_shot`
- linearizer: `raw`

The default model is a free OpenRouter model, so runs are subject to OpenRouter free-tier request limits. Requests that hit a rate limit (HTTP 429) are automatically retried with exponential backoff and jitter. Backoff is enabled by default and can be tuned or disabled by passing parameters to `OpenRouterBackend` (e.g. `backoff_enabled=False` if your plan has generous rate limits).

Why this is the default baseline model:

- DataTales is not just surface-level text generation; it requires reasoning over linearized financial tables and producing numerically grounded market summaries.
- a larger instruction-tuned model is a better fit for long row-by-row table inputs than a very small free model
- `google/gemma-3-27b-it:free` gives a strong free baseline with a large context window and good instruction-following
- it is also a practical default for later extensions such as structured judging and more complex prompts

Artifacts are written to:

```text
outputs/runs/<timestamp>_<split>_<model>/
```

Each run saves:

- `predictions.jsonl`
- `run_metadata.json`
- `metrics.json`
- `paper_factuality_details.jsonl`
- `insightfulness_judgments.jsonl`

### 7. Re-evaluate saved predictions

```bash
python3 scripts/evaluate_predictions.py --predictions outputs/runs/<run_dir>/predictions.jsonl
```

To skip the judge-based insightfulness pass and only regenerate BLEU plus factuality:

```bash
python3 scripts/evaluate_predictions.py --predictions outputs/runs/<run_dir>/predictions.jsonl --skip-insightfulness
```

### 8. Run the ablation study (without FActScore)

```bash
python3 scripts/run_ablation.py --max-examples 50
```

This runs **7 conditions** defined in `scripts/run_ablation.py` (`ABLATION_CONDITIONS`): **without RAG** — `zero_shot`, `one_shot` (k=1), `few_shot_3` (k=3); **with RAG** — `rag_zero_shot_no_reinforcement` (RAG only, no iterative refinement), then `rag_zero_shot`, `rag_one_shot`, and `rag_few_shot_3` with iterative reinforcement (`min_reinforcement=1`). Non-RAG conditions never use reinforcement. For every condition the script generates reports, evaluates them (BLEU-4, numeric factuality, insightfulness), and saves artifacts under `outputs/runs/`.

When finished it writes:

- `outputs/ablation_results.md` -- human-readable summary table
- `outputs/ablation_raw_results.json` -- machine-readable results for downstream scripts

For a quick smoke test with only 2 examples per condition:

```bash
python3 scripts/run_ablation.py --smoke-test
```

### 9. Set up FActScore (optional)

FActScore decomposes generated reports into atomic facts and scores each fact against the source table data. To use it:

**Install additional dependencies:**

```bash
pip install -r factscore/requirements.txt
```

**Download the spaCy English model:**

```bash
python -m spacy download en_core_web_sm
```

**Download demo files** (required for atomic fact decomposition):

```bash
mkdir -p .cache/factscore
curl -L -o .cache/factscore/demos.zip \
  "https://drive.google.com/uc?export=download&id=1IseEAflk1qqV0z64eM60Fs3dTgnbgiyt"
unzip .cache/factscore/demos.zip -d .cache/factscore/
rm .cache/factscore/demos.zip
```

**Set your OpenRouter API key** in `.env` (same key used for generation):

```bash
OPENROUTER_API_KEY=your_key_here
```

See [`factscore/README.md`](factscore/README.md) for full architecture details and advanced configuration.

### 10. Run FActScore on a single run

```bash
python3 scripts/run_factscore.py \
  --predictions outputs/runs/<run_dir>/predictions.jsonl \
  --verbose
```

This evaluates all predictions in the given run directory and writes:

- `factscore_results.json` -- per-example atomic fact decisions and scores
- Updated `metrics.json` -- FActScore fields merged into the existing metrics

By default it uses `openai/gpt-oss-120b` for both atomic fact decomposition and verdict generation. Use `--model` to change the LLM:

```bash
python3 scripts/run_factscore.py \
  --predictions outputs/runs/<run_dir>/predictions.jsonl \
  --model openai/gpt-4o-mini \
  --verbose
```

### 11. Run the ablation study with FActScore

After running the ablation study (step 8), you can score all 7 conditions with FActScore in one command:

```bash
python3 scripts/run_ablation_with_factscore.py --verbose
```

This reads the existing ablation runs from `outputs/ablation_raw_results.json`, runs FActScore on each condition's predictions, and writes:

- `outputs/ablation_with_factscore.md` -- combined summary table with FActScore alongside BLEU-4, numeric factuality, impact, and significance
- `outputs/ablation_with_factscore_raw.json` -- machine-readable combined results
- Per-condition `factscore_results.json` and updated `metrics.json` in each run directory

To use a different LLM for FActScore:

```bash
python3 scripts/run_ablation_with_factscore.py --model openai/gpt-4o-mini --verbose
```

## What Is In DataTales

The clean upstream clone is not a single ready-made table-to-report dataset file. Instead, it contains:

- `external/DataTales/data/reports/*.tsv`
  - market report text variants such as `reports.tsv`
- `external/DataTales/data/references/split_ref.csv`
  - train / validate / test split assignments
- `external/DataTales/data/references/financial_instrument_reference.json`
  - which instruments belong to each market
- `external/DataTales/data/references/futures_symbol.csv`
  - futures contract metadata
- `external/DataTales/data/source_data_long.csv`
  - committed market time-series data used to build prepared pairs
- `external/DataTales/data/*.py`
  - upstream dataset-construction scripts

What is not committed in the clean clone:

- per-example table files under `report_table_data/...`
- constructed dataset JSON files under `processed_dataset/...`
- tokenized outputs under `tokenized_dataset/...`

So the table-to-report pairs are not fully materialized in the clone. The report side is committed directly, while the table side exists as shared market data plus reference metadata.
This repository materializes those pairs once with `scripts/generate_datatales_pairs.py` and then uses the prepared dataset for all normal runs.

## DataTales Splits And Counts

For the current default report target, `reports.tsv`, the split counts in the upstream report file are:

- train: `3,938`
- validate: `492`
- test: `492`
- total: `4,922`

Prepared-pair counts currently produced by this repository are:

- train: `3,930`
- validate: `492`
- test: `492`

The train count is slightly smaller because a small number of upstream rows cannot be reconstructed into usable tables from the committed source files.

Recommended usage:

- use `train` for training or exemplar selection
- use `validate` for prompt/model development
- use `test` for final reported results

## Data Loading

For table inputs, the loader uses:

1. prepared pair files from `prepared_dataset_path`
2. optional metadata already stored with those prepared examples

Normal runs require the prepared pairs. A clean DataTales clone alone is not enough until you run the pair-generation script once.

## Evaluation

The default evaluation path follows the paper’s metric categories:

- `Style`: BLEU-4 against the human report
- `Factuality`: paper-style next-number evaluation with Stanza NER and evaluator-model calls
- `Insightfulness`: LLM-as-a-judge for impact and significance

Important details:

- factuality uses Stanza NER plus iterative evaluator-model calls
- insightfulness uses LLM-as-a-judge and therefore does make additional backend calls during evaluation
- the exact setup and the paper/repo alignment decisions are documented in [DATATALES_GROUND_TRUTH_AND_EVALUATION.md](docs/DATATALES_GROUND_TRUTH_AND_EVALUATION.md)

## Result Analysis

In the project report, "analysis" should be read as result analysis and discussion:

- inspect failure modes and success cases
- compare prompts or retrieval settings
- discuss factuality, coverage, and style tradeoffs

Complex financial market analysis is optional and only needed if it becomes part of the chosen prompting or retrieval scope.

## Extending The Project

Typical extension points:

- few-shot prompting: add exemplar selection and extend `src/prompts.py`
- RAG: retrieve context before prompt construction in `src/pipeline.py`
- different prompt variants: add them in `src/prompts.py`
- different backends or served models: extend `src/backend.py`
- new metrics: add them in `src/metrics.py` and `src/evaluate.py`
- LLM-as-a-judge: add judge-based scoring during evaluation and save judge outputs with the run artifacts

## Notes

- `external/DataTales/` is treated as an external clone and should not be committed
- the default report target is `reports.tsv`; see [DATATALES_GROUND_TRUTH_AND_EVALUATION.md](docs/DATATALES_GROUND_TRUTH_AND_EVALUATION.md) for the reasoning
- if you want larger runs, increase or remove `max_examples` in `configs/baseline.yaml`

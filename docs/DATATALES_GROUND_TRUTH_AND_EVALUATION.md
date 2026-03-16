# DataTales Ground Truth And Evaluation

## Ground Truth

DataTales is a table-to-report task:

- input: a financial table for a market and date window
- target: the human-written market report passage for that same market/date

In the clean upstream clone, those pairs are not fully materialized as one ready-to-use dataset file. The clone contains:

- report text files under `external/DataTales/data/reports/*.tsv`
- split assignments in `external/DataTales/data/references/split_ref.csv`
- reference metadata in `financial_instrument_reference.json` and `futures_symbol.csv`
- shared financial time series in `external/DataTales/data/source_data_long.csv`

The current project assumes `external/DataTales/data/source_data_long.csv` is present in the clone and uses it during the one-time pair-generation step.

This repository generates explicit reusable pairs with:

```bash
python3 scripts/generate_datatales_pairs.py --config configs/baseline.yaml --splits train validate test
```

The generated files are written to:

```text
outputs/prepared_datasets/datatales/<report_file_stem>/<historical_span>/<split>.jsonl
```

## Which Report File We Use

Current default: `reports.tsv`

Reasoning:

- the paper describes the benchmark as roughly `4.9k` reports
- `reports.tsv` has `4,922` rows in the cloned repo
- the upstream construction scripts also default to `reports.tsv`

`reports_market_movment_only.tsv` is not the current default in this repo.

## Baseline Model Choice

Current default baseline model: `google/gemma-3-27b-it:free`

Reasoning:

- the task requires reasoning over relatively long linearized tables, not just fluent text generation
- a larger instruction model is a better default baseline for market-summary generation than a very small free model
- Gemma 3 27B is available on OpenRouter for free-tier usage, which makes it practical for a shared student baseline
- it also fits the likely next steps in this repo, including stronger prompts and judge-style evaluation

## Evaluation Implementation

This repo uses three evaluation categories:

1. `Style`
2. `Factuality`
3. `Insightfulness`

### 1. Style

Implementation:

- BLEU-4 between generated reports and human reference reports

Why:

- this matches the paper's style category directly

### 2. Factuality

What the paper describes:

- use the table plus the report prefix before a number
- evaluate whether the next numeric token is correct

Important interpretation:

- that description implies an evaluator that predicts a next number from context
- that is not a pure string-matching script by itself

Current implementation in this repo:

- we follow the paper's evaluator-style setup
- factuality uses Stanza NER plus evaluator-model calls

Factuality procedure:

1. use Stanza NER to extract numeric entities from the generated report
2. for each numeric mention, truncate the report right before that number
3. build the paper prompt with:
   - the input table
   - the truncated sentence prefix
4. ask the evaluator model to predict the next numeric token
5. compare the predicted numeric token with the gold numeric token
6. aggregate:
   - `correct_numeric_mentions`
   - `total_numeric_mentions`
   - `paper_numeric_next_token_accuracy = correct / total`

Why we use this:

- you requested that factuality be changed to match the paper

Caveat:

- this now requires extra model calls during evaluation
- it also requires the `stanza` package and English NER resources

### 3. Insightfulness

What the paper uses:

- human evaluation of impact and significance

Current implementation in this repo:

- we replace human evaluation with `LLM-as-a-judge`
- the judge scores:
  - `impact`
  - `significance`

Judge setup:

- backend: current configured backend, usually OpenRouter
- model: `judge_model` if set, otherwise the main model in config
- temperature: `0.0`
- output: JSON with `impact`, `significance`, and `justification`

Caveat:

- this is an intentional replacement for the paper's human evaluation
- it should be treated as a project metric, not as the exact paper metric

Normal experiment runs are expected to read these prepared pair files. Reconstruction from the raw DataTales clone is only used inside the one-time pair-generation script.

## Output Artifacts

Each evaluated run saves:

- `metrics.json`
- `paper_factuality_details.jsonl`
- `insightfulness_judgments.jsonl`

## Where This Lives In Code

- pair generation: [generate_datatales_pairs.py](../scripts/generate_datatales_pairs.py)
- evaluation entry point: [evaluate.py](../src/evaluate.py)
- evaluation implementations: [paper_eval.py](../src/paper_eval.py)
- config: [baseline.yaml](../configs/baseline.yaml)

## Summary Of Deviations

Relative to the paper:

- `Style`: same category, implemented directly with BLEU-4
- `Factuality`: implemented with evaluator-model next-number prediction using Stanza NER
- `Insightfulness`: replaced human evaluation with LLM-as-a-judge

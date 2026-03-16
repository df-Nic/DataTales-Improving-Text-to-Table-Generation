# Experiment Plan

## Baseline Setup

- Dataset: DataTales base reports from `reports.tsv`
- Split: `validate` by default
- Input: raw per-report table rows
- Table source: prepared pairs generated once from committed upstream files
- Backend: OpenRouter
- Model: `google/gemma-3-27b-it:free`
- Prompt: `baseline_zero_shot`
- Linearizer: `raw`
- Temperature: `0.1`

## Project Scope

- Focus area: prompting and RAG
- Off-the-shelf components: table linearization, basic retrieval pieces, and evaluation utilities
- Not in scope for this project direction: fine-tuning

## Baseline Model Choice

Default baseline model: `google/gemma-3-27b-it:free`

Reasoning:

- DataTales is a table-to-report benchmark that needs numerical grounding and non-trivial reasoning over structured inputs
- the baseline uses row-by-row table linearization, so context capacity and instruction-following matter
- Gemma 3 27B is a stronger free default than smaller free models for this task
- it is also a better starting point for later structured-output and judge-based experiments

## Evaluation Metrics

- style: BLEU-4
- factuality: paper-style numerical accuracy
- insightfulness: LLM-as-a-judge for impact and significance

Notes:

- factuality now follows the paper's evaluator-style setup, so evaluation makes extra model calls
- insightfulness also makes extra judge-model calls

## Suggested Next Ablations

- zero-shot vs few-shot prompting
- baseline prompting vs RAG
- prompt wording and prompt structure variants
- Gemma vs another OpenRouter-served instruction model
- shorter vs longer historical span
- validate split subset vs full validate split

## What To Try Next

- add few-shot examples once the zero-shot baseline is stable
- add retrieval of prior same-market reports or market definitions
- compare prompt variants against the same prepared dataset
- add a local backend such as Ollama or vLLM
- inspect low-scoring predictions and low factuality examples for numeric failures

## Report Analysis

For the written report, analysis should focus on:

- where the model succeeds and fails
- which prompt or retrieval choices improve results
- what kinds of factual errors or omissions remain

Deep financial-market interpretation is optional unless it becomes part of the chosen prompting or retrieval setup.

# Slurm Ablation Summary

Consolidated from the final evaluated run artifacts under `slurm_outputs/runs`.

## Metadata

- **Generated at**: 2026-04-12T15:08:40+08:00
- **Conditions**: `7`
- **Split**: `validate`
- **Examples per condition**: `50`
- **Generation model(s)**: `google/gemma-3-27b-it`
- **Git hash(es)**: `d85430ba2fc4dd1a25bcef47afe6c233643bc6b7`
- **FActScore model(s)**: `openai/gpt-oss-120b`
- **Missing `factscore_with_context`**: `few_shot_3`

## Comparison Table

| Condition | Prompt | Few-shot k | RAG | Reinforcement | BLEU-4 | Num. Factuality | Impact | Significance | FActScore | FActScore w/ Context |
|-----------|--------|-----------:|-----|---------------|--------|-----------------|--------|--------------|-----------|----------------------|
| zero_shot | `baseline_zero_shot` | 0 | no | no | 0.2711 | 0.8978 | 3.30 | 3.66 | 0.9574 | 0.9574 |
| one_shot | `few_shot` | 1 | no | no | 0.3264 | 0.9205 | 3.36 | 3.64 | 0.9695 | 0.9695 |
| few_shot_3 | `few_shot` | 3 | no | no | 0.2869 | 0.9160 | 3.42 | 3.82 | 0.9765 | N/A |
| rag_zero_shot_no_reinforcement | `rag` | 0 | yes | no | 0.4120 | 0.7868 | 4.26 | 4.20 | 0.6621 | 0.9647 |
| rag_zero_shot | `rag` | 0 | yes | yes | 0.2650 | 0.8093 | 4.28 | 4.30 | 0.6374 | 0.9648 |
| rag_one_shot | `rag_few_shot` | 1 | yes | yes | 0.4743 | 0.7231 | 4.30 | 4.34 | 0.5788 | 0.9582 |
| rag_few_shot_3 | `rag_few_shot` | 3 | yes | yes | 0.4846 | 0.7067 | 4.32 | 4.28 | 0.5608 | 0.9451 |

## Key Findings

- BLEU-4 was highest for `rag_few_shot_3` (0.4846), while paper-style numeric factuality was highest for `one_shot` (0.9205).
- Non-RAG conditions averaged `0.9114` numeric factuality versus `0.7565` for RAG conditions, showing a clear tradeoff between table-grounded precision and the more expansive generations produced with retrieval.
- RAG improved judged insightfulness: mean impact/significance rose from `3.36` / `3.71` without RAG to `4.29` / `4.28` with RAG. `rag_few_shot_3` had the highest impact, while `rag_one_shot` had the highest significance.
- Standard FActScore favored non-RAG conditions (`0.9678` mean) over RAG conditions (`0.6098` mean), with `few_shot_3` achieving the highest table-only FActScore.
- Context-aware FActScore substantially changes the RAG picture: the mean RAG `factscore_with_context` was `0.9582`, with `rag_zero_shot` leading the RAG conditions at `0.9648`. The highest available context-aware score overall was still `one_shot` at `0.9695`.
- Within zero-shot RAG, reinforcement raised numeric factuality from `0.7868` to `0.8093`, but BLEU-4 fell from `0.4120` to `0.2650`.
- The following conditions are missing `factscore_with_context` results and therefore cannot be compared on that metric: `few_shot_3`.

## Per-Condition Details

### zero_shot

- **Run directory**: `slurm_outputs/runs/20260409_151926_validate_google-gemma-3-27b-it`
- **Prompt**: `baseline_zero_shot`
- **RAG**: `False`
- **Few-shot k**: `0`
- **Reinforcement**: `False` (min `0`)
- **Wall time**: `334.87` sec (`5.58` min)
- **Average model latency**: `6.69` sec
- **BLEU-4**: `0.2711`
- **Numeric factuality**: `0.8978`
- **Numeric factuality detail**: `685` / `763` numeric mentions correct
- **Impact / Significance**: `3.30` / `3.66`
- **FActScore**: `0.9574`
- **FActScore w/ context**: `0.9574`

### one_shot

- **Run directory**: `slurm_outputs/runs/20260409_153835_validate_google-gemma-3-27b-it`
- **Prompt**: `few_shot`
- **RAG**: `False`
- **Few-shot k**: `1`
- **Reinforcement**: `False` (min `0`)
- **Wall time**: `277.23` sec (`4.62` min)
- **Average model latency**: `5.54` sec
- **BLEU-4**: `0.3264`
- **Numeric factuality**: `0.9205`
- **Numeric factuality detail**: `648` / `704` numeric mentions correct
- **Impact / Significance**: `3.36` / `3.64`
- **FActScore**: `0.9695`
- **FActScore w/ context**: `0.9695`

### few_shot_3

- **Run directory**: `slurm_outputs/runs/20260409_155553_validate_google-gemma-3-27b-it`
- **Prompt**: `few_shot`
- **RAG**: `False`
- **Few-shot k**: `3`
- **Reinforcement**: `False` (min `0`)
- **Wall time**: `249.21` sec (`4.15` min)
- **Average model latency**: `4.98` sec
- **BLEU-4**: `0.2869`
- **Numeric factuality**: `0.9160`
- **Numeric factuality detail**: `578` / `631` numeric mentions correct
- **Impact / Significance**: `3.42` / `3.82`
- **FActScore**: `0.9765`
- **FActScore w/ context**: `N/A`

### rag_zero_shot_no_reinforcement

- **Run directory**: `slurm_outputs/runs/20260409_171149_validate_google-gemma-3-27b-it`
- **Prompt**: `rag`
- **RAG**: `True`
- **Few-shot k**: `0`
- **Reinforcement**: `False` (min `0`)
- **Wall time**: `415.79` sec (`6.93` min)
- **Average model latency**: `8.31` sec
- **BLEU-4**: `0.4120`
- **Numeric factuality**: `0.7868`
- **Numeric factuality detail**: `465` / `591` numeric mentions correct
- **Impact / Significance**: `4.26` / `4.20`
- **FActScore**: `0.6621`
- **FActScore w/ context**: `0.9647`

### rag_zero_shot

- **Run directory**: `slurm_outputs/runs/20260409_183455_validate_google-gemma-3-27b-it`
- **Prompt**: `rag`
- **RAG**: `True`
- **Few-shot k**: `0`
- **Reinforcement**: `True` (min `1`)
- **Wall time**: `6178.01` sec (`102.97` min)
- **Average model latency**: `21.64` sec
- **BLEU-4**: `0.2650`
- **Numeric factuality**: `0.8093`
- **Numeric factuality detail**: `471` / `582` numeric mentions correct
- **Impact / Significance**: `4.28` / `4.30`
- **FActScore**: `0.6374`
- **FActScore w/ context**: `0.9648`

### rag_one_shot

- **Run directory**: `slurm_outputs/runs/20260409_211746_validate_google-gemma-3-27b-it`
- **Prompt**: `rag_few_shot`
- **RAG**: `True`
- **Few-shot k**: `1`
- **Reinforcement**: `True` (min `1`)
- **Wall time**: `5242.87` sec (`87.38` min)
- **Average model latency**: `23.06` sec
- **BLEU-4**: `0.4743`
- **Numeric factuality**: `0.7231`
- **Numeric factuality detail**: `397` / `549` numeric mentions correct
- **Impact / Significance**: `4.30` / `4.34`
- **FActScore**: `0.5788`
- **FActScore w/ context**: `0.9582`

### rag_few_shot_3

- **Run directory**: `slurm_outputs/runs/20260409_234944_validate_google-gemma-3-27b-it`
- **Prompt**: `rag_few_shot`
- **RAG**: `True`
- **Few-shot k**: `3`
- **Reinforcement**: `True` (min `1`)
- **Wall time**: `6876.99` sec (`114.62` min)
- **Average model latency**: `34.75` sec
- **BLEU-4**: `0.4846`
- **Numeric factuality**: `0.7067`
- **Numeric factuality detail**: `359` / `508` numeric mentions correct
- **Impact / Significance**: `4.32` / `4.28`
- **FActScore**: `0.5608`
- **FActScore w/ context**: `0.9451`

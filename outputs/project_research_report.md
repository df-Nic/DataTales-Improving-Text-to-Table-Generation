# Financial Market Report Generation on DataTales

## Abstract

This report summarizes a prompting-focused study of financial market report generation on the [DataTales benchmark](../2410.17859v2.pdf). The project evaluates seven configurations built from zero-shot prompting, few-shot prompting, retrieval-augmented generation (RAG), and an iterative reinforcement step. All runs use `google/gemma-3-27b-it` on 50 validation examples. Following the DataTales paper, we evaluate style with BLEU-4 and factuality with a paper-style next-number metric; we replace the paper's human insightfulness evaluation with an LLM judge as documented in the repo's [evaluation notes](../docs/DATATALES_GROUND_TRUTH_AND_EVALUATION.md). We also extend evaluation with [FActScore](../2305.14251v2.pdf) to assess atomic factual support. The main empirical pattern is a tradeoff: non-RAG configurations are strongest on paper-style numeric factuality and table-only FActScore, while RAG configurations are strongest on BLEU and judged insightfulness. When FActScore is computed against both the table and retrieved context, the apparent factual penalty for RAG shrinks substantially.

## Motivation

[DataTales](../2410.17859v2.pdf) argues that real-world data narration is harder than conventional data-to-text because financial reports must combine lookup, comparison, trend identification, causal explanations, and selective emphasis over large tables. That framing matches this project: the goal is not only to verbalize a table, but to produce a short market narrative that is numerically grounded and analytically useful. The repository therefore focuses on prompt design and retrieval rather than fine-tuning, keeping table linearization and most supporting components relatively simple ([README](../README.md), [experiment plan](../docs/EXPERIMENT_PLAN.md)).

[FActScore](../2305.14251v2.pdf) motivates a complementary perspective. Instead of asking whether an entire long-form answer is correct, it decomposes the answer into atomic facts and measures the fraction supported by a knowledge source. Although the original paper validates the metric primarily on biography generation with Wikipedia, its emphasis on fine-grained factual precision is useful for financial report generation, where a single paragraph can mix supported numeric statements, contextual claims, and broader market interpretation.

## Method

The project uses the DataTales table-to-report setup: each example pairs a linearized market table with a human-written reference report. The data preparation and evaluation flow are documented in [README](../README.md) and [DATATALES_GROUND_TRUTH_AND_EVALUATION.md](../docs/DATATALES_GROUND_TRUTH_AND_EVALUATION.md). The generation pipeline keeps the architecture modular: table loading, linearization, prompting, inference, optional retrieval, and evaluation are separated into different modules.

The seven evaluated configurations come from the canonical ablation study in [`scripts/run_ablation.py`](../scripts/run_ablation.py):

- `zero_shot`: baseline zero-shot prompt without RAG
- `one_shot`: few-shot prompt with one exemplar and no RAG
- `few_shot_3`: few-shot prompt with three exemplars and no RAG
- `rag_zero_shot_no_reinforcement`: RAG without the iterative reinforcement step
- `rag_zero_shot`: zero-shot RAG with reinforcement
- `rag_one_shot`: RAG plus one-shot prompting and reinforcement
- `rag_few_shot_3`: RAG plus three-shot prompting and reinforcement

The reinforcement setting is important because the repo uses it only for RAG conditions. In practice, it adds an evaluator-feedback loop and extra retrieval when the initial answer is judged insufficient.

## Experimental Setup

- **Dataset**: DataTales `reports.tsv` examples prepared by the repo's preprocessing pipeline
- **Split**: `validate`
- **Examples per condition**: `50`
- **Generation model**: `google/gemma-3-27b-it` through OpenRouter
- **Historical span**: `1day`
- **Linearizer**: `raw`
- **Primary metrics**: BLEU-4, paper-style numeric factuality, and judged impact/significance
- **Additional metrics**: FActScore and FActScore with table+retrieved context

Two evaluation caveats matter. First, the repo follows DataTales for style and numeric factuality, but replaces the paper's human insightfulness study with an LLM judge. Second, there are two FActScore variants in this project. The standard run verifies atomic facts against the table-oriented prompt text, whereas `factscore_with_context` verifies against the table plus any retrieved RAG context. That second variant is especially important for interpreting RAG outputs because retrieved news can support claims that are not recoverable from the table alone.

## Results

| Condition | BLEU-4 | Num. Factuality | Impact | Significance | FActScore | FActScore w/ Context |
|-----------|--------|-----------------|--------|--------------|-----------|----------------------|
| zero_shot | 0.2711 | 0.8978 | 3.30 | 3.66 | 0.9574 | 0.9574 |
| one_shot | 0.3264 | 0.9205 | 3.36 | 3.64 | 0.9695 | 0.9695 |
| few_shot_3 | 0.2869 | 0.9160 | 3.42 | 3.82 | 0.9765 | N/A |
| rag_zero_shot_no_reinforcement | 0.4120 | 0.7868 | 4.26 | 4.20 | 0.6621 | 0.9647 |
| rag_zero_shot | 0.2650 | 0.8093 | 4.28 | 4.30 | 0.6374 | 0.9648 |
| rag_one_shot | 0.4743 | 0.7231 | 4.30 | 4.34 | 0.5788 | 0.9582 |
| rag_few_shot_3 | 0.4846 | 0.7067 | 4.32 | 4.28 | 0.5608 | 0.9451 |

The highest BLEU-4 was achieved by `rag_few_shot_3` (0.4846), while the highest paper-style numeric factuality came from `one_shot` (0.9205). Judged impact was highest for `rag_few_shot_3` (4.32), and judged significance was highest for `rag_one_shot` (4.34).

At the group level, the main tradeoff is clear. Non-RAG conditions averaged `0.9114` numeric factuality and `0.9678` table-only FActScore, whereas RAG conditions averaged `0.7565` numeric factuality and `0.6098` table-only FActScore. In contrast, RAG conditions averaged `0.4089` BLEU-4, `4.29` impact, and `4.28` significance, exceeding the corresponding non-RAG means of `0.2948`, `3.36`, and `3.71`.

FActScore reveals an additional nuance. The highest standard FActScore came from `few_shot_3` (0.9765), which is a non-RAG condition. However, once retrieved context is included in the verification string, RAG scores rise substantially: the mean RAG `factscore_with_context` was `0.9582`, and the strongest RAG setting on that metric was `rag_zero_shot` (0.9648). The highest context-aware score overall was `one_shot` (0.9695). This suggests that many RAG outputs are supported by the evidence the model actually consumed, even if that support is not visible when evaluation is restricted to the table alone.

## Discussion

These results broadly align with the motivation of DataTales. RAG and few-shot prompting seem to help the model produce narratives that look more like the human references and that judges find more insightful, but those same settings also make it harder to maintain the high numeric precision favored by the paper-style factuality metric. In other words, the system becomes more narrative and contextual, but less strictly table-copying.

The gap between standard FActScore and `factscore_with_context` is also informative rather than merely a measurement artifact. It shows that the choice of verification context changes the interpretation of factuality for RAG systems. If a generated claim depends on retrieved news rather than the market table, table-only verification can understate the factual support available to the model. That does not mean the claim is necessarily correct in a broader sense, but it does mean the evaluation should respect the system's actual evidence pipeline.

Within the RAG subset, the zero-shot comparison suggests that reinforcement slightly improved numeric factuality while substantially reducing BLEU. That pattern is consistent with a stricter, less fluent generation process. The few-shot RAG variants then recover BLEU and judged insightfulness, but not the table-grounded numeric accuracy of the non-RAG prompts.

## Limitations

- The study uses only 50 validation examples per condition, so the findings are directional rather than final.
- Results are reported on the validation split rather than the held-out test split.
- Insightfulness is judged by an LLM, not by the human protocol used in the original DataTales paper.
- FActScore was originally validated on biography generation with Wikipedia, so this financial adaptation should be interpreted cautiously.
- `factscore_with_context` is missing for `few_shot_3`, so context-aware comparisons are incomplete.

## Conclusion

Across these seven configurations, no single setting dominates every metric. Non-RAG prompting is the strongest choice when the priority is table-grounded numeric precision. RAG, especially when combined with few-shot prompting, is the strongest choice when the priority is reference-style writing and judged insightfulness. The combined evaluation story therefore supports a mixed conclusion: retrieval improves narrative quality and contextual grounding, but it changes the factuality target and should be evaluated with metrics that account for the additional evidence source.

## References

- [DataTales paper](../2410.17859v2.pdf)
- [FActScore paper](../2305.14251v2.pdf)
- [Project README](../README.md)
- [Evaluation notes](../docs/DATATALES_GROUND_TRUTH_AND_EVALUATION.md)
- [Experiment plan](../docs/EXPERIMENT_PLAN.md)
- [Ablation conditions](../scripts/run_ablation.py)

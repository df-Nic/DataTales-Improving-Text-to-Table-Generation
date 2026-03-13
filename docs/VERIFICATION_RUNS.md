# Verification Runs

## Paid Gemma Sanity Check

Run:

- `outputs/runs/20260313_161758_validate_google-gemma-3-27b-it`

Setup:

- model: `google/gemma-3-27b-it`
- split: `validate`
- examples: `10`
- prompt: `baseline_zero_shot`
- linearizer: `raw`

Results:

- BLEU-4: `0.3080810108580225`
- factuality: `0.875`
- factuality correct numeric mentions: `112 / 128`
- insightfulness average impact: `2.6`
- insightfulness average significance: `3.4`

Call counts:

- generation calls: `10`
- factuality evaluator calls: `128`
- insightfulness judge calls: `10`
- total calls: `148`
- average calls per example: `14.8`

Tokens and cost:

- exact generation prompt tokens: `6573`
- exact generation completion tokens: `2087`
- exact generation cost: `$0.00057597`
- estimated total run cost including evaluation: `$0.00253299`

Notes:

- generation usage comes directly from saved OpenRouter usage fields
- evaluation-time token counts are estimated from saved prompt/output text because evaluator usage is not currently logged
- the free model `google/gemma-3-27b-it:free` was rate-limited during the same period, so this paid run was used to verify the full path

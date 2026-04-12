#!/usr/bin/env python3
"""Run a full-factorial ablation study over prompting strategy and RAG."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import run_generation
from src.schemas import RunConfig
from src.utils import get_logger, read_json, setup_logging, write_json

LOGGER = get_logger("ablation")

BASE_CONFIG = {
    "dataset_root": "external/DataTales",
    "report_filename": "reports.tsv",
    "historical_span": "1day",
    "split": "validate",
    "prepared_dataset_path": "outputs/prepared_datasets/datatales",
    "backend": "openrouter",
    "model": "google/gemma-3-27b-it",
    "linearizer_name": "raw",
    "temperature": 0.1,
    "max_tokens": 5000,
    "timeout": 60,
    "seed": 42,
    "output_root": "outputs/runs",
    "evaluate_after_run": True,
    "judge_model": None,
    # RAG conditions override these to enable iterative refinement.
    "reinforcement": False,
    "min_reinforcement": 0,
}

ABLATION_CONDITIONS: list[dict] = [
    {
        "name": "zero_shot",
        "overrides": {
            "prompt_name": "baseline_zero_shot",
            "use_rag": False,
            "few_shot_k": 0,
            "notes": "ablation: zero-shot, no RAG",
        },
    },
    {
        "name": "one_shot",
        "overrides": {
            "prompt_name": "few_shot",
            "use_rag": False,
            "few_shot_k": 1,
            "notes": "ablation: one-shot (k=1), no RAG",
        },
    },
    {
        "name": "few_shot_3",
        "overrides": {
            "prompt_name": "few_shot",
            "use_rag": False,
            "few_shot_k": 3,
            "notes": "ablation: few-shot (k=3), no RAG",
        },
    },
    {
        "name": "rag_zero_shot_no_reinforcement",
        "overrides": {
            "prompt_name": "rag",
            "use_rag": True,
            "few_shot_k": 0,
            "reinforcement": False,
            "min_reinforcement": 0,
            "notes": "ablation: zero-shot + RAG, no reinforcement",
        },
    },
    {
        "name": "rag_zero_shot",
        "overrides": {
            "prompt_name": "rag",
            "use_rag": True,
            "few_shot_k": 0,
            "reinforcement": True,
            "min_reinforcement": 1,
            "notes": "ablation: zero-shot + RAG + reinforcement",
        },
    },
    {
        "name": "rag_one_shot",
        "overrides": {
            "prompt_name": "rag_few_shot",
            "use_rag": True,
            "few_shot_k": 1,
            "reinforcement": True,
            "min_reinforcement": 1,
            "notes": "ablation: one-shot (k=1) + RAG + reinforcement",
        },
    },
    {
        "name": "rag_few_shot_3",
        "overrides": {
            "prompt_name": "rag_few_shot",
            "use_rag": True,
            "few_shot_k": 3,
            "reinforcement": True,
            "min_reinforcement": 1,
            "notes": "ablation: few-shot (k=3) + RAG + reinforcement",
        },
    },
]


def build_config(condition: dict, max_examples: int | None) -> RunConfig:
    merged = {**BASE_CONFIG, **condition["overrides"]}
    if max_examples is not None:
        merged["max_examples"] = max_examples
    return RunConfig.from_dict(merged)


def extract_metrics(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return {"error": "metrics.json not found"}
    return read_json(metrics_path)


def generate_report(
    results: list[dict],
    output_path: Path,
    model: str,
    max_examples: int | None,
    is_smoke_test: bool,
) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []
    lines.append("# Ablation Study Results")
    lines.append("")
    lines.append("## Metadata")
    lines.append("")
    lines.append(f"- **Model**: `{model}`")
    lines.append(f"- **Timestamp**: {timestamp}")
    lines.append(f"- **Examples per condition**: {max_examples if max_examples else 'all'}")
    lines.append(f"- **Smoke test**: {'yes' if is_smoke_test else 'no'}")
    lines.append(
        "- **Reinforcement**: off for all non-RAG runs; for RAG, off only for "
        "`rag_zero_shot_no_reinforcement`, otherwise on (`min_reinforcement=1` where enabled). "
        "See the summary table per condition."
    )
    lines.append("")

    lines.append("## Summary")
    lines.append("")
    lines.append("| Condition | Few-shot k | RAG | Reinforcement | BLEU-4 | Factuality | Impact | Significance |")
    lines.append("|-----------|-----------|-----|---------------|--------|------------|--------|--------------|")

    for r in results:
        m = r.get("metrics", {})
        style = m.get("style", {})
        fact = m.get("factuality", {})
        insight = m.get("insightfulness", {})

        bleu = style.get("score")
        factuality = fact.get("score")
        impact = insight.get("average_impact")
        significance = insight.get("average_significance")

        bleu_s = f"{bleu:.4f}" if isinstance(bleu, (int, float)) else "N/A"
        fact_s = f"{factuality:.4f}" if isinstance(factuality, (int, float)) else "N/A"
        impact_s = f"{impact:.2f}" if isinstance(impact, (int, float)) else "N/A"
        sig_s = f"{significance:.2f}" if isinstance(significance, (int, float)) else "N/A"

        cond = r["condition"]
        reinf = "yes" if cond["overrides"].get("reinforcement") else "no"
        lines.append(
            f"| {cond['name']} | {cond['overrides']['few_shot_k']} | "
            f"{'yes' if cond['overrides']['use_rag'] else 'no'} | "
            f"{reinf} | "
            f"{bleu_s} | {fact_s} | {impact_s} | {sig_s} |"
        )

    lines.append("")
    lines.append("## Per-Condition Details")
    lines.append("")

    for r in results:
        cond = r["condition"]
        lines.append(f"### {cond['name']}")
        lines.append("")
        lines.append(f"- **Prompt**: `{cond['overrides']['prompt_name']}`")
        lines.append(f"- **RAG**: `{cond['overrides']['use_rag']}`")
        lines.append(f"- **Few-shot k**: `{cond['overrides']['few_shot_k']}`")
        lines.append(
            f"- **Reinforcement**: `{cond['overrides'].get('reinforcement', False)}` "
            f"(min `{cond['overrides'].get('min_reinforcement', 0)}`)"
        )
        lines.append(f"- **Run directory**: `{r.get('run_dir', 'N/A')}`")

        if "error" in r:
            lines.append(f"- **Error**: {r['error']}")
            lines.append("")
            continue

        m = r.get("metrics", {})
        style = m.get("style", {})
        fact = m.get("factuality", {})
        insight = m.get("insightfulness", {})

        lines.append(f"- **BLEU-4**: `{style.get('score', 'N/A')}`")
        lines.append(f"- **Factuality score**: `{fact.get('score', 'N/A')}`")
        if isinstance(fact.get("total_numeric_mentions"), int):
            lines.append(
                f"- **Factuality detail**: {fact.get('correct_numeric_mentions', '?')}"
                f" / {fact['total_numeric_mentions']} numeric mentions correct"
            )
        lines.append(f"- **Insightfulness impact**: `{insight.get('average_impact', 'N/A')}`")
        lines.append(f"- **Insightfulness significance**: `{insight.get('average_significance', 'N/A')}`")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablation study over prompting strategy and RAG.")
    parser.add_argument("--smoke-test", action="store_true", help="Quick run with 2 examples per condition.")
    parser.add_argument("--max-examples", type=int, default=None, help="Max examples per condition (default: all).")
    parser.add_argument("--output", type=str, default="outputs/ablation_results.md", help="Path for the results markdown.")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    max_examples = 2 if args.smoke_test else args.max_examples
    output_path = Path(args.output)

    LOGGER.info(
        "Starting ablation study: %d conditions, max_examples=%s, smoke_test=%s",
        len(ABLATION_CONDITIONS),
        max_examples,
        args.smoke_test,
    )

    results: list[dict] = []

    for i, condition in enumerate(ABLATION_CONDITIONS, start=1):
        name = condition["name"]
        LOGGER.info("=== Condition %d/%d: %s ===", i, len(ABLATION_CONDITIONS), name)

        config = build_config(condition, max_examples)
        try:
            run_dir = run_generation(config)
            metrics = extract_metrics(run_dir)
            results.append({
                "condition": condition,
                "run_dir": str(run_dir),
                "metrics": metrics,
            })
            LOGGER.info("Condition %s completed. Run dir: %s", name, run_dir)
        except Exception as exc:
            LOGGER.error("Condition %s FAILED: %s", name, exc, exc_info=True)
            results.append({
                "condition": condition,
                "error": str(exc),
                "metrics": {},
            })

    generate_report(
        results,
        output_path,
        model=BASE_CONFIG["model"],
        max_examples=max_examples,
        is_smoke_test=args.smoke_test,
    )

    LOGGER.info("Ablation study complete. Results written to %s", output_path)

    summary_path = output_path.parent / "ablation_raw_results.json"
    serializable = []
    for r in results:
        entry = {
            "condition_name": r["condition"]["name"],
            "overrides": r["condition"]["overrides"],
            "run_dir": r.get("run_dir"),
            "error": r.get("error"),
            "metrics": r.get("metrics", {}),
        }
        serializable.append(entry)
    write_json(summary_path, serializable)
    LOGGER.info("Raw results JSON written to %s", summary_path)


if __name__ == "__main__":
    main()

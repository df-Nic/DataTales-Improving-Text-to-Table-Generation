#!/usr/bin/env python3
"""Run FActScore evaluation across all ablation conditions.

Reads existing ablation run directories from ablation_raw_results.json,
runs FActScore on each condition's predictions, and produces a combined
markdown report with FActScore alongside the original metrics.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
FACTSCORE_ROOT = PROJECT_ROOT / "factscore"
if str(FACTSCORE_ROOT) not in sys.path:
    sys.path.insert(0, str(FACTSCORE_ROOT))

from src.schemas import Prediction
from src.utils import get_logger, read_json, read_jsonl, write_json, setup_logging

LOGGER = get_logger("ablation_factscore")


def _fmt(value, fmt: str = ".4f") -> str:
    if isinstance(value, (int, float)):
        return f"{value:{fmt}}"
    return "N/A"


def load_predictions(run_dir: Path) -> tuple[list[str], list[str], list[str], int]:
    """Load predictions and extract report texts / verification contexts."""
    predictions_path = run_dir / "predictions.jsonl"
    if not predictions_path.exists():
        raise FileNotFoundError(f"predictions.jsonl not found in {run_dir}")

    predictions = [Prediction(**row) for row in read_jsonl(predictions_path)]
    generations: list[str] = []
    generation_ids: list[str] = []
    verification_contexts: list[str] = []
    skipped = 0

    for pred in predictions:
        report_text = (pred.parsed_output or {}).get("report_text", "").strip()
        if not report_text or pred.error:
            skipped += 1
            continue
        generations.append(report_text)
        generation_ids.append(pred.example_id)
        verification_contexts.append(pred.rendered_input or "")

    return generations, generation_ids, verification_contexts, skipped


def score_condition(fs, generations, generation_ids, verification_contexts, gamma, verbose):
    """Run FActScore on one condition and return the result dict."""
    return fs.get_score(
        generations=generations,
        generation_ids=generation_ids,
        topics=[None] * len(generations),
        gamma=gamma,
        verification_context_list=verification_contexts,
        knowledge_source=None,
        wiki_content_dir=None,
        doc_db_path=None,
        vector_db_dir=None,
        retrieval_method=None,
        verbose=verbose,
    )


def save_condition_results(run_dir: Path, result: dict, generation_ids: list[str],
                           skipped: int, model: str, gamma: int):
    """Save factscore_results.json and update metrics.json in the run directory."""
    decisions_list = result.get("decisions", [])
    per_example: list[dict] = []
    for eid, decisions in zip(generation_ids, decisions_list):
        if decisions is None:
            per_example.append({"example_id": eid, "factscore": None, "num_facts": 0, "decisions": None})
        else:
            score = sum(d["is_supported"] for d in decisions) / len(decisions) if decisions else 0.0
            per_example.append({
                "example_id": eid,
                "factscore": score,
                "num_facts": len(decisions),
                "decisions": decisions,
            })

    factscore_output = {
        "metric": "FActScore",
        "model": model,
        "gamma": gamma,
        "retrieval_method": "none",
        "score": float(result["score"]),
        "init_score": float(result.get("init_score", result["score"])),
        "respond_ratio": float(result["respond_ratio"]),
        "num_facts_per_response": float(result["num_facts_per_response"]),
        "n_examples": result["n_examples"],
        "skipped_predictions": skipped,
        "per_example": per_example,
    }

    write_json(run_dir / "factscore_results.json", factscore_output)

    metrics_path = run_dir / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    metrics["factscore"] = {
        "metric": "FActScore",
        "score": factscore_output["score"],
        "init_score": factscore_output["init_score"],
        "num_facts_per_response": factscore_output["num_facts_per_response"],
        "n_examples": factscore_output["n_examples"],
        "model": model,
        "gamma": gamma,
        "retrieval_method": "none",
    }
    write_json(metrics_path, metrics)

    return factscore_output


def generate_report(results: list[dict], output_path: Path, model: str, gamma: int) -> None:
    """Write the combined markdown report."""
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = [
        "# Ablation Study Results (with FActScore)",
        "",
        "## Metadata",
        "",
        f"- **Generation model**: `google/gemma-3-27b-it`",
        f"- **FActScore model**: `{model}`",
        f"- **FActScore gamma**: `{gamma}`",
        f"- **Timestamp**: {timestamp}",
        "",
        "## Summary",
        "",
        "| Condition | Few-shot k | RAG | BLEU-4 | Num. Factuality | FActScore | Avg Facts | Impact | Significance |",
        "|-----------|-----------|-----|--------|-----------------|-----------|-----------|--------|--------------|",
    ]

    for r in results:
        m = r.get("metrics", {})
        style = m.get("style", {})
        fact = m.get("factuality", {})
        insight = m.get("insightfulness", {})
        fsc = m.get("factscore", {})

        cond = r["condition"]
        lines.append(
            f"| {cond['name']} | {cond['overrides']['few_shot_k']} | "
            f"{'yes' if cond['overrides']['use_rag'] else 'no'} | "
            f"{_fmt(style.get('score'))} | {_fmt(fact.get('score'))} | "
            f"{_fmt(fsc.get('score'))} | {_fmt(fsc.get('num_facts_per_response'), '.1f')} | "
            f"{_fmt(insight.get('average_impact'), '.2f')} | "
            f"{_fmt(insight.get('average_significance'), '.2f')} |"
        )

    lines += ["", "## Per-Condition Details", ""]

    for r in results:
        cond = r["condition"]
        m = r.get("metrics", {})
        style = m.get("style", {})
        fact = m.get("factuality", {})
        insight = m.get("insightfulness", {})
        fsc = m.get("factscore", {})

        lines.append(f"### {cond['name']}")
        lines.append("")
        lines.append(f"- **Prompt**: `{cond['overrides']['prompt_name']}`")
        lines.append(f"- **RAG**: `{cond['overrides']['use_rag']}`")
        lines.append(f"- **Few-shot k**: `{cond['overrides']['few_shot_k']}`")
        lines.append(f"- **Run directory**: `{r.get('run_dir', 'N/A')}`")

        if "error" in r:
            lines.append(f"- **Error**: {r['error']}")
            lines.append("")
            continue

        lines.append(f"- **BLEU-4**: `{style.get('score', 'N/A')}`")
        lines.append(f"- **Numeric factuality**: `{fact.get('score', 'N/A')}`")
        if isinstance(fact.get("total_numeric_mentions"), int):
            lines.append(
                f"- **Numeric factuality detail**: {fact.get('correct_numeric_mentions', '?')}"
                f" / {fact['total_numeric_mentions']} numeric mentions correct"
            )
        lines.append(f"- **FActScore**: `{fsc.get('score', 'N/A')}`")
        lines.append(f"- **FActScore (no penalty)**: `{fsc.get('init_score', 'N/A')}`")
        lines.append(f"- **Avg atomic facts/response**: `{fsc.get('num_facts_per_response', 'N/A')}`")
        lines.append(f"- **Insightfulness impact**: `{insight.get('average_impact', 'N/A')}`")
        lines.append(f"- **Insightfulness significance**: `{insight.get('average_significance', 'N/A')}`")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FActScore across all ablation conditions.",
    )
    parser.add_argument(
        "--ablation-results", default="outputs/ablation_raw_results.json",
        help="Path to the ablation raw results JSON from run_ablation.py.",
    )
    parser.add_argument(
        "--model", default="openai/gpt-oss-120b:free",
        help="OpenRouter model for FActScore.",
    )
    parser.add_argument("--gamma", type=int, default=10, help="Length-penalty threshold.")
    parser.add_argument(
        "--data-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"),
        help="FActScore data dir containing demos/.",
    )
    parser.add_argument(
        "--cache-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"),
        help="FActScore cache dir.",
    )
    parser.add_argument(
        "--output", default="outputs/ablation_with_factscore.md",
        help="Path for the results markdown.",
    )
    parser.add_argument("--verbose", action="store_true", help="Show progress bars.")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    ablation_path = Path(args.ablation_results)
    if not ablation_path.exists():
        LOGGER.error("Ablation results not found: %s. Run scripts/run_ablation.py first.", ablation_path)
        sys.exit(1)

    ablation_entries = read_json(ablation_path)
    LOGGER.info("Loaded %d ablation conditions from %s", len(ablation_entries), ablation_path)

    from factscore.factscorer import FactScorer

    model_name = f"retrieval+{args.model}"
    fs = FactScorer(
        model_name=model_name,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        cost_estimate=None,
    )

    results: list[dict] = []

    for i, entry in enumerate(ablation_entries, start=1):
        cond_name = entry["condition_name"]
        run_dir_str = entry.get("run_dir")

        if entry.get("error") or not run_dir_str:
            LOGGER.warning("Skipping %s (original run had an error).", cond_name)
            results.append({
                "condition": {"name": cond_name, "overrides": entry["overrides"]},
                "run_dir": run_dir_str,
                "error": entry.get("error", "no run_dir"),
                "metrics": entry.get("metrics", {}),
            })
            continue

        run_dir = Path(run_dir_str)
        LOGGER.info("=== Condition %d/%d: %s (%s) ===", i, len(ablation_entries), cond_name, run_dir)

        try:
            generations, generation_ids, verification_contexts, skipped = load_predictions(run_dir)
            LOGGER.info("Loaded %d predictions (%d skipped)", len(generations), skipped)

            result = score_condition(fs, generations, generation_ids, verification_contexts, args.gamma, args.verbose)

            factscore_output = save_condition_results(
                run_dir, result, generation_ids, skipped, args.model, args.gamma,
            )

            LOGGER.info(
                "%s: FActScore = %.1f%%, avg %.1f facts/response",
                cond_name, 100 * factscore_output["score"], factscore_output["num_facts_per_response"],
            )

            metrics = read_json(run_dir / "metrics.json")
            results.append({
                "condition": {"name": cond_name, "overrides": entry["overrides"]},
                "run_dir": run_dir_str,
                "metrics": metrics,
            })

        except Exception as exc:
            LOGGER.error("Condition %s FAILED: %s", cond_name, exc, exc_info=True)
            results.append({
                "condition": {"name": cond_name, "overrides": entry["overrides"]},
                "run_dir": run_dir_str,
                "error": str(exc),
                "metrics": entry.get("metrics", {}),
            })

    output_path = Path(args.output)
    generate_report(results, output_path, model=args.model, gamma=args.gamma)
    LOGGER.info("Report written to %s", output_path)

    raw_path = output_path.with_suffix(".json").with_name(
        output_path.stem + "_raw.json"
    )
    serializable = []
    for r in results:
        serializable.append({
            "condition_name": r["condition"]["name"],
            "overrides": r["condition"]["overrides"],
            "run_dir": r.get("run_dir"),
            "error": r.get("error"),
            "metrics": r.get("metrics", {}),
        })
    write_json(raw_path, serializable)
    LOGGER.info("Raw results JSON written to %s", raw_path)


if __name__ == "__main__":
    main()

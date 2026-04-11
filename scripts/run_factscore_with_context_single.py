#!/usr/bin/env python3
"""Run FActScore for a single ablation condition using table + RAG context.

This script is identical to run_factscore_single.py except the verification
context includes both the linearized table AND the RAG-retrieved news context
(stored in each prediction's ``generated_context`` field).

A **separate cache directory** (``.cache/factscore_with_context``) is used so
the FactScorer's result-level cache (keyed by generation text alone) does not
return stale table-only decisions.  Atomic fact caches are copied from the
original cache dir to avoid re-decomposition.

Results are saved separately from the table-only run:
  - ``factscore_with_context_results.json`` in the run directory
  - ``metrics.json`` updated under the ``factscore_with_context`` key

Example:
    python scripts/run_factscore_with_context_single.py --condition rag_zero_shot --verbose
    python scripts/run_factscore_with_context_single.py --index 4 --verbose
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
FACTSCORE_ROOT = PROJECT_ROOT / "factscore"
if str(FACTSCORE_ROOT) not in sys.path:
    sys.path.insert(0, str(FACTSCORE_ROOT))

from src.schemas import Prediction
from src.utils import get_logger, read_json, read_jsonl, setup_logging, write_json

LOGGER = get_logger("factscore_with_context")


def load_predictions_with_context(run_dir: Path) -> tuple[list[str], list[str], list[str], int]:
    """Load predictions and build verification contexts that include RAG context."""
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

        table_context = pred.rendered_input or ""
        rag_context = (pred.generated_context or "").strip()
        if rag_context:
            verification_contexts.append(f"{table_context}\n{rag_context}")
        else:
            verification_contexts.append(table_context)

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
    """Save factscore_with_context_results.json and update metrics.json."""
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
        "metric": "FActScore (with RAG context)",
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

    write_json(run_dir / "factscore_with_context_results.json", factscore_output)

    metrics_path = run_dir / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    metrics["factscore_with_context"] = {
        "metric": "FActScore (with RAG context)",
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


def _seed_atomic_fact_cache(original_cache_dir: Path, new_cache_dir: Path) -> None:
    """Copy atomic fact cache files from the original cache dir if missing."""
    new_cache_dir.mkdir(parents=True, exist_ok=True)
    for src in original_cache_dir.glob("atomic_facts-*.json"):
        dst = new_cache_dir / src.name
        if not dst.exists():
            LOGGER.info("Seeding atomic fact cache: %s -> %s", src, dst)
            shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FActScore for a single ablation condition with table + RAG verification context.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--condition", type=str, help="Condition name, e.g. 'rag_zero_shot'.")
    group.add_argument("--index", type=int, help="1-based condition index in ablation_raw_results.json.")
    parser.add_argument(
        "--ablation-results", default="outputs/ablation_raw_results.json",
        help="Path to the ablation raw results JSON.",
    )
    parser.add_argument("--model", default="openai/gpt-oss-120b", help="OpenRouter model for FActScore.")
    parser.add_argument("--gamma", type=int, default=10, help="Length-penalty threshold.")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"))
    parser.add_argument(
        "--cache-dir", default=str(PROJECT_ROOT / ".cache" / "factscore_with_context"),
        help="Separate cache dir so decision cache does not collide with table-only runs.",
    )
    parser.add_argument(
        "--original-cache-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"),
        help="Original cache dir to seed atomic fact caches from.",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    _seed_atomic_fact_cache(Path(args.original_cache_dir), Path(args.cache_dir))

    ablation_entries = read_json(Path(args.ablation_results))

    if args.condition:
        entry = next((e for e in ablation_entries if e["condition_name"] == args.condition), None)
        if entry is None:
            names = [e["condition_name"] for e in ablation_entries]
            LOGGER.error("Condition %r not found. Available: %s", args.condition, names)
            sys.exit(1)
    else:
        if args.index < 1 or args.index > len(ablation_entries):
            LOGGER.error("Index %d out of range (1-%d).", args.index, len(ablation_entries))
            sys.exit(1)
        entry = ablation_entries[args.index - 1]

    cond_name = entry["condition_name"]
    run_dir = Path(entry["run_dir"])
    LOGGER.info("=== Running FActScore (with RAG context) for: %s (%s) ===", cond_name, run_dir)

    generations, generation_ids, verification_contexts, skipped = load_predictions_with_context(run_dir)
    LOGGER.info("Loaded %d predictions (%d skipped)", len(generations), skipped)

    from factscore.factscorer import FactScorer

    fs = FactScorer(
        model_name=f"retrieval+{args.model}",
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        cost_estimate=None,
    )

    result = score_condition(fs, generations, generation_ids, verification_contexts, args.gamma, args.verbose)

    factscore_output = save_condition_results(
        run_dir, result, generation_ids, skipped, args.model, args.gamma,
    )

    LOGGER.info(
        "%s: FActScore (with context) = %.1f%%, avg %.1f facts/response",
        cond_name, 100 * factscore_output["score"], factscore_output["num_facts_per_response"],
    )
    LOGGER.info("Results saved to %s", run_dir / "factscore_with_context_results.json")


if __name__ == "__main__":
    main()

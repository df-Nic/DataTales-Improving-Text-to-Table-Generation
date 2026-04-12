#!/usr/bin/env python3
"""Standalone script to run FActScore evaluation on saved predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
FACTSCORE_ROOT = PROJECT_ROOT / "factscore"
if str(FACTSCORE_ROOT) not in sys.path:
    sys.path.insert(0, str(FACTSCORE_ROOT))

from src.schemas import Prediction, RunConfig
from src.utils import get_logger, read_json, read_jsonl, write_json, setup_logging

LOGGER = get_logger("factscore_eval")


def _load_config(*, predictions_file: Path) -> RunConfig | None:
    """Load the saved ``RunConfig`` from ``run_metadata.json`` next to the predictions file."""

    metadata_path = predictions_file.parent / "run_metadata.json"
    if not metadata_path.exists():
        return None
    payload = read_json(metadata_path)
    config_payload = payload.get("config")
    if not isinstance(config_payload, dict):
        return None
    return RunConfig.from_dict(config_payload)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FActScore evaluation on saved predictions.",
    )
    parser.add_argument(
        "--predictions", required=True, help="Path to predictions.jsonl.",
    )
    parser.add_argument(
        "--output-dir", default=None,
        help="Output directory (defaults to predictions parent dir).",
    )
    parser.add_argument(
        "--model", default="openai/gpt-oss-120b",
        help="OpenRouter model for FActScore verdicts and atomic-fact decomposition.",
    )
    parser.add_argument("--gamma", type=int, default=10, help="Length-penalty threshold.")
    parser.add_argument(
        "--data-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"),
        help="FActScore data dir containing demos/.",
    )
    parser.add_argument(
        "--cache-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"),
        help="FActScore cache dir for intermediate results.",
    )
    parser.add_argument("--doc-db-path", default=None, help="SQLite DB for wiki retrieval.")
    parser.add_argument("--wiki-content-dir", default=None, help="Wiki content directory.")
    parser.add_argument("--vector-db-dir", default=None, help="ChromaDB vector DB directory.")
    parser.add_argument(
        "--retrieval-method", default=None, choices=["bm25", "embedding", "vector"],
        help="Retrieval method. Omit to skip wiki retrieval (use table data only).",
    )
    parser.add_argument("--verbose", action="store_true", help="Show progress bars.")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

    predictions_file = Path(args.predictions)
    if not predictions_file.exists():
        LOGGER.error("Predictions file not found: %s", predictions_file)
        sys.exit(1)

    output_dir = Path(args.output_dir) if args.output_dir else predictions_file.parent

    run_config = _load_config(predictions_file=predictions_file)
    if run_config is not None:
        LOGGER.info(
            "Run metadata: prompt=%s, model=%s, use_rag=%s",
            run_config.prompt_name,
            run_config.model,
            run_config.use_rag,
        )

    LOGGER.info("Loading predictions from %s", predictions_file)
    predictions = [Prediction(**row) for row in read_jsonl(predictions_file)]
    LOGGER.info("Loaded %d predictions", len(predictions))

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

    if not generations:
        LOGGER.error("No valid predictions to evaluate (skipped %d).", skipped)
        sys.exit(1)

    LOGGER.info(
        "Evaluating %d predictions (%d skipped) with model %s",
        len(generations), skipped, args.model,
    )

    from factscore.factscorer import FactScorer

    model_name = f"retrieval+{args.model}"
    fs = FactScorer(
        model_name=model_name,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        cost_estimate=None,
    )

    result = fs.get_score(
        generations=generations,
        generation_ids=generation_ids,
        topics=[None] * len(generations),
        gamma=args.gamma,
        verification_context_list=verification_contexts,
        knowledge_source=None,
        wiki_content_dir=args.wiki_content_dir,
        doc_db_path=args.doc_db_path,
        vector_db_dir=args.vector_db_dir,
        retrieval_method=args.retrieval_method,
        verbose=args.verbose,
    )

    per_example: list[dict] = []
    decisions_list = result.get("decisions", [])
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
        "model": args.model,
        "gamma": args.gamma,
        "retrieval_method": args.retrieval_method or "none",
        "score": float(result["score"]),
        "init_score": float(result.get("init_score", result["score"])),
        "respond_ratio": float(result["respond_ratio"]),
        "num_facts_per_response": float(result["num_facts_per_response"]),
        "n_examples": result["n_examples"],
        "skipped_predictions": skipped,
        "per_example": per_example,
    }

    factscore_path = output_dir / "factscore_results.json"
    write_json(factscore_path, factscore_output)
    LOGGER.info("Saved FActScore details to %s", factscore_path)

    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        metrics = read_json(metrics_path)
    else:
        metrics = {}
    metrics["factscore"] = {
        "metric": "FActScore",
        "score": factscore_output["score"],
        "init_score": factscore_output["init_score"],
        "num_facts_per_response": factscore_output["num_facts_per_response"],
        "n_examples": factscore_output["n_examples"],
        "model": args.model,
        "gamma": args.gamma,
        "retrieval_method": factscore_output["retrieval_method"],
    }
    write_json(metrics_path, metrics)
    LOGGER.info("Updated metrics at %s", metrics_path)

    LOGGER.info(
        "FActScore = %.1f%% (w/o penalty = %.1f%%), avg %.1f atomic facts/response",
        100 * factscore_output["score"],
        100 * factscore_output["init_score"],
        factscore_output["num_facts_per_response"],
    )


if __name__ == "__main__":
    main()

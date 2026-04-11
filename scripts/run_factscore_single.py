#!/usr/bin/env python3
"""Run FActScore for a single ablation condition (by index or name).

Example:
    python scripts/run_factscore_single.py --condition few_shot_3 --verbose
    python scripts/run_factscore_single.py --index 3 --verbose
"""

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

from src.utils import get_logger, read_json, setup_logging
from scripts.run_ablation_with_factscore import (
    load_predictions,
    score_condition,
    save_condition_results,
)

LOGGER = get_logger("factscore_single")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FActScore for a single ablation condition.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--condition", type=str, help="Condition name, e.g. 'few_shot_3'.")
    group.add_argument("--index", type=int, help="1-based condition index in ablation_raw_results.json.")
    parser.add_argument(
        "--ablation-results", default="outputs/ablation_raw_results.json",
        help="Path to the ablation raw results JSON.",
    )
    parser.add_argument("--model", default="openai/gpt-oss-120b", help="OpenRouter model for FActScore.")
    parser.add_argument("--gamma", type=int, default=10, help="Length-penalty threshold.")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"))
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / ".cache" / "factscore"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    setup_logging()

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
    LOGGER.info("=== Running FActScore for: %s (%s) ===", cond_name, run_dir)

    generations, generation_ids, verification_contexts, skipped = load_predictions(run_dir)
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
        "%s: FActScore = %.1f%%, avg %.1f facts/response",
        cond_name, 100 * factscore_output["score"], factscore_output["num_facts_per_response"],
    )
    LOGGER.info("Results saved to %s", run_dir / "factscore_results.json")


if __name__ == "__main__":
    main()
